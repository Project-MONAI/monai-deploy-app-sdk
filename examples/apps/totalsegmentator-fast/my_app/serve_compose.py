# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serve-mode compose for totalsegmentator-fast powered by ``monai.deploy.serve``."""

import json
import logging
import os
from pathlib import Path

import grpc

from monai.deploy.operators.dicom_series_to_volume_operator import DICOMSeriesToVolumeOperator
from monai.deploy.serve import STATE, nvml_device_index, nvml_free_vram_bytes
from monai.deploy.serve.operators import EgressOperator, GrpcIngressOperator

try:  # package-style (my_app.*)
    from my_app.app import (
        WARM_POOL_BYTES,
        _SCHED_WORKERS,
        _TASK,
        Sample_Rules_Text,
        TotalSegFastApp,
        gpu_bootstrap,
    )
    from my_app.config import (
        find_jsonpkls_dir,
        load_inference_params,
        load_preprocess_params,
        resolve_active_parts,
    )
    from my_app.model_registry import models as _registry_models
    from my_app.model_registry import register as _model_load_hook
    from my_app.operators.dicom_series_selector_operator import DICOMSeriesSelectorOperator
    from my_app.operators.gpu_util import StudyTimingCollector
    from my_app.study_vram import StudyShapeError, check_study_budget, estimate_study_peak_mib
    from my_app.task_specs import build_topology, get_task_spec
except ImportError:  # flat import (my_app dir on sys.path)
    from app import (
        WARM_POOL_BYTES,
        _SCHED_WORKERS,
        _TASK,
        Sample_Rules_Text,
        TotalSegFastApp,
        gpu_bootstrap,
    )
    from config import (
        find_jsonpkls_dir,
        load_inference_params,
        load_preprocess_params,
        resolve_active_parts,
    )
    from model_registry import models as _registry_models
    from model_registry import register as _model_load_hook
    from operators.dicom_series_selector_operator import DICOMSeriesSelectorOperator
    from operators.gpu_util import StudyTimingCollector
    from study_vram import StudyShapeError, check_study_budget, estimate_study_peak_mib
    from task_specs import build_topology, get_task_spec

__all__ = ["compose_serve"]


def _count_selected_series(rules_text: str, studies) -> int:
    """Dry-run the app's series selection rules against loaded DICOM studies."""
    selector = DICOMSeriesSelectorOperator.__new__(DICOMSeriesSelectorOperator)
    selector._rules_json_str = rules_text
    rules = selector._load_rules()
    total = 0
    for study in studies:
        for sssl in selector.filter(rules, [study], False, False):
            total += len(sssl.selected_series)
    return total


def _budget_cfgs_for_parts(model_root: Path, parts) -> list:
    cfgs = []
    for part in parts:
        part_path = model_root / part.name
        jsonpkls = find_jsonpkls_dir(part_path)
        plans = json.loads((jsonpkls / "plans.json").read_text())
        cfg = plans["configurations"][part.config_name]
        median = cfg.get("median_image_size_in_voxels")
        if median is None:
            orig_shape = plans["original_median_shape_after_transp"]
            orig_spacing = plans["original_median_spacing_after_transp"]
            spacing = cfg["spacing"]
            median = [int(round(float(s) * float(o) / float(t))) for s, o, t in zip(orig_shape, orig_spacing, spacing)]
        params = load_inference_params(part_path, part.config_name)
        volume_shape = (params.num_input_channels, *[int(round(float(s))) for s in median])
        cfgs.append(
            {
                "config_name": part.config_name,
                "num_input_channels": params.num_input_channels,
                "num_segmentation_heads": params.num_segmentation_heads,
                "preprocessed_shape": volume_shape,
                "cropped_shape": volume_shape,
            }
        )
    return cfgs


def _budget_part_plans_for_parts(model_root, parts, logger):
    try:
        _native_to_lps = (2, 1, 0)
        out = []
        for part in parts:
            part_path = model_root / part.name
            pre = load_preprocess_params(part_path, part.config_name)
            infer = load_inference_params(part_path, part.config_name)
            if len(pre.spacing) != 3:
                raise ValueError(f"part {part.name} config {part.config_name}: 3D spacing expected")
            spacing_lps = [0.0, 0.0, 0.0]
            for i, src in enumerate(pre.transpose_forward):
                spacing_lps[_native_to_lps[src]] = float(pre.spacing[i])
            out.append(
                {
                    "part": part.name,
                    "config_name": part.config_name,
                    "spacing": spacing_lps,
                    "num_segmentation_heads": int(infer.num_segmentation_heads),
                    "num_input_channels": int(infer.num_input_channels),
                }
            )
        return out
    except Exception as exc:  # noqa: BLE001 - loud degrade-to-flat
        logger.warning("budget_part_plans: derivation failed (%s: %s); using flat fallback", type(exc).__name__, exc)
        return None


def compose_serve(app: "TotalSegFastApp") -> None:
    """Build the persistent gRPC serve graph using ``monai.deploy.serve``."""
    logger = app._logger
    logging.info("Begin compose_serve")

    parts_env = os.environ.get("HOLOSCAN_MODEL_PARTS", "").strip()
    if parts_env:
        logger.warning("serve: HOLOSCAN_MODEL_PARTS=%s is a batch/dev-only knob", parts_env)

    serve_argv = [a for a in (app.argv or []) if a != "serve"]
    try:
        from my_app.app import Application
    except ImportError:
        from app import Application

    app_context = Application.init_app_context(serve_argv)
    model_path = Path(app_context.model_path)

    import torch

    backend = torch.cuda.memory.get_allocator_backend()
    logger.info("memory_allocator_backend: %s", backend)
    assert backend == "pluggable", (
        f"RMM torch allocator not active (backend={backend!r}); " "gpu_bootstrap must be imported before holoscan"
    )

    task_spec = get_task_spec(_TASK)
    app._task_spec = task_spec
    logger.info("task: %s (family=%s, parts=%s)", _TASK, task_spec.family, [p.name for p in task_spec.parts])

    app._setup_models(model_path)
    gpu_bootstrap.warm_pool(WARM_POOL_BYTES)
    logger.info("RMM warm pool: %.2f GiB", WARM_POOL_BYTES / 1024**3)

    if _TASK == "total":
        active_names = [p["name"] for p in resolve_active_parts()]
    else:
        active_names = [p.name for p in task_spec.parts]
    plan = build_topology(task_spec, active_names)
    logger.info("topology: family=%s parts=%s serialized=%s (serve)", plan.family, list(plan.parts), plan.serialized)

    if plan.family == "crop_cascade":
        raise NotImplementedError(
            f"HOLOSCAN_TASK={_TASK} crop_cascade topology is not supported in serve mode (batch only)"
        )

    by_name = {p.name: p for p in task_spec.parts}
    budget_parts = [by_name[n] for n in active_names]
    budget_cfgs = _budget_cfgs_for_parts(app._model_root, budget_parts)
    budget_part_plans = _budget_part_plans_for_parts(app._model_root, budget_parts, logger)
    budget_state = {"headroom_mib": None}

    def _ts_budget_validator(ctx):
        if not budget_cfgs:
            return None
        free_vram = nvml_free_vram_bytes()
        if free_vram is None:
            return None
        study_peak_mib = None
        if budget_part_plans is not None:
            try:
                est, _detail = estimate_study_peak_mib(ctx.input_path, budget_part_plans)
                study_peak_mib = est
            except StudyShapeError as exc:
                logger.warning(
                    "budget_check uid=%s: shape estimate unavailable (%s); flat fallback", ctx.study_uid, exc
                )
        ok, detail = check_study_budget(
            budget_cfgs,
            free_vram_bytes=int(free_vram),
            study_peak_mib=study_peak_mib,
            headroom_mib=budget_state["headroom_mib"],
        )
        if ok:
            logger.info("budget_check uid=%s: %s", ctx.study_uid, detail)
            return None
        logger.info("budget_check REJECT uid=%s: %s", ctx.study_uid, detail)
        return (grpc.StatusCode.RESOURCE_EXHAUSTED, detail)

    def _ts_post_load_validator(_ctx, studies):
        if _count_selected_series(Sample_Rules_Text, studies) == 0:
            return ("series_select", "no DICOM series matched selector rules")
        return None

    ingress = GrpcIngressOperator(
        app,
        name="grpc_ingress",
        budget_validator=_ts_budget_validator,
        post_load_validator=_ts_post_load_validator,
        model_info_provider=_registry_models,
    )

    series_selector_op = DICOMSeriesSelectorOperator(
        app,
        rules=Sample_Rules_Text,
        all_matched=True,
        sort_by_sop_instance_count=True,
        name="series_selector_op",
    )
    series_to_vol_op = DICOMSeriesToVolumeOperator(app, name="series_to_vol_op")

    egress = EgressOperator(
        app,
        ingress,
        done_ports={"seg_done": "write_seg", "sr_done": "write_sr"},
        timing_collector_fn=StudyTimingCollector.take,
        name="egress",
    )

    _placeholder = Path("/nonexistent/serve_placeholder")
    app._build_task_topology(
        series_selector_op=series_selector_op,
        series_to_vol_op=series_to_vol_op,
        output_dir=_placeholder,
        serve=True,
        model_load_hook=_model_load_hook,
        egress=egress,
    )

    app.add_flow(ingress, series_selector_op, {("dicom_study_list", "dicom_study_list")})
    app.add_flow(
        series_selector_op,
        series_to_vol_op,
        {("study_selected_series_list", "study_selected_series_list")},
    )

    try:
        import pynvml

        pynvml.nvmlInit()
        _mem = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(nvml_device_index()))
        _slack_mb = int(os.environ.get("BUDGET_CEILING_SLACK_MB", "512"))
        budget_state["headroom_mib"] = (_mem.total - _mem.used) / 2**20 - _slack_mb
        logger.info(
            "budget_ceiling: total=%.0f MiB startup_used=%.0f MiB slack=%d MiB -> headroom=%.0f MiB (index %d)",
            _mem.total / 2**20,
            _mem.used / 2**20,
            _slack_mb,
            budget_state["headroom_mib"],
            nvml_device_index(),
        )
    except Exception as exc:  # noqa: BLE001 - degrade to flat estimate
        logger.warning("budget_ceiling: pynvml unavailable (%s); per-RPC gate uses flat plan estimate", exc)

    from holoscan.schedulers import EventBasedScheduler

    if os.environ.get("HOLOSCAN_CONCURRENT_FRAGMENTS", "1") != "0":
        app.scheduler(EventBasedScheduler(app, worker_thread_number=_SCHED_WORKERS, name="concurrent"))
        logger.info("scheduler: EventBasedScheduler worker_thread_number=%d", _SCHED_WORKERS)
    else:
        logger.info("scheduler: default GreedyScheduler (serial)")

    STATE.mark_ready()
    logger.info("grpc_serve: compose complete; status=IDLE (port bound at ingress init)")
    logger.info(
        "LIFECYCLE stage=ready mode=serve port=%d status=IDLE models=%d",
        int(os.environ.get("MAP_GRPC_PORT", "8765")),
        len(_registry_models()),
    )
    logging.info("End compose_serve")
