#!/usr/bin/env python
"""59-01 (SRV-02/SRV-03/SRV-05) dry-run serve-compose shape proof.

Proves the compose-complete serve graph WITHOUT launching the pipeline
(no run(), no DICOM read) — the dry-run hook is the same house pattern as
test_compose_dispatch.py: Application.init_app_context is monkeypatched to
a fake context; everything else in compose() runs 100% for real (operator
construction, model self-loads on GPU, flows, in-graph gRPC bind).

Scenarios:
  S1  total serve shape   — grpc_ingress + egress + the 5-part chain with
      Serve* writers, STATE IDLE, registry residency, egress done edges,
      Pitfall-5 port audit (main process)
  S2  total fan-in        — every SlideWindowOperator/merge node has
      serve_mode=True; every swin has model_load_hook set (main process)
  S3  body serve shape    — single_model serve chain (subprocess --body:
      fresh process because _TASK is a module-level import-time knob)
  S4  cascade refusal     — liver_segments + serve raises the loud FUT-01
      NotImplementedError at compose (subprocess --cascade)
  S5  batch regression    — one inline batch compose (liver_segments,
      serve=False) reproduces test_compose_dispatch's node contract: the
      Task-1 mechanical move is behavior-neutral in-process (main process,
      _TASK monkeypatched as test_compose_dispatch does)

Run (GPU 1 — NEVER GPU 0, which carries a resident user process):
  cd examples/apps/totalsegmentator-fast
  ulimit -s unlimited && CUDA_VISIBLE_DEVICES=1 \
    /tmp/monai-env/.venv/bin/python scripts/test_serve_compose.py
Exit: 0 iff all checks pass (machine lines: "SC-COMPOSE: ... — PASS/FAIL",
final "SC-COMPOSE: ALL CHECKS PASS — VERDICT: SAFE").

MAP_GRPC_PORT=18765: the dry-run ingress binds for real; the off-default
port keeps the suite from colliding with a live dev daemon on 8765.
"""

import os
import subprocess
import sys
import threading
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parents[2]  # monai-deploy-app-sdk
STUDY_DIR = "/raid/map_outputs/ct_ts_validation/tcia-dcm/gpu/06-20-2009-NA-CT-44238"
OUT_DIR = "/tmp/t59_serve_compose_out"
TOTAL_MODEL_ROOT = str(REPO_ROOT / "ct-totalsegmentator-map" / "models" / "total")
BODY_MODEL_ROOT = str(REPO_ROOT / "ct-totalsegmentator-map" / "models" / "body")
LIVER_MODEL_ROOT = str(REPO_ROOT / "ct-totalsegmentator-map" / "models" / "liver_segments")

# setdefault, NOT assignment: the --body/--cascade child processes inherit
# their task from the parent's env and must not be clobbered by this line.
os.environ.setdefault("HOLOSCAN_TASK", "total")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")  # GPU 1 only (GPU 0 = resident user process)
os.environ["MAP_GRPC_PORT"] = "18765"  # off-default: no collision with a live dev daemon

sys.path.insert(0, str(APP_ROOT))

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

import my_app.app as appmod  # noqa: E402  (module-level _TASK read happens here)

_CHILD_MODE = "--body" in sys.argv or "--cascade" in sys.argv
if not _CHILD_MODE:
    assert appmod._TASK == "total", f"_TASK != total at import: {appmod._TASK!r}"

FAIL = []


def check(name, cond, detail=""):
    line = f"SC-COMPOSE: {name} — {'PASS' if cond else 'FAIL'}"
    if not cond and detail:
        line += f" ({detail})"
    print(line, flush=True)
    if not cond:
        FAIL.append(name)


class _Watchdog:
    """120 s hard watchdog around one compose (house pattern): a hung
    model load / graph build must not block the task forever. done() must
    be called IMMEDIATELY after the watched call returns — the thread may
    be about to os._exit at that instant."""

    def __init__(self, seconds=120, label="compose"):
        self._done = threading.Event()

        def _kill():
            if not self._done.wait(seconds):
                print(f"SC-COMPOSE: {label} — FAIL (watchdog timeout {seconds}s)", flush=True)
                os._exit(137)

        self._t = threading.Thread(target=_kill, daemon=True)
        self._t.start()

    def done(self):
        self._done.set()
        self._t.join()  # ensure the thread parked (not mid-_exit) before proceeding


class _FakeContext:
    def __init__(self, study_dir=STUDY_DIR, model_root=TOTAL_MODEL_ROOT, out_dir=OUT_DIR):
        self.input_path = Path(study_dir)
        self.output_path = Path(out_dir)
        self.model_path = Path(model_root)
        self.args = {}


_CTX = {}


def _fake_init_app_context(argv, runtime_env=None):
    return _FakeContext(**_CTX)


appmod.Application.init_app_context = _fake_init_app_context

from my_app.model_registry import models as registry_models  # noqa: E402
from my_app.serve_state import STATE  # noqa: E402
from my_app.serve_writers import (  # noqa: E402
    ServeSegEmitOperator,
    ServeTimedDICOMSegmentationWriterOperator,
    ServeTimedDICOMTextSRWriterOperator,
)


def _nodes(app):
    return {n.name: n for n in app.graph.get_nodes()}


def _pitfall5_audit(app, label, exempt=()):
    """Every declared input port of every op has a receiver (18-RESEARCH
    Pitfall 5 — an unwired declared input = silent hang). exempt =
    ConditionType.NONE ports (fire with no sender; cannot hang)."""
    in_edges, _ = app.graph.get_port_connectivity_maps()
    unwired = []
    for n in app.graph.get_nodes():
        for i in n.spec.inputs:
            key = f"{n.name}.{i}"
            if key in exempt:
                continue
            if not in_edges.get(key):
                unwired.append(key)
    check(f"{label}: every declared input wired (Pitfall 5)", not unwired, f"unwired={unwired}")


# ===========================================================================
# Main-process scenarios: S1 + S2 + S5, then S3/S4 via subprocess
# ===========================================================================


def _run_main():
    # ------------------------------------------------------------------ S1
    print("\n== S1: total serve shape ==", flush=True)
    _CTX.update({"model_root": TOTAL_MODEL_ROOT})
    wd = _Watchdog(120, "S1 total serve compose")
    app = appmod.TotalSegFastApp()
    app._serve_mode = True
    app.compose()  # real construction: models self-load, gRPC binds, flows, mark_ready
    wd.done()

    by = _nodes(app)
    names = set(by)
    expected = {
        "grpc_ingress",
        "egress",
        "series_selector_op",
        "series_to_vol_op",
        "preprocess",
        "swin_organs",
        "swin_vertebrae",
        "swin_cardiac",
        "swin_muscles",
        "swin_ribs",
        "postresample_organs",
        "postresample_vertebrae",
        "postresample_cardiac",
        "postresample_muscles",
        "postresample_ribs",
        "merge_5part",
        "emit_5part",
        "seg_metrics_op",
        "dicom_seg_writer",
        "dicom_sr_writer",
    }
    check("S1: full 5-part serve node set present", expected <= names, f"missing={sorted(expected - names)}")
    check("S1: NO batch study_loader_op (ingress replaces it)", "study_loader_op" not in names)

    in_edges, _ = app.graph.get_port_connectivity_maps()
    check(
        "S1: egress.seg_done <- dicom_seg_writer.done",
        in_edges.get("egress.seg_done") == ["dicom_seg_writer.done"],
        f"got {in_edges.get('egress.seg_done')}",
    )
    check(
        "S1: egress.sr_done <- dicom_sr_writer.done",
        in_edges.get("egress.sr_done") == ["dicom_sr_writer.done"],
        f"got {in_edges.get('egress.sr_done')}",
    )
    check(
        "S1: ingress.dicom_study_list -> series_selector_op",
        in_edges.get("series_selector_op.dicom_study_list") == ["grpc_ingress.dicom_study_list"],
        f"got {in_edges.get('series_selector_op.dicom_study_list')}",
    )
    check("S1: STATE.status == IDLE after compose (mark_ready LAST)", STATE.status == "IDLE", f"got {STATE.status}")

    # Model residency (DAG-02): the hook fired during operator construction.
    # model_registry dedupes by config name (first-wins, INF-008 load-once
    # semantics): all 5 total parts share config 3d_fullres -> exactly ONE
    # record is the correct residency proof (5 loads, 1 config).
    reg = registry_models()
    check(
        "S1: model registry non-empty via model_load_hook (3d_fullres resident)",
        len(reg) == 1 and reg[0]["config"] == "3d_fullres",
        f"got {reg}",
    )

    check(
        "S1: dicom_seg_writer is ServeTimedDICOMSegmentationWriterOperator",
        isinstance(by.get("dicom_seg_writer"), ServeTimedDICOMSegmentationWriterOperator),
        f"got {type(by.get('dicom_seg_writer')).__name__}",
    )
    check(
        "S1: dicom_sr_writer is ServeTimedDICOMTextSRWriterOperator",
        isinstance(by.get("dicom_sr_writer"), ServeTimedDICOMTextSRWriterOperator),
        f"got {type(by.get('dicom_sr_writer')).__name__}",
    )
    check(
        "S1: emit_5part is ServeSegEmitOperator (D-57-1)",
        isinstance(by.get("emit_5part"), ServeSegEmitOperator),
        f"got {type(by.get('emit_5part')).__name__}",
    )
    _pitfall5_audit(
        app,
        "S1",
        exempt={
            "dicom_seg_writer.output_folder",
            "dicom_sr_writer.output_folder",
        },
    )

    # ------------------------------------------------------------------ S2
    print("\n== S2: total fan-in serve_mode ==", flush=True)
    swin_names = [n for n in names if n.startswith("swin_")]
    check(
        "S2: all 5 swin ops serve_mode=True (DAG-01 re-arm)",
        all(getattr(by[n], "_serve_mode", False) for n in swin_names),
        f"got {[(n, getattr(by[n], '_serve_mode', '?')) for n in swin_names]}",
    )
    check(
        "S2: all swin ops have model_load_hook set (DAG-02 residency)",
        all(getattr(by[n], "model_load_hook", None) is not None for n in swin_names),
    )
    check("S2: merge_5part serve_mode=True", getattr(by.get("merge_5part"), "_serve_mode", False))

    # ------------------------------------------------------------------ S5
    # Batch regression: same trick as test_compose_dispatch._compose — the
    # helper reads the module-level _TASK, so monkeypatch it (restored in
    # finally). No _serve_mode attribute at all = the exact batch path.
    print("\n== S5: batch regression (liver_segments, serve=False) ==", flush=True)
    _CTX.update({"model_root": LIVER_MODEL_ROOT})
    wd = _Watchdog(120, "S5 batch compose")
    orig_task = appmod._TASK
    batch_app = None
    try:
        appmod._TASK = "liver_segments"
        batch_app = appmod.TotalSegFastApp()
        batch_app.compose()
    finally:
        appmod._TASK = orig_task
    wd.done()

    bby = _nodes(batch_app)
    bnames = set(bby)
    expected_batch = {
        "study_loader_op",
        "series_selector_op",
        "series_to_vol_op",
        "volume_sink",
        "cascade_prep_6mm",
        "swin_total_6mm",
        "postresample_total_6mm",
        "crop_mask",
        "crop_to_mask",
        "cascade_prep_taskres",
        "swin_ct_liver_segments",
        "postresample_ct_liver_segments",
        "paste",
        "emit_5part",
        "crop_seg_sink",
        "seg_metrics_op",
        "dicom_seg_writer",
        "dicom_sr_writer",
    }
    check(
        "S5: test_compose_dispatch node contract reproduced",
        expected_batch <= bnames,
        f"missing={sorted(expected_batch - bnames)}",
    )
    check(
        "S5: NO serve nodes in batch graph (no ingress/egress)",
        "grpc_ingress" not in bnames and "egress" not in bnames,
        f"got {[n for n in bnames if n in ('grpc_ingress', 'egress')]}",
    )
    check(
        "S5: batch writers are the plain Timed* classes (no Serve* swap)",
        type(bby.get("dicom_seg_writer")).__name__ == "TimedDICOMSegmentationWriterOperator"
        and type(bby.get("dicom_sr_writer")).__name__ == "TimedDICOMTextSRWriterOperator",
        f"got {type(bby.get('dicom_seg_writer')).__name__}/{type(bby.get('dicom_sr_writer')).__name__}",
    )
    check(
        "S5: batch swin ops serve_mode=False (CountCondition batch branches intact)",
        all(
            getattr(bby[n], "_serve_mode", True) is False
            for n in ("swin_total_6mm", "swin_ct_liver_segments")
        ),
    )
    check(
        "S5: batch swin ops have model_load_hook=None (strict no-op)",
        all(
            getattr(bby[n], "model_load_hook", "sentinel") is None
            for n in ("swin_total_6mm", "swin_ct_liver_segments")
        ),
    )

    # ------------------------------------------------------------------ S3
    print("\n== S3: body serve shape (subprocess) ==", flush=True)
    rc_body = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--body"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="1", MAP_GRPC_PORT="18765", HOLOSCAN_TASK="body"),
    ).returncode
    check("S3: body serve compose subprocess green", rc_body == 0, f"rc={rc_body}")

    # ------------------------------------------------------------------ S4
    print("\n== S4: crop_cascade serve refusal (subprocess) ==", flush=True)
    rc_casc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--cascade"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="1", MAP_GRPC_PORT="18765", HOLOSCAN_TASK="liver_segments"),
    ).returncode
    check("S4: liver_segments serve compose refused loudly (FUT-01)", rc_casc == 0, f"rc={rc_casc}")

    # ---------------------------------------------------------------- verdict
    print(flush=True)
    if FAIL:
        print(f"SC-COMPOSE: {len(FAIL)} check(s) FAILED: {FAIL} — VERDICT: UNSAFE", flush=True)
        sys.exit(1)
    print(
        "SC-COMPOSE: ALL CHECKS PASS — VERDICT: SAFE (total serve shape + fan-in re-arm + "
        "body serve chain + cascade refusal + batch regression)",
        flush=True,
    )
    sys.exit(0)


# ===========================================================================
# Subprocess entry points (--body / --cascade): fresh process because _TASK
# is a module-level import-time knob; they share the check()/FAIL helpers.
# ===========================================================================


def _run_body():
    _CTX.update({"model_root": BODY_MODEL_ROOT})
    wd = _Watchdog(120, "body serve compose")
    app = appmod.TotalSegFastApp()
    app._serve_mode = True
    app.compose()
    wd.done()

    by = _nodes(app)
    names = set(by)
    expected = {
        "grpc_ingress",
        "egress",
        "series_selector_op",
        "series_to_vol_op",
        "preprocess_body",
        "swin_body",
        "postresample_body",
        "taskpp_body",  # body postprocess non-empty (19-05 spec-driven)
        "backresample_body",
        "merge_body",
        "emit_body",
        "seg_metrics_op",
        "dicom_seg_writer",
        "dicom_sr_writer",
    }
    check(
        "S3: body single_model serve chain present",
        expected <= names,
        f"missing={sorted(expected - names)}",
    )
    check("S3: NO batch study_loader_op", "study_loader_op" not in names)
    in_edges, _ = app.graph.get_port_connectivity_maps()
    check(
        "S3: egress done edges from both writers",
        in_edges.get("egress.seg_done") == ["dicom_seg_writer.done"]
        and in_edges.get("egress.sr_done") == ["dicom_sr_writer.done"],
    )
    check("S3: STATE.status == IDLE", STATE.status == "IDLE", f"got {STATE.status}")
    check(
        "S3: swin_body serve_mode=True + model_load_hook set",
        getattr(by.get("swin_body"), "_serve_mode", False)
        and getattr(by.get("swin_body"), "model_load_hook", None) is not None,
    )
    check(
        "S3: emit_body is ServeSegEmitOperator",
        isinstance(by.get("emit_body"), ServeSegEmitOperator),
        f"got {type(by.get('emit_body')).__name__}",
    )
    check(
        "S3: writers are Serve* subclasses",
        isinstance(by.get("dicom_seg_writer"), ServeTimedDICOMSegmentationWriterOperator)
        and isinstance(by.get("dicom_sr_writer"), ServeTimedDICOMTextSRWriterOperator),
    )
    reg = registry_models()
    check(
        "S3: registry has exactly 1 record (body, 3d_fullres)",
        len(reg) == 1 and reg[0]["config"] == "3d_fullres",
        f"got {reg}",
    )
    if FAIL:
        print(f"SC-COMPOSE: body — {len(FAIL)} FAILED: {FAIL}", flush=True)
        sys.exit(1)
    print("SC-COMPOSE: body serve shape — PASS", flush=True)
    sys.exit(0)


def _expect_cascade_refusal():
    """Wrapper: the cascade compose MUST raise the FUT-01 NotImplementedError."""
    _CTX.update({"model_root": LIVER_MODEL_ROOT})
    wd = _Watchdog(120, "cascade serve compose")
    app = appmod.TotalSegFastApp()
    app._serve_mode = True
    try:
        app.compose()
    except NotImplementedError as exc:
        wd.done()
        msg = str(exc)
        ok = "not supported in serve mode" in msg and "FUT-01" in msg
        check("S4: FUT-01 refusal message", ok, f"got {msg!r}")
        if not ok:
            sys.exit(1)
        print("SC-COMPOSE: cascade refusal — PASS", flush=True)
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001 — any non-NotImplementedError is a failure
        wd.done()
        print(f"SC-COMPOSE: cascade refusal — FAIL (unexpected {type(exc).__name__}: {exc})", flush=True)
        sys.exit(1)
    wd.done()
    print("SC-COMPOSE: cascade refusal — FAIL (compose did not raise)", flush=True)
    sys.exit(1)


if __name__ == "__main__":
    if "--body" in sys.argv:
        _run_body()
    elif "--cascade" in sys.argv:
        _expect_cascade_refusal()
    else:
        _run_main()
