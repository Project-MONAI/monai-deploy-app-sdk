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

"""In-graph gRPC ingress operator for persistent MONAI Deploy serve daemons.

Hosts a synchronous ``grpcio`` server inside the Holoscan graph with:
- Pure-CPU fail-fast validation (path-traversal guard, input/output disjointness,
  DICOM UID matching via pluggable ``uid_matcher``, optional ``preflight_validator``).
- Atomic UID reservation + bounded FIFO enqueue (TOCTOU-safe).
- Serial admitter thread (exactly one study in flight in the graph at a time).
- Set-once condition wake via :mod:`monai.deploy.serve.release`.
- Clean process-level server shutdown via :func:`stop_current_grpc_server`.
"""

from __future__ import annotations

import logging
import math
import os
import queue as pyqueue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .. import require_serve_dependencies

require_serve_dependencies()

import grpc  # noqa: E402

from .. import release as serve_release  # noqa: E402
from ..admission import uid_matches_on_disk  # noqa: E402
from ..context import StudyContext, clear, get_current, set_current  # noqa: E402
from ..proto import map_service_pb2, map_service_pb2_grpc  # noqa: E402
from ..publish import discard_stage, purge_stale_stage, stage_dir_for  # noqa: E402
from ..scratch import ScratchError, create_study_scratch, purge_study_scratch  # noqa: E402
from ..state import INITIALIZING, STATE  # noqa: E402

try:
    from monai.deploy.conditions import (  # type: ignore[attr-defined]
        AsynchronousCondition,
        AsynchronousEventState,
    )
    from monai.deploy.core import Operator as _OperatorBase
    from monai.deploy.core import OperatorSpec
except ImportError:  # pragma: no cover - CPU-only unit tests without Holoscan
    AsynchronousCondition = None  # type: ignore[misc, assignment]
    AsynchronousEventState = None  # type: ignore[misc, assignment]
    _OperatorBase = object  # type: ignore[misc, assignment]
    OperatorSpec = Any  # type: ignore[misc, assignment]

__all__ = ["GrpcIngressOperator", "StudyEntry", "stop_current_grpc_server", "_load_dicom_studies"]

UidMatcherFn = Callable[[str, Any], Tuple[bool, Optional[str]]]
PreflightValidatorFn = Callable[[StudyContext, List[Path]], Optional[Tuple[Any, str]]]
PostLoadValidatorFn = Callable[[StudyContext, Any], Optional[Tuple[Any, str]]]
ModelInfoProviderFn = Callable[[], List[Dict[str, Any]]]
StudyLoaderFn = Callable[[Path], Any]


@dataclass
class StudyEntry:
    """One admitted study: context plus RPC resolution handle."""

    ctx: StudyContext
    done_event: threading.Event
    response: Optional[Any] = None
    error: Optional[Tuple[Any, str]] = None
    timed_out: bool = False


def _load_dicom_studies(input_path: Path) -> List[Any]:
    """Load DICOM studies via ``DICOMDataLoaderOperator`` without instantiating C++ base."""
    from monai.deploy.operators.dicom_data_loader_operator import DICOMDataLoaderOperator

    loader = DICOMDataLoaderOperator.__new__(DICOMDataLoaderOperator)
    loader._logger = logging.getLogger("monai.deploy.serve.dicom_loader")
    loader.input_path = input_path
    loader._must_load = True
    return list(DICOMDataLoaderOperator.load_data_to_studies(loader, input_path))


class _MapServiceServicer(map_service_pb2_grpc.MapServiceServicer):
    """gRPC handler threads: validate, guard, enqueue, wait — no GPU/ML calls."""

    def __init__(self, ingress: "GrpcIngressOperator") -> None:
        self._ingress = ingress
        self._logger = logging.getLogger(f"{__name__}._MapServiceServicer")

    def CheckHealth(self, request: Any, context: Any) -> Any:  # noqa: N802 - gRPC method name
        snap = STATE.snapshot()
        resp = map_service_pb2.HealthResponse(  # type: ignore[attr-defined]
            status=snap["status"],
            queue_depth=snap["queue_depth"],
            queue_capacity=snap["queue_capacity"],
            in_flight_study_uid=snap["in_flight_study_uid"] or "",
        )
        if self._ingress._model_info_provider is not None:
            for model in self._ingress._model_info_provider():
                resp.models.add(
                    config=str(model.get("config", "")),
                    trainer=str(model.get("trainer", "")),
                    folds=int(model.get("folds", 0)),
                    patch_size=[int(x) for x in model.get("patch_size", [])],
                )
        return resp

    def _reserve_uid(self, ctx: StudyContext, abort_fn: Callable[[Any, str], None]) -> bool:
        with self._ingress._lock:
            if ctx.study_uid in self._ingress._pending_uids:
                abort_fn(grpc.StatusCode.ALREADY_EXISTS, f"study {ctx.study_uid!r} already in flight or queued")
            if self._ingress.queue.full():
                abort_fn(
                    grpc.StatusCode.RESOURCE_EXHAUSTED, f"study queue full (depth={STATE.queue_capacity}); retry later"
                )
            self._ingress._pending_uids.add(ctx.study_uid)
        return True

    def _enqueue_entry(self, ctx: StudyContext, abort_fn: Callable[[Any, str], None]) -> StudyEntry:
        entry = StudyEntry(ctx=ctx, done_event=threading.Event())
        with self._ingress._lock:
            if self._ingress.queue.full():
                purge_study_scratch(ctx.scratch_path)
                abort_fn(
                    grpc.StatusCode.RESOURCE_EXHAUSTED, f"study queue full (depth={STATE.queue_capacity}); retry later"
                )
            try:
                self._ingress._entries[ctx.study_uid] = entry
                self._ingress.queue.put_nowait(entry)
            except pyqueue.Full:
                self._ingress._entries.pop(ctx.study_uid, None)
                purge_study_scratch(ctx.scratch_path)
                abort_fn(
                    grpc.StatusCode.RESOURCE_EXHAUSTED, f"study queue full (depth={STATE.queue_capacity}); retry later"
                )
            STATE.set_queue_depth(self._ingress.queue.qsize())
        return entry

    def ProcessStudy(self, request: Any, context: Any) -> Any:  # noqa: N802 - gRPC method name
        ctx: Optional[StudyContext] = None
        entry: Optional[StudyEntry] = None
        aborted = False
        admitted = False
        reserved = False

        def _abort(code: Any, msg: str) -> None:
            nonlocal aborted
            aborted = True
            context.abort(code, msg)

        try:
            if STATE.status == INITIALIZING:
                _abort(grpc.StatusCode.UNAVAILABLE, "daemon still initializing (models loading)")

            ctx, err = self._ingress._validate(request)
            if err is not None:
                _abort(err[0], err[1])
                return None

            assert ctx is not None
            reserved = self._reserve_uid(ctx, _abort)

            try:
                scratch_path, _ = create_study_scratch(ctx.study_uid)
            except ScratchError as exc:
                _abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
                return None
            ctx.scratch_path = scratch_path

            purge_stale_stage(ctx.output_path, ctx.study_uid)

            if self._ingress._budget_validator is not None:
                budget_err = self._ingress._budget_validator(ctx)
                if budget_err is not None:
                    purge_study_scratch(ctx.scratch_path)
                    _abort(budget_err[0], budget_err[1])
                    return None

            timeout = self._ingress._resolve_study_timeout()
            entry = self._enqueue_entry(ctx, _abort)
            admitted = True

            if not entry.done_event.wait(timeout=timeout):
                with self._ingress._lock:
                    entry.timed_out = True
                entry.error = (grpc.StatusCode.DEADLINE_EXCEEDED, f"study exceeded {timeout:.0f}s")

            if entry.error is not None:
                _abort(entry.error[0], entry.error[1])
                return None
            return entry.response
        except Exception as exc:  # noqa: BLE001 - convert uncaught handler error to UNKNOWN
            if aborted:
                raise
            context.abort(grpc.StatusCode.UNKNOWN, f"internal handler error: {type(exc).__name__}: {exc}")
        finally:
            if reserved and not admitted and ctx is not None:
                if ctx.scratch_path:
                    purge_study_scratch(ctx.scratch_path)
                with self._ingress._lock:
                    self._ingress._pending_uids.discard(ctx.study_uid)
                    STATE.set_queue_depth(self._ingress.queue.qsize())


_CURRENT_GRPC_SERVER: Optional[grpc.Server] = None
_CURRENT_INGRESS: Optional["GrpcIngressOperator"] = None


def stop_current_grpc_server() -> None:
    """Stop the active in-graph gRPC server and ingress admitter (idempotent, non-raising)."""
    global _CURRENT_GRPC_SERVER, _CURRENT_INGRESS
    ingress, _CURRENT_INGRESS = _CURRENT_INGRESS, None
    server, _CURRENT_GRPC_SERVER = _CURRENT_GRPC_SERVER, None
    if ingress is not None:
        try:
            ingress.stop_server(grace=0)
        except Exception:  # noqa: BLE001 - teardown must not mask crash
            pass
    elif server is not None:
        try:
            server.stop(0)
        except Exception:  # noqa: BLE001 - teardown must not mask crash
            pass


class GrpcIngressOperator(_OperatorBase):  # type: ignore[valid-type, misc]
    """In-graph gRPC server + serial study admitter.

    Args:
        fragment: Owning Holoscan ``Fragment`` or ``Application``.
        name: Operator name in the graph.
        port: Listen port (default: ``$MAP_GRPC_PORT`` or ``8765``).
        host: Bind host (default: ``$MAP_GRPC_HOST`` or ``"127.0.0.1"``).
        payloads_root: Allowed root for ``input_path`` and ``output_path``
            (default: ``$MAP_PAYLOADS_ROOT`` or ``"/payloads"``).
        queue_depth: Bounded FIFO queue size (default: ``$MAP_GRPC_QUEUE_DEPTH`` or ``4``).
        uid_matcher: Callable ``(study_uid, dicom_dataset) -> (matched, field_name)``.
            Defaults to :func:`uid_matches_on_disk` (accepts ``StudyID`` or ``StudyInstanceUID``).
        preflight_validator: Optional callable ``(ctx, dcm_files) -> Optional[(status_code, detail)]``
            invoked during ``_validate`` after UID matching (e.g. modality check).
        budget_validator: Optional callable ``(ctx) -> Optional[(status_code, detail)]``
            invoked after scratch creation, before enqueue (e.g. NVML VRAM gate).
        post_load_validator: Optional callable ``(ctx, studies) -> Optional[(stage, detail)]``
            invoked after DICOM loading inside ``compute()`` (e.g. selected-series count check).
        model_info_provider: Optional callable ``() -> list[dict]`` supplying ``CheckHealth.models``.
        study_loader: Optional callable ``(input_path: Path) -> Any`` replacing default DICOM load.
        output_port: Output port name (default: ``"dicom_study_list"``).
        start_server: When ``False``, skip binding gRPC / starting admitter thread (useful in unit tests).
    """

    OUTPUT_PORT: str = "dicom_study_list"

    def __init__(
        self,
        fragment: Any,
        name: str = "grpc_ingress",
        port: Optional[int] = None,
        host: Optional[str] = None,
        payloads_root: Optional[Any] = None,
        queue_depth: Optional[int] = None,
        uid_matcher: Optional[UidMatcherFn] = None,
        preflight_validator: Optional[PreflightValidatorFn] = None,
        budget_validator: Optional[Callable[[StudyContext], Optional[Tuple[Any, str]]]] = None,
        post_load_validator: Optional[PostLoadValidatorFn] = None,
        model_info_provider: Optional[ModelInfoProviderFn] = None,
        study_loader: Optional[StudyLoaderFn] = None,
        start_server: bool = True,
    ) -> None:
        self._logger = logging.getLogger(f"{__name__}.{type(self).__name__}")
        self.port = int(port if port is not None else os.environ.get("MAP_GRPC_PORT", "8765"))
        self._grpc_bind_host = str(host if host is not None else os.environ.get("MAP_GRPC_HOST", "127.0.0.1"))
        self.payloads_root = Path(payloads_root or os.environ.get("MAP_PAYLOADS_ROOT", "/payloads"))
        depth = int(queue_depth if queue_depth is not None else os.environ.get("MAP_GRPC_QUEUE_DEPTH", "4"))
        self.queue_capacity = depth
        STATE.set_queue_capacity(depth)

        self._uid_matcher: UidMatcherFn = uid_matcher or uid_matches_on_disk
        self._preflight_validator = preflight_validator
        self._budget_validator = budget_validator
        self._post_load_validator = post_load_validator
        self._model_info_provider = model_info_provider
        self._study_loader: StudyLoaderFn = study_loader or _load_dicom_studies
        self._output_port = self.OUTPUT_PORT

        self._lock = threading.Lock()
        self._pending_uids: Set[str] = set()
        self._entries: Dict[str, StudyEntry] = {}
        self._in_flight: Optional[StudyEntry] = None
        self.queue: pyqueue.Queue[StudyEntry] = pyqueue.Queue(maxsize=depth)

        self.condition: Any = None
        if AsynchronousCondition is not None and fragment is not None:
            self.condition = AsynchronousCondition(fragment, name="ingress_cond")
            self.condition.event_state = AsynchronousEventState.EVENT_WAITING

        self._grpc_server: Optional[grpc.Server] = None
        self._bound_port: int = self.port
        self._stop_event = threading.Event()
        self._admitter: Optional[threading.Thread] = None

        if _OperatorBase is not object and self.condition is not None:
            super().__init__(fragment, self.condition, name=name)  # pytype: disable=wrong-arg-count
        elif _OperatorBase is not object:
            super().__init__(fragment, name=name)  # pytype: disable=wrong-arg-count

        if start_server:
            self.start_server()

    def _resolve_study_timeout(self) -> float:
        raw = os.environ.get("MAP_GRPC_STUDY_TIMEOUT", "900")
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValueError(f"MAP_GRPC_STUDY_TIMEOUT must be a positive finite number, got {raw!r}") from exc
        if not math.isfinite(val) or val <= 0 or val > threading.TIMEOUT_MAX:
            raise ValueError(
                f"MAP_GRPC_STUDY_TIMEOUT must be a positive finite number <= {threading.TIMEOUT_MAX}, got {raw!r}"
            )
        return val

    def start_server(self) -> int:
        """Bind and start the gRPC server + serial admitter thread; return bound port."""
        global _CURRENT_GRPC_SERVER, _CURRENT_INGRESS
        self._resolve_study_timeout()
        self._grpc_server = grpc.server(ThreadPoolExecutor(max_workers=self.queue_capacity + 2))
        _CURRENT_GRPC_SERVER = self._grpc_server
        _CURRENT_INGRESS = self
        self._servicer = _MapServiceServicer(self)
        map_service_pb2_grpc.add_MapServiceServicer_to_server(self._servicer, self._grpc_server)
        bound = int(self._grpc_server.add_insecure_port(f"{self._grpc_bind_host}:{self.port}"))
        if bound == 0:
            raise RuntimeError(f"grpc_ingress: failed to bind {self._grpc_bind_host}:{self.port}")
        self._bound_port = bound
        self._grpc_server.start()
        self._logger.info(
            "grpc_ingress: serving map_service on %s:%d (queue_depth=%d, payloads_root=%s)",
            self._grpc_bind_host,
            bound,
            self.queue_capacity,
            self.payloads_root,
        )
        serve_release.GUARD = serve_release.ReleaseGuard(self._wake)
        self._admitter = threading.Thread(target=self._admitter_loop, name="grpc_admitter", daemon=True)
        self._admitter.start()
        return bound

    def _drain_abandoned_entries(self) -> List[StudyEntry]:
        abandoned: List[StudyEntry] = []
        with self._lock:
            if self._in_flight is not None:
                abandoned.append(self._in_flight)
                self._in_flight = None
            while True:
                try:
                    abandoned.append(self.queue.get_nowait())
                except pyqueue.Empty:
                    break
            for entry in self._entries.values():
                if entry not in abandoned:
                    abandoned.append(entry)
            self._entries.clear()
            self._pending_uids.clear()
            STATE.set_queue_depth(0)
        return abandoned

    def stop_server(self, grace: float = 0.0) -> None:
        """Stop this operator's gRPC server, drain queued/active entries, and join the admitter."""
        self._stop_event.set()
        global _CURRENT_GRPC_SERVER, _CURRENT_INGRESS
        if _CURRENT_INGRESS is self:
            _CURRENT_INGRESS = None
        if self._grpc_server is not None:
            if _CURRENT_GRPC_SERVER is self._grpc_server:
                _CURRENT_GRPC_SERVER = None
            self._grpc_server.stop(grace)
            self._grpc_server = None

        for entry in self._drain_abandoned_entries():
            discard_stage(stage_dir_for(entry.ctx.output_path, entry.ctx.study_uid))
            purge_study_scratch(entry.ctx.scratch_path)
            if entry.error is None and entry.response is None:
                entry.error = (grpc.StatusCode.UNAVAILABLE, "serve daemon shutting down")
            entry.done_event.set()

        if self._admitter is not None and self._admitter is not threading.current_thread():
            self._admitter.join(timeout=2.0)
            self._admitter = None

    def setup(self, spec: OperatorSpec) -> None:
        spec.output(self._output_port)

    def _filter_validated_studies(self, ctx: StudyContext, studies: Any) -> Any:
        """Keep only the DICOM study matching ``ctx.study_uid`` if multiple studies were loaded."""
        if not isinstance(studies, list) or len(studies) <= 1:
            return studies
        matched = []
        for st in studies:
            ok, _ = self._uid_matcher(ctx.study_uid, st)
            if ok:
                matched.append(st)
        return matched

    def compute(self, op_input: Any, op_output: Any, context: Any) -> None:
        ctx = get_current()
        if ctx is None:
            self._logger.warning("grpc_ingress: compute with no study in flight; re-parking")
            self._repark()
            return

        if os.environ.get("MAP_GRPC_FAULT_INJECT") == "ingress_load":
            ctx.record_failure("ingress_load", "MAP_GRPC_FAULT_INJECT: injected load failure")
            # Park BEFORE unblocking the admitter so the next study's wake cannot be overwritten.
            self._repark()
            self._finalize_entry(ctx, ok=False)
            return

        try:
            studies = self._study_loader(ctx.input_path)
        except Exception as exc:  # noqa: BLE001 - surface typed INTERNAL instead of crashing graph
            ctx.record_failure("ingress_load", f"{type(exc).__name__}: {exc}")
            self._logger.exception("grpc_ingress: load failed for study %s", ctx.study_uid)
            self._repark()
            self._finalize_entry(ctx, ok=False)
            return

        studies = self._filter_validated_studies(ctx, studies)
        if isinstance(studies, list) and not studies:
            ctx.record_failure("ingress_load", f"no loaded DICOM study matched validated uid {ctx.study_uid!r}")
            self._repark()
            self._finalize_entry(ctx, ok=False)
            return

        if self._post_load_validator is not None:
            post_err = self._post_load_validator(ctx, studies)
            if post_err is not None:
                ctx.record_failure(str(post_err[0]), str(post_err[1]))
                self._repark()
                self._finalize_entry(ctx, ok=False)
                return

        # Park BEFORE emitting so a fast downstream finish + next-study wake
        # cannot have its EVENT_DONE overwritten by a late _repark().
        self._repark()
        op_output.emit(studies, self._output_port)

    def _repark(self) -> None:
        if self.condition is not None and AsynchronousEventState is not None:
            self.condition.event_state = AsynchronousEventState.EVENT_WAITING

    def _wake(self, condition: Optional[Any] = None) -> None:
        cond = condition if condition is not None else self.condition
        if cond is not None and AsynchronousEventState is not None:
            cond.event_state = AsynchronousEventState.EVENT_DONE
            cond.notify_scheduler()

    def _finalize_entry(self, ctx: StudyContext, ok: bool) -> None:
        """Ingress-side resolve path for load / post-load failures before the pipeline runs."""
        with self._lock:
            claimed = self._entries.pop(ctx.study_uid, None)
            entry = self._in_flight or claimed
            self._in_flight = None

        # Discard only this attempt's staging and scratch; preserve any previously
        # published output at ctx.output_path.
        discard_stage(stage_dir_for(ctx.output_path, ctx.study_uid))
        purge_study_scratch(ctx.scratch_path)

        if entry is not None and not entry.timed_out:
            stage, detail = ctx.failure if ctx.failure is not None else ("ingress_load", "unknown failure")
            entry.error = (grpc.StatusCode.INTERNAL, f"stage_at_failure={stage}; {detail}")

        clear()
        STATE.end_study()
        with self._lock:
            self._pending_uids.discard(ctx.study_uid)
            STATE.set_queue_depth(self.queue.qsize())
        if entry is not None:
            entry.done_event.set()

    def _discard_expired_queued_entry(self, entry: StudyEntry) -> None:
        """Clean up a queued study that timed out before reaching the graph."""
        discard_stage(stage_dir_for(entry.ctx.output_path, entry.ctx.study_uid))
        purge_study_scratch(entry.ctx.scratch_path)
        with self._lock:
            if self._entries.get(entry.ctx.study_uid) is entry:
                self._entries.pop(entry.ctx.study_uid, None)
            self._pending_uids.discard(entry.ctx.study_uid)
            STATE.set_queue_depth(self.queue.qsize())
        entry.done_event.set()
        self._logger.info("grpc_ingress: skipped expired queued study %s", entry.ctx.study_uid)

    def _admitter_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                entry = self.queue.get(timeout=0.1)
            except pyqueue.Empty:
                continue
            with self._lock:
                if self._stop_event.is_set():
                    break
                if entry.timed_out:
                    expired = True
                else:
                    expired = False
                    self._in_flight = entry
            if expired:
                self._discard_expired_queued_entry(entry)
                continue
            set_current(entry.ctx)
            STATE.begin_study(entry.ctx.study_uid)
            if serve_release.GUARD is not None:
                serve_release.GUARD.release(entry, self.condition)
            entry.done_event.wait()
            if serve_release.GUARD is not None:
                serve_release.GUARD.forget(entry)

    def _validate_paths(self, req: Any) -> Tuple[Optional[Tuple[Path, Path]], Optional[Tuple[Any, str]]]:
        for fname in ("study_uid", "input_path", "output_path"):
            if not getattr(req, fname, ""):
                return None, (grpc.StatusCode.INVALID_ARGUMENT, f"missing field: {fname}")

        root = self.payloads_root.resolve()
        try:
            p_in = Path(req.input_path).resolve()
            p_out = Path(req.output_path).resolve()
        except (OSError, RuntimeError) as exc:
            return None, (grpc.StatusCode.INVALID_ARGUMENT, f"unresolvable path: {exc}")

        if not p_in.is_relative_to(root):
            return None, (grpc.StatusCode.INVALID_ARGUMENT, f"{req.input_path} is not under payloads root {root}")
        if not p_out.is_relative_to(root):
            return None, (grpc.StatusCode.INVALID_ARGUMENT, f"{req.output_path} is not under payloads root {root}")
        if p_out == root:
            return None, (
                grpc.StatusCode.INVALID_ARGUMENT,
                "output_path must be a dedicated subdirectory, not the payloads root",
            )
        if p_out == p_in or p_out.is_relative_to(p_in) or p_in.is_relative_to(p_out):
            return None, (
                grpc.StatusCode.INVALID_ARGUMENT,
                "output_path must not overlap input_path (failure cleanup removes output_path)",
            )
        if not p_in.is_dir():
            return None, (grpc.StatusCode.INVALID_ARGUMENT, "input_path does not exist")
        if p_out.exists() and not p_out.is_dir():
            return None, (grpc.StatusCode.INVALID_ARGUMENT, "output_path exists and is a file, not a directory")
        return (p_in, p_out), None

    def _validate(self, req: Any) -> Tuple[Optional[StudyContext], Optional[Tuple[Any, str]]]:
        """Pure-CPU fail-fast validation before enqueue."""
        paths, err = self._validate_paths(req)
        if err is not None:
            return None, err
        assert paths is not None
        p_in, p_out = paths

        dcm_files = sorted(f for f in p_in.rglob("*") if f.suffix.lower() in (".dcm", ".dicom"))
        if not dcm_files:
            return None, (grpc.StatusCode.INVALID_ARGUMENT, "no DICOM instances under input_path")

        try:
            import pydicom

            ds = pydicom.dcmread(dcm_files[0], stop_before_pixels=True)
        except Exception as exc:  # noqa: BLE001 - report unreadable DICOM cleanly
            return None, (
                grpc.StatusCode.INVALID_ARGUMENT,
                f"cannot read DICOM header from {dcm_files[0].name}: {type(exc).__name__}: {exc}",
            )

        matched, matched_field = self._uid_matcher(req.study_uid, ds)
        if not matched:
            return None, (
                grpc.StatusCode.INVALID_ARGUMENT,
                f"study_uid mismatch for {req.study_uid!r} against {dcm_files[0].name}",
            )
        self._logger.debug("grpc_ingress: study_uid=%r matched via %s", req.study_uid, matched_field)

        ctx = StudyContext(
            study_uid=req.study_uid,
            input_path=p_in,
            output_path=p_out,
            t_start=time.monotonic(),
        )
        if self._preflight_validator is not None:
            pre_err = self._preflight_validator(ctx, dcm_files)
            if pre_err is not None:
                return None, pre_err

        return ctx, None
