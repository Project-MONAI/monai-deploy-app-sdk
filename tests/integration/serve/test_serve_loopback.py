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

"""End-to-end CPU gRPC loopback and fault-recovery integration tests.

Uses synthetic minimal DICOM headers generated on the fly in ``tmp_path`` via
``pydicom`` — no clinical data and no committed fixtures. Exercises a real
local gRPC server (``GrpcIngressOperator`` on ``127.0.0.1:0``), real
``MapServiceStub`` client, real admitter thread, ``ServeWriterMixin``,
``EgressOperator``, filesystem staging/atomic-publish/scratch, and
``run_serve_daemon``.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import grpc
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from monai.deploy.serve import release as serve_release
from monai.deploy.serve.context import get_current, reset_for_tests
from monai.deploy.serve.daemon import run_serve_daemon
from monai.deploy.serve.operators.egress import EgressOperator
from monai.deploy.serve.operators.grpc_ingress import GrpcIngressOperator
from monai.deploy.serve.proto import map_service_pb2, map_service_pb2_grpc
from monai.deploy.serve.state import IDLE, INITIALIZING, STATE
from monai.deploy.serve.writers import ServeWriterMixin

# -- synthetic DICOM helper ----------------------------------------------------


def _make_synthetic_dicom(
    folder: Path,
    *,
    study_id: str = "",
    study_instance_uid: Optional[str] = None,
    modality: str = "CT",
    filename: str = "slice0.dcm",
) -> Path:
    """Create a minimal valid header-only DICOM file in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.UID("1.2.840.10008.5.1.4.1.1.2")
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = pydicom.uid.UID(study_instance_uid) if study_instance_uid else generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyID = study_id
    ds.Modality = modality
    ds.save_as(str(path), enforce_file_format=True)
    return path


# -- lightweight in-process pipeline harness -----------------------------------


class _PortInput:
    def __init__(self, payloads: Dict[str, List[Any]]) -> None:
        self._payloads = {k: list(v) for k, v in payloads.items()}
        self.received_ports: List[str] = []

    def receive(self, port: str) -> Any:
        self.received_ports.append(port)
        items = self._payloads.get(port, [])
        return items.pop(0) if items else None


class _PortOutput:
    def __init__(self) -> None:
        self.emitted: Dict[str, List[Any]] = {}

    def emit(self, data: Any, name: str) -> None:
        self.emitted.setdefault(name, []).append(data)


class _DummyBatchWriter:
    def __init__(self, filename: str, payload: bytes) -> None:
        self.output_folder = Path("/unused-placeholder")
        self._filename = filename
        self._payload = payload

    def setup(self, spec: Any) -> None:
        pass

    def compute(self, op_input: Any, op_output: Any, context: Any) -> None:
        for port in getattr(self, "_serve_input_ports", ()):
            op_input.receive(port)
        self.output_folder.mkdir(parents=True, exist_ok=True)
        (self.output_folder / self._filename).write_bytes(self._payload)


class _SegWriter(ServeWriterMixin, _DummyBatchWriter):
    _serve_stage = "write_seg"
    _serve_output_subdir = "SEG"
    _serve_input_ports = ("seg_image", "study_selected_series_list")


class _SrWriter(ServeWriterMixin, _DummyBatchWriter):
    _serve_stage = "write_sr"
    _serve_output_subdir = "SR"
    _serve_input_ports = ("text", "study_selected_series_list")


class _ScWriter(ServeWriterMixin, _DummyBatchWriter):
    _serve_stage = "write_sc"
    _serve_output_subdir = "SC"
    _serve_input_ports = ("dicom_sc_dir", "study_selected_series_list")


class _LoopbackHarness:
    """Runs a real ``GrpcIngressOperator`` + ``ServeWriterMixin`` + ``EgressOperator``."""

    def __init__(
        self,
        payloads_root: Path,
        *,
        done_ports: Dict[str, str],
        expected_done_counts: Optional[Dict[str, int]] = None,
        queue_depth: int = 4,
        port: int = 0,
        preflight_validator: Optional[Callable[..., Any]] = None,
        post_load_validator: Optional[Callable[..., Any]] = None,
        model_info_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        study_loader: Optional[Callable[[Path], Any]] = None,
        compute_hook: Optional[Callable[[Any], None]] = None,
        timing_collector_fn: Optional[Callable[[Any], List[Dict[str, Any]]]] = None,
        mark_ready: bool = True,
    ) -> None:
        self._wake_event = threading.Event()
        self._stop = threading.Event()
        self._compute_hook = compute_hook
        self.last_writer_inputs: Dict[str, _PortInput] = {}

        try:
            from holoscan.core import Fragment

            fragment: Any = Fragment()
        except ImportError:
            fragment = None

        self.ingress = GrpcIngressOperator(
            fragment=fragment,
            port=port,
            host="127.0.0.1",
            payloads_root=payloads_root,
            queue_depth=queue_depth,
            preflight_validator=preflight_validator,
            post_load_validator=post_load_validator,
            model_info_provider=model_info_provider,
            study_loader=study_loader or (lambda p: [str(p)]),
            start_server=True,
        )
        # Replace ReleaseGuard transport so admitter wakes our local pump thread.
        serve_release.GUARD = serve_release.ReleaseGuard(lambda _cond: self._wake_event.set())

        self.egress = EgressOperator(
            fragment=fragment,
            ingress=self.ingress,
            done_ports=done_ports,
            expected_done_counts=expected_done_counts,
            timing_collector_fn=timing_collector_fn,
        )
        self._writers: List[Tuple[str, ServeWriterMixin]] = []
        if "seg_done" in done_ports:
            self._writers.append(("seg_done", _SegWriter("seg.dcm", b"SEG-BYTES")))
        if "sr_done" in done_ports:
            self._writers.append(("sr_done", _SrWriter("sr.dcm", b"SR-BYTES")))
        if "sc_done" in done_ports:
            self._writers.append(("sc_done", _ScWriter("sc.dcm", b"SC-BYTES")))

        self._pump = threading.Thread(target=self._pump_loop, name="loopback_pump", daemon=True)
        self._pump.start()

        if mark_ready:
            STATE.mark_ready()

        self.channel = grpc.insecure_channel(f"127.0.0.1:{self.ingress._bound_port}")
        self.stub = map_service_pb2_grpc.MapServiceStub(self.channel)

    def _pump_loop(self) -> None:
        while not self._stop.is_set():
            if not self._wake_event.wait(timeout=0.05):
                continue
            self._wake_event.clear()
            if self._stop.is_set():
                break
            ingress_out = _PortOutput()
            self.ingress.compute(None, ingress_out, None)
            if "dicom_study_list" not in ingress_out.emitted:
                # Ingress finalized early (load failure / post_load_validator).
                continue
            if self._compute_hook is not None:
                self._compute_hook(get_current())
            done_payloads: Dict[str, List[Any]] = {}
            for done_port, writer in self._writers:
                w_in = _PortInput({p: ["payload"] for p in writer._serve_input_ports})
                w_out = _PortOutput()
                writer.compute(w_in, w_out, None)
                self.last_writer_inputs[done_port] = w_in
                done_payloads[done_port] = w_out.emitted.get("done", [])
            self.egress.compute(_PortInput(done_payloads), None, None)

    def close(self) -> None:
        self._stop.set()
        self._wake_event.set()
        self._pump.join(timeout=2.0)
        self.channel.close()
        self.ingress.stop_server(grace=0)


@pytest.fixture(autouse=True)
def _clean_serve_singletons(tmp_path, monkeypatch):
    reset_for_tests()
    STATE.reset()
    monkeypatch.setenv("MAP_SCRATCH_ROOT", str(tmp_path / "scratch"))
    monkeypatch.setenv("MAP_SCRATCH_REQUIRED_MB", "1")
    monkeypatch.delenv("MAP_GRPC_FAULT_INJECT", raising=False)
    monkeypatch.delenv("MAP_GRPC_STUDY_TIMEOUT", raising=False)
    yield
    reset_for_tests()
    STATE.reset()


# -- integration tests ---------------------------------------------------------


def test_health_lifecycle_and_initializing_rejection(tmp_path):
    payloads = tmp_path / "payloads"
    in_dir = payloads / "in_init"
    out_dir = payloads / "out_init"
    _make_synthetic_dicom(in_dir, study_id="S-INIT")

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg"},
        model_info_provider=lambda: [{"config": "3d_fullres", "trainer": "nnUNet", "folds": 5, "patch_size": [64, 64]}],
        mark_ready=False,
    )
    try:
        h = harness.stub.CheckHealth(map_service_pb2.HealthRequest())
        assert h.status == INITIALIZING
        assert len(h.models) == 1
        assert h.models[0].config == "3d_fullres"

        with pytest.raises(grpc.RpcError) as exc_info:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(study_uid="S-INIT", input_path=str(in_dir), output_path=str(out_dir))
            )
        assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE

        STATE.mark_ready()
        h2 = harness.stub.CheckHealth(map_service_pb2.HealthRequest())
        assert h2.status == IDLE
        assert h2.queue_depth == 0
        assert h2.queue_capacity == 4
    finally:
        harness.close()


def test_3port_tcv_topology_publish_timings_and_resubmit(tmp_path):
    payloads = tmp_path / "payloads"
    in_dir = payloads / "in_tcv"
    out_dir = payloads / "out_tcv"
    _make_synthetic_dicom(in_dir, study_id="TCV-001", modality="CT")

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg", "sr_done": "write_sr", "sc_done": "write_sc"},
        timing_collector_fn=lambda _f: [
            {"operator": "preprocess", "duration_ms": 12.5},
            {"operator": "infer", "duration_ms": 88.0},
        ],
    )
    try:
        req = map_service_pb2.StudyRequest(study_uid="TCV-001", input_path=str(in_dir), output_path=str(out_dir))
        resp = harness.stub.ProcessStudy(req)
        assert resp.status == "OK"
        assert resp.latency_ms > 0.0
        assert [(s.stage, s.duration_ms) for s in resp.stages] == [("preprocess", 12.5), ("infer", 88.0)]
        assert (out_dir / "SEG" / "seg.dcm").read_bytes() == b"SEG-BYTES"
        assert (out_dir / "SR" / "sr.dcm").read_bytes() == b"SR-BYTES"
        assert (out_dir / "SC" / "sc.dcm").read_bytes() == b"SC-BYTES"
        assert not list(payloads.glob("out_tcv.tmp-*"))
        assert not list((tmp_path / "scratch").glob("study_*"))
        assert STATE.status == IDLE

        # Idempotent re-submit atomically replaces existing output tree
        resp2 = harness.stub.ProcessStudy(req)
        assert resp2.status == "OK"
        assert not list(payloads.glob("out_tcv.prev-*"))
        assert (out_dir / "SEG" / "seg.dcm").read_bytes() == b"SEG-BYTES"
    finally:
        harness.close()


def test_2port_totalseg_topology_and_study_instance_uid_admission(tmp_path):
    payloads = tmp_path / "payloads"
    in_dir = payloads / "in_ts"
    out_dir = payloads / "out_ts"
    uid = "1.2.840.113619.2.55.3.42"
    # Empty StudyID (TCIA corpus pattern) -> admitted via StudyInstanceUID
    _make_synthetic_dicom(in_dir, study_id="", study_instance_uid=uid, modality="CT")

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg", "sr_done": "write_sr"},
        expected_done_counts={"seg_done": 1, "sr_done": 1},
    )
    try:
        resp = harness.stub.ProcessStudy(
            map_service_pb2.StudyRequest(study_uid=uid, input_path=str(in_dir), output_path=str(out_dir))
        )
        assert resp.status == "OK"
        assert (out_dir / "SEG" / "seg.dcm").is_file()
        assert (out_dir / "SR" / "sr.dcm").is_file()
        assert not (out_dir / "SC").exists()
        assert STATE.status == IDLE
    finally:
        harness.close()


def test_validation_and_preflight_reject_without_side_effects(tmp_path):
    payloads = tmp_path / "payloads"
    in_mr = payloads / "in_mr"
    out_mr = payloads / "out_mr"
    _make_synthetic_dicom(in_mr, study_id="MR-1", modality="MR")

    def _ct_only_preflight(ctx, dcm_files):
        for f in dcm_files:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            if str(getattr(ds, "Modality", "")).upper() == "CT":
                return None
        return (grpc.StatusCode.INVALID_ARGUMENT, "CT modality required")

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg"},
        preflight_validator=_ct_only_preflight,
    )
    try:
        # Wrong UID
        with pytest.raises(grpc.RpcError) as exc_uid:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(study_uid="WRONG", input_path=str(in_mr), output_path=str(out_mr))
            )
        assert exc_uid.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        # Preflight modality reject
        with pytest.raises(grpc.RpcError) as exc_mod:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(study_uid="MR-1", input_path=str(in_mr), output_path=str(out_mr))
            )
        assert exc_mod.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "CT modality required" in exc_mod.value.details()
        assert not out_mr.exists()
        assert not list((tmp_path / "scratch").glob("study_*"))
    finally:
        harness.close()


def test_concurrent_duplicate_uid_and_queue_full(tmp_path):
    payloads = tmp_path / "payloads"
    for name in ("S1", "S2", "S3"):
        _make_synthetic_dicom(payloads / f"in_{name}", study_id=name)

    entered = threading.Event()
    release = threading.Event()

    def _gate_s1(ctx):
        if ctx is not None and ctx.study_uid == "S1":
            entered.set()
            release.wait(timeout=5.0)

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg"},
        queue_depth=1,
        compute_hook=_gate_s1,
    )
    try:
        pool = ThreadPoolExecutor(max_workers=4)
        fut_s1 = pool.submit(
            harness.stub.ProcessStudy,
            map_service_pb2.StudyRequest(
                study_uid="S1", input_path=str(payloads / "in_S1"), output_path=str(payloads / "out_S1")
            ),
        )
        assert entered.wait(timeout=5.0)

        # Duplicate S1 while S1 is in flight -> ALREADY_EXISTS
        with pytest.raises(grpc.RpcError) as exc_dup:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(
                    study_uid="S1", input_path=str(payloads / "in_S1"), output_path=str(payloads / "out_S1")
                )
            )
        assert exc_dup.value.code() == grpc.StatusCode.ALREADY_EXISTS

        # S2 fills the single queue slot
        fut_s2 = pool.submit(
            harness.stub.ProcessStudy,
            map_service_pb2.StudyRequest(
                study_uid="S2", input_path=str(payloads / "in_S2"), output_path=str(payloads / "out_S2")
            ),
        )
        # Wait briefly for S2 to enqueue
        deadline = time.monotonic() + 2.0
        while harness.ingress.queue.qsize() < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        # S3 hits queue full -> RESOURCE_EXHAUSTED
        with pytest.raises(grpc.RpcError) as exc_full:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(
                    study_uid="S3", input_path=str(payloads / "in_S3"), output_path=str(payloads / "out_S3")
                )
            )
        assert exc_full.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

        release.set()
        assert fut_s1.result(timeout=5.0).status == "OK"
        assert fut_s2.result(timeout=5.0).status == "OK"
        pool.shutdown(wait=True)
        assert STATE.status == IDLE
    finally:
        release.set()
        harness.close()


def test_writer_fault_inject_drains_inputs_and_next_study_recovers(tmp_path, monkeypatch):
    payloads = tmp_path / "payloads"
    _make_synthetic_dicom(payloads / "in_bad", study_id="S-BAD")
    _make_synthetic_dicom(payloads / "in_good", study_id="S-GOOD")

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg", "sr_done": "write_sr"},
    )
    try:
        monkeypatch.setenv("MAP_GRPC_FAULT_INJECT", "write_seg")
        with pytest.raises(grpc.RpcError) as exc_fault:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(
                    study_uid="S-BAD", input_path=str(payloads / "in_bad"), output_path=str(payloads / "out_bad")
                )
            )
        assert exc_fault.value.code() == grpc.StatusCode.INTERNAL
        assert "stage_at_failure=write_seg" in exc_fault.value.details()
        assert not (payloads / "out_bad").exists()
        assert not list((tmp_path / "scratch").glob("study_*"))
        # Fault path must have drained the writer's declared input ports
        assert harness.last_writer_inputs["seg_done"].received_ports == ["seg_image", "study_selected_series_list"]

        # Subsequent healthy study succeeds cleanly on the same daemon
        monkeypatch.delenv("MAP_GRPC_FAULT_INJECT")
        resp = harness.stub.ProcessStudy(
            map_service_pb2.StudyRequest(
                study_uid="S-GOOD", input_path=str(payloads / "in_good"), output_path=str(payloads / "out_good")
            )
        )
        assert resp.status == "OK"
        assert (payloads / "out_good" / "SEG" / "seg.dcm").is_file()
        assert STATE.status == IDLE
    finally:
        harness.close()


def test_study_timeout_drain_keeps_uid_reserved_then_recovers(tmp_path, monkeypatch):
    payloads = tmp_path / "payloads"
    _make_synthetic_dicom(payloads / "in_slow", study_id="S-SLOW")
    _make_synthetic_dicom(payloads / "in_next", study_id="S-NEXT")
    monkeypatch.setenv("MAP_GRPC_STUDY_TIMEOUT", "0.15")

    entered = threading.Event()
    release = threading.Event()

    def _slow(ctx):
        if ctx is not None and ctx.study_uid == "S-SLOW":
            entered.set()
            release.wait(timeout=5.0)

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg"},
        compute_hook=_slow,
    )
    try:
        with pytest.raises(grpc.RpcError) as exc_to:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(
                    study_uid="S-SLOW", input_path=str(payloads / "in_slow"), output_path=str(payloads / "out_slow")
                )
            )
        assert exc_to.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        assert entered.is_set()

        # During drain window, same UID must still be rejected ALREADY_EXISTS
        with pytest.raises(grpc.RpcError) as exc_dup:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(
                    study_uid="S-SLOW", input_path=str(payloads / "in_slow"), output_path=str(payloads / "out_slow")
                )
            )
        assert exc_dup.value.code() == grpc.StatusCode.ALREADY_EXISTS

        # Release slow pipeline -> Egress drains and returns daemon to IDLE
        release.set()
        deadline = time.monotonic() + 3.0
        while STATE.status != IDLE and time.monotonic() < deadline:
            time.sleep(0.02)
        assert STATE.status == IDLE

        monkeypatch.setenv("MAP_GRPC_STUDY_TIMEOUT", "5")
        resp = harness.stub.ProcessStudy(
            map_service_pb2.StudyRequest(
                study_uid="S-NEXT", input_path=str(payloads / "in_next"), output_path=str(payloads / "out_next")
            )
        )
        assert resp.status == "OK"
    finally:
        release.set()
        harness.close()


def test_post_load_validator_failure_cleans_up_and_stays_idle(tmp_path):
    payloads = tmp_path / "payloads"
    _make_synthetic_dicom(payloads / "in_0", study_id="S-NOSEL")
    _make_synthetic_dicom(payloads / "in_1", study_id="S-OK")

    def _post_load(ctx, studies):
        if ctx.study_uid == "S-NOSEL":
            return ("series_select", "0 series matched selector rules")
        return None

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg"},
        post_load_validator=_post_load,
    )
    try:
        with pytest.raises(grpc.RpcError) as exc_err:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(
                    study_uid="S-NOSEL", input_path=str(payloads / "in_0"), output_path=str(payloads / "out_0")
                )
            )
        assert exc_err.value.code() == grpc.StatusCode.INTERNAL
        assert "stage_at_failure=series_select" in exc_err.value.details()
        assert not (payloads / "out_0").exists()
        assert STATE.status == IDLE

        resp = harness.stub.ProcessStudy(
            map_service_pb2.StudyRequest(
                study_uid="S-OK", input_path=str(payloads / "in_1"), output_path=str(payloads / "out_1")
            )
        )
        assert resp.status == "OK"
    finally:
        harness.close()


def test_daemon_crash_recovery_rebinds_and_serves_rpc(tmp_path):
    payloads = tmp_path / "payloads"
    in_dir = payloads / "in_rec"
    out_dir = payloads / "out_rec"
    _make_synthetic_dicom(in_dir, study_id="S-REC")

    attempts = {"n": 0}
    rpc_result: Dict[str, Any] = {}

    class _RecoveringApp:
        def run(self):
            attempts["n"] += 1
            h = _LoopbackHarness(payloads, done_ports={"seg_done": "write_seg"})
            if attempts["n"] == 1:
                # Crash without closing the server: daemon supervisor must stop it + reset STATE
                raise RuntimeError("simulated mid-run graph crash")
            try:
                resp = h.stub.ProcessStudy(
                    map_service_pb2.StudyRequest(study_uid="S-REC", input_path=str(in_dir), output_path=str(out_dir))
                )
                rpc_result["status"] = resp.status
            finally:
                h.close()

    code = run_serve_daemon(_RecoveringApp, max_recoveries=1, exit_process=False)
    assert code == 0
    assert attempts["n"] == 2
    assert rpc_result["status"] == "OK"
    assert (out_dir / "SEG" / "seg.dcm").is_file()


def test_expired_queued_study_is_skipped_without_running_pipeline(tmp_path, monkeypatch):
    payloads = tmp_path / "payloads"
    for uid in ("S-HOLD", "S-EXPIRE", "S-AFTER"):
        _make_synthetic_dicom(payloads / f"in_{uid}", study_id=uid)

    entered = threading.Event()
    release = threading.Event()
    ran_uids: List[str] = []

    def _track(ctx):
        if ctx is not None:
            ran_uids.append(ctx.study_uid)
            if ctx.study_uid == "S-HOLD":
                entered.set()
                release.wait(timeout=5.0)

    harness = _LoopbackHarness(
        payloads,
        done_ports={"seg_done": "write_seg"},
        queue_depth=2,
        compute_hook=_track,
    )
    try:
        pool = ThreadPoolExecutor(max_workers=2)
        monkeypatch.setenv("MAP_GRPC_STUDY_TIMEOUT", "5")
        fut_hold = pool.submit(
            harness.stub.ProcessStudy,
            map_service_pb2.StudyRequest(
                study_uid="S-HOLD",
                input_path=str(payloads / "in_S-HOLD"),
                output_path=str(payloads / "out_S-HOLD"),
            ),
        )
        assert entered.wait(timeout=5.0)

        # Queue S-EXPIRE with a very short timeout so it expires while still queued
        monkeypatch.setenv("MAP_GRPC_STUDY_TIMEOUT", "0.1")
        with pytest.raises(grpc.RpcError) as exc_exp:
            harness.stub.ProcessStudy(
                map_service_pb2.StudyRequest(
                    study_uid="S-EXPIRE",
                    input_path=str(payloads / "in_S-EXPIRE"),
                    output_path=str(payloads / "out_S-EXPIRE"),
                )
            )
        assert exc_exp.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED

        # Release S-HOLD -> S-EXPIRE must be skipped (never enter compute) and S-AFTER runs cleanly
        release.set()
        assert fut_hold.result(timeout=5.0).status == "OK"
        pool.shutdown(wait=True)

        monkeypatch.setenv("MAP_GRPC_STUDY_TIMEOUT", "5")
        resp = harness.stub.ProcessStudy(
            map_service_pb2.StudyRequest(
                study_uid="S-AFTER",
                input_path=str(payloads / "in_S-AFTER"),
                output_path=str(payloads / "out_S-AFTER"),
            )
        )
        assert resp.status == "OK"
        assert ran_uids == ["S-HOLD", "S-AFTER"]
        assert not (payloads / "out_S-EXPIRE").exists()
        assert STATE.status == IDLE
    finally:
        release.set()
        harness.close()
