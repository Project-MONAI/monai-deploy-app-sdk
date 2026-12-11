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

"""Unit tests for ``EgressOperator`` and ``GrpcIngressOperator`` (Phase 2)."""

from __future__ import annotations

import queue as pyqueue
import threading
from types import SimpleNamespace
from unittest import mock

import grpc
import pytest

from monai.deploy.serve.context import StudyContext, get_current, reset_for_tests, set_current
from monai.deploy.serve.operators.egress import EgressOperator
from monai.deploy.serve.operators.grpc_ingress import GrpcIngressOperator, StudyEntry
from monai.deploy.serve.publish import stage_dir_for
from monai.deploy.serve.state import BUSY, IDLE, STATE


class _FakeSpec:
    def __init__(self):
        self.inputs = []
        self.outputs = []

    def input(self, name):
        self.inputs.append(name)

    def output(self, name):
        self.outputs.append(name)


class _FakeInputQueues:
    def __init__(self, data):
        self._data = {k: list(v) for k, v in data.items()}

    def receive(self, port):
        items = self._data.get(port, [])
        return items.pop(0) if items else None


class _FakeIngress:
    def __init__(self):
        self._lock = threading.Lock()
        self._entries = {}
        self._in_flight = None
        self._pending_uids = set()
        self.queue = pyqueue.Queue(maxsize=4)


def _make_fragment():
    try:
        from holoscan.core import Fragment

        return Fragment()
    except ImportError:
        return None


def test_egress_2port_and_3port_parameterization_and_publish(tmp_path):
    reset_for_tests()
    STATE.reset()
    STATE.mark_ready()
    try:
        ingress = _FakeIngress()
        egress = EgressOperator(
            fragment=_make_fragment(),
            ingress=ingress,
            done_ports={"seg_done": "write_seg", "sr_done": "write_sr"},
            expected_done_counts={"seg_done": 1, "sr_done": 1},
            timing_collector_fn=lambda _f: [
                {"operator": "infer", "duration_ms": 42.5},
                {"operator": "bad", "duration_ms": None},
            ],
        )
        spec = _FakeSpec()
        egress.setup(spec)
        assert spec.inputs == ["seg_done", "sr_done"]

        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        in_dir.mkdir()
        stage = stage_dir_for(out_dir, "S1")
        (stage / "SEG").mkdir(parents=True)
        (stage / "SEG" / "seg.dcm").write_bytes(b"seg-bytes")

        ctx = StudyContext(study_uid="S1", input_path=in_dir, output_path=out_dir)
        entry = StudyEntry(ctx=ctx, done_event=threading.Event())
        ingress._entries["S1"] = entry
        ingress._in_flight = entry
        ingress._pending_uids.add("S1")
        set_current(ctx)
        STATE.begin_study("S1")

        # Only seg_done arrived -> not finalized yet
        egress.compute(_FakeInputQueues({"seg_done": [{"study_uid": "S1", "stage": "write_seg"}]}), None, None)
        assert not entry.done_event.is_set()
        assert STATE.status == BUSY

        # sr_done arrives -> finalized, published, slot cleared, IDLE
        egress.compute(_FakeInputQueues({"sr_done": [{"study_uid": "S1", "stage": "write_sr"}]}), None, None)
        assert entry.done_event.is_set()
        assert entry.error is None
        assert entry.response.status == "OK"
        assert [(s.stage, s.duration_ms) for s in entry.response.stages] == [("infer", 42.5)]
        assert (out_dir / "SEG" / "seg.dcm").read_bytes() == b"seg-bytes"
        assert get_current() is None
        assert STATE.status == IDLE
    finally:
        reset_for_tests()
        STATE.reset()


def test_egress_publish_oserror_is_contained_and_unblocks(tmp_path):
    reset_for_tests()
    STATE.reset()
    STATE.mark_ready()
    try:
        ingress = _FakeIngress()
        egress = EgressOperator(fragment=_make_fragment(), ingress=ingress, done_ports={"seg_done": "write_seg"})

        ctx = StudyContext(study_uid="S-err", input_path=tmp_path / "in", output_path=tmp_path / "out")
        entry = StudyEntry(ctx=ctx, done_event=threading.Event())
        ingress._entries["S-err"] = entry
        ingress._in_flight = entry
        set_current(ctx)
        STATE.begin_study("S-err")

        # Stage dir intentionally missing -> publish_study raises OSError -> contained as INTERNAL
        egress.compute(_FakeInputQueues({"seg_done": [{"study_uid": "S-err", "stage": "write_seg"}]}), None, None)
        assert entry.done_event.is_set()
        assert entry.response is None
        assert entry.error is not None
        assert entry.error[0] == grpc.StatusCode.INTERNAL
        assert "publish_failed" in entry.error[1]
        assert get_current() is None
        assert STATE.status == IDLE
    finally:
        reset_for_tests()
        STATE.reset()


def test_ingress_validate_traversal_disjointness_and_hooks(tmp_path):
    root = tmp_path / "payloads"
    in_dir = root / "in_study"
    out_dir = root / "out_study"
    in_dir.mkdir(parents=True)
    (in_dir / "slice0.dcm").write_bytes(b"fake")

    seen_preflight = []

    def _preflight(ctx, files):
        seen_preflight.append((ctx.study_uid, len(files)))
        if ctx.study_uid == "REJECT-ME":
            return (grpc.StatusCode.INVALID_ARGUMENT, "preflight rejected")
        return None

    ingress = GrpcIngressOperator(
        fragment=_make_fragment(),
        payloads_root=root,
        preflight_validator=_preflight,
        start_server=False,
    )

    # Path traversal outside payloads_root
    req_escape = SimpleNamespace(study_uid="S1", input_path=str(tmp_path), output_path=str(out_dir))
    _, err = ingress._validate(req_escape)
    assert err is not None
    assert err[0] == grpc.StatusCode.INVALID_ARGUMENT

    # Output == payloads_root rejected
    req_root_out = SimpleNamespace(study_uid="S1", input_path=str(in_dir), output_path=str(root))
    _, err = ingress._validate(req_root_out)
    assert err is not None
    assert "dedicated subdirectory" in err[1]

    # Output overlapping input rejected
    req_overlap = SimpleNamespace(study_uid="S1", input_path=str(in_dir), output_path=str(in_dir / "sub"))
    _, err = ingress._validate(req_overlap)
    assert err is not None
    assert "overlap" in err[1]

    # Valid StudyInstanceUID match + preflight pass/reject (mock pydicom.dcmread)
    fake_ds = SimpleNamespace(StudyID="", StudyInstanceUID="1.2.840.999")
    fake_pydicom = SimpleNamespace(dcmread=lambda *_a, **_kw: fake_ds)
    with mock.patch.dict("sys.modules", {"pydicom": fake_pydicom}):
        req_ok = SimpleNamespace(study_uid="1.2.840.999", input_path=str(in_dir), output_path=str(out_dir))
        ctx, err = ingress._validate(req_ok)
        assert err is None
        assert ctx is not None
        assert ctx.study_uid == "1.2.840.999"
        assert seen_preflight == [("1.2.840.999", 1)]

        # Preflight rejection
        fake_ds_rej = SimpleNamespace(StudyID="REJECT-ME", StudyInstanceUID="")
        fake_pydicom.dcmread = lambda *_a, **_kw: fake_ds_rej
        req_rej = SimpleNamespace(study_uid="REJECT-ME", input_path=str(in_dir), output_path=str(out_dir))
        ctx_r, err_r = ingress._validate(req_rej)
        assert ctx_r is None
        assert err_r == (grpc.StatusCode.INVALID_ARGUMENT, "preflight rejected")


def test_egress_rejects_empty_done_ports():
    frag = _make_fragment()
    ingress = _FakeIngress()
    with pytest.raises(ValueError, match="at least one"):
        EgressOperator(fragment=frag, ingress=ingress, done_ports={})
