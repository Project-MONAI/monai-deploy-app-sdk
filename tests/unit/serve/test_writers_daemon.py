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

"""Unit tests for ``ServeWriterMixin`` and ``run_serve_daemon``."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

from monai.deploy.serve.context import StudyContext, get_current, reset_for_tests, set_current
from monai.deploy.serve.daemon import run_serve_daemon
from monai.deploy.serve.publish import stage_dir_for
from monai.deploy.serve.state import IDLE, INITIALIZING, STATE
from monai.deploy.serve.writers import ServeWriterMixin


class _FakeSpec:
    def __init__(self):
        self.outputs = []

    def output(self, name):
        self.outputs.append(name)


class _FakeInput:
    def __init__(self, ports):
        self.received = []
        self._ports = set(ports)

    def receive(self, port):
        self.received.append(port)
        if port not in self._ports:
            raise RuntimeError("empty")
        return f"msg:{port}"


class _FakeOutput:
    def __init__(self):
        self.emitted = []

    def emit(self, data, name):
        self.emitted.append((name, data))


class _BaseWriter:
    def __init__(self, should_fail=False):
        self.output_folder = Path("/placeholder")
        self.should_fail = should_fail
        self.computed_folders = []

    def setup(self, spec):
        spec.output("base_out")

    def compute(self, op_input, op_output, context):
        self.computed_folders.append(self.output_folder)
        if self.should_fail:
            raise ValueError("disk full")
        return "ok"


class _TestServeWriter(ServeWriterMixin, _BaseWriter):
    _serve_stage = "write_seg"
    _serve_output_subdir = "SEG"
    _serve_input_ports = ("seg_image", "study_selected_series_list")


def test_serve_writer_mixin_staging_and_done(tmp_path):
    reset_for_tests()
    try:
        spec = _FakeSpec()
        writer = _TestServeWriter()
        writer.setup(spec)
        assert "done" in spec.outputs

        ctx = StudyContext(study_uid="S1", input_path=tmp_path / "in", output_path=tmp_path / "out")
        set_current(ctx)
        out = _FakeOutput()
        writer.compute(_FakeInput(["seg_image", "study_selected_series_list"]), out, None)

        expected = stage_dir_for(ctx.output_path, "S1") / "SEG"
        assert writer.computed_folders == [expected]
        assert ctx.failure is None
        assert out.emitted == [("done", {"study_uid": "S1", "stage": "write_seg"})]
    finally:
        reset_for_tests()


def test_serve_writer_mixin_fault_inject_drains_inputs(tmp_path, monkeypatch):
    reset_for_tests()
    monkeypatch.setenv("MAP_GRPC_FAULT_INJECT", "write_seg")
    try:
        writer = _TestServeWriter()
        ctx = StudyContext(study_uid="S2", input_path=tmp_path / "in", output_path=tmp_path / "out")
        set_current(ctx)
        inp = _FakeInput(["seg_image", "study_selected_series_list"])
        out = _FakeOutput()
        writer.compute(inp, out, None)

        assert writer.computed_folders == []
        assert inp.received == ["seg_image", "study_selected_series_list"]
        assert ctx.failure is not None
        assert ctx.failure[0] == "write_seg"
        assert out.emitted == [("done", {"study_uid": "S2", "stage": "write_seg"})]
    finally:
        reset_for_tests()


def test_serve_writer_mixin_swallows_exception_and_emits_done(tmp_path):
    reset_for_tests()
    try:
        writer = _TestServeWriter(should_fail=True)
        ctx = StudyContext(study_uid="S3", input_path=tmp_path / "in", output_path=tmp_path / "out")
        set_current(ctx)
        out = _FakeOutput()
        writer.compute(_FakeInput([]), out, None)

        assert ctx.failure == ("write_seg", "ValueError: disk full")
        assert out.emitted == [("done", {"study_uid": "S3", "stage": "write_seg"})]
    finally:
        reset_for_tests()


def test_run_serve_daemon_recovers_and_clears_crashed_state(tmp_path, monkeypatch):
    reset_for_tests()
    STATE.reset()
    monkeypatch.setenv("MAP_SCRATCH_ROOT", str(tmp_path / "scratch"))
    attempts = {"n": 0}
    stopped = {"n": 0}

    class _FakeApp:
        def run(self):
            attempts["n"] += 1
            STATE.mark_ready()
            if attempts["n"] == 1:
                scratch = tmp_path / "scratch" / "study_crashed"
                scratch.mkdir(parents=True)
                out = tmp_path / "out"
                stage = stage_dir_for(out, "S-crash")
                stage.mkdir(parents=True)
                ctx = StudyContext(
                    study_uid="S-crash", input_path=tmp_path / "in", output_path=out, scratch_path=scratch
                )
                set_current(ctx)
                STATE.begin_study("S-crash")
                raise RuntimeError("simulated graph crash")
            # Attempt 2: slot must be empty and STATE must be IDLE again
            assert get_current() is None
            assert STATE.status == IDLE

    try:
        with mock.patch(
            "monai.deploy.serve.daemon._stop_grpc_server_safe",
            side_effect=lambda: stopped.__setitem__("n", stopped["n"] + 1),
        ):
            code = run_serve_daemon(_FakeApp, max_recoveries=1, exit_process=False)
        assert code == 0
        assert attempts["n"] == 2
        assert stopped["n"] == 1
        assert not (tmp_path / "scratch" / "study_crashed").exists()
        assert not stage_dir_for(tmp_path / "out", "S-crash").exists()
    finally:
        reset_for_tests()
        STATE.reset()


def test_run_serve_daemon_interrupt_and_budget_exhausted(tmp_path, monkeypatch):
    STATE.reset()
    monkeypatch.setenv("MAP_SCRATCH_ROOT", str(tmp_path / "scratch"))

    class _InterruptApp:
        def run(self):
            raise KeyboardInterrupt

    assert run_serve_daemon(_InterruptApp, max_recoveries=2, exit_process=False) == 130

    class _CrashApp:
        def run(self):
            raise RuntimeError("boom")

    assert run_serve_daemon(_CrashApp, max_recoveries=0, exit_process=False) == 1
    assert STATE.status == INITIALIZING
