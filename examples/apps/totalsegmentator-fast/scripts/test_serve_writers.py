#!/usr/bin/env python3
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

"""58-02 Task 1 — CPU unit suite for ts-fast serve_writers (DAG-02, D-57-1).

Targets my_app/serve_writers.py (NEW file, ported from cchmc-nnunet-fast with
the ts-fast delta: SEG+SR writers only, NO SC, plus ServeSegEmitOperator per
the BINDING D-57-1 spec in 57-DECISIONS.md):

  M1 mixin staging      — per-compute output folder ==
                          stage_dir_for(ctx.output_path, ctx.study_uid)/"SEG"
                          (and "SR" for the SR wrapper); done emitted;
                          super().compute reached (timing path preserved).
  M2 fault injection    — MAP_GRPC_FAULT_INJECT=write_seg -> record_failure at
                          that stage, done STILL emitted, base compute NOT called.
  M3 failure path       — base compute raises -> typed failure recorded, done
                          still emitted (finally), graph would not crash.
  M4 D-57-1 emit off    — HOLOSCAN_EMIT_NPY=0 -> compute returns before any
                          write: zero files anywhere, exact log line
                          "serve emit disabled (HOLOSCAN_EMIT_NPY=0)".
  M5 D-57-1 emit on     — HOLOSCAN_EMIT_NPY=1 -> resolved emit dir ==
                          ctx.scratch_path/"npy" (unit-proven via
                          _serve_resolve_emit_dir AND end-to-end: the base
                          single-part compute writes the dev npy + meta there,
                          never to the published output path).
  M6 no done port       — ServeSegEmitOperator declares NO "done" output
                          (it is dev evidence, not an RPC-completion signal).

CPU-only: no GPU, no real DICOM writing — the Timed* base compute is stubbed
on the CLASS (restored after each case) so the mixin's routing, fault,
failure, and done-emit mechanics are what is under test.

House gate conventions: machine lines
    SERVE-WRITERS: <name> — PASS/FAIL
    SERVE-WRITERS: ALL CHECKS PASS — VERDICT: SAFE
flush=True, exit 0 all-pass / 1 failure / 2 watchdog (120 s).
"""

import contextlib
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Import BEFORE the app modules: D-57-1's batch module gate
# (_EMIT_NPY_ENABLED in operators/seg_emit_operator.py) reads the env at
# IMPORT time. M5 runs the base compute for real, so the gate must be ON
# at import; M4 toggles the env at COMPUTE time (the serve subclass gate is
# computed-time by design).
os.environ["HOLOSCAN_EMIT_NPY"] = "1"

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback

HARD_WATCHDOG_S = 120.0
RESULTS: List[Dict[str, Any]] = []

# Record-first temp area (OPS-02/03): never /tmp, never PROTECTED paths.
BASE = Path("/raid/tmp/v60-p58-02/writers")


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    print("SERVE-WRITERS: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


def check(name: str, cond: bool, detail: str = "") -> bool:
    RESULTS.append({"name": name, "pass": bool(cond)})
    print(f"SERVE-WRITERS: {name} — {'PASS' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


class LogCapture(logging.Handler):
    """Captures records emitted on the attached logger (and children)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def lines(self) -> List[str]:
        return [r.getMessage() for r in self.records]


class FakeInput:
    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        self._d = data or {}

    def receive(self, name: str) -> Any:
        return self._d.get(name)


class FakeOutput:
    def __init__(self) -> None:
        self.emits: List[Tuple[Any, str]] = []

    def emit(self, data: Any, name: str) -> None:
        self.emits.append((data, name))


def main() -> None:
    threading.Thread(target=watchdog, daemon=True).start()

    if BASE.exists():
        import shutil

        shutil.rmtree(BASE, ignore_errors=True)
    (BASE / "out").mkdir(parents=True, exist_ok=False)
    (BASE / "scratch").mkdir(parents=True, exist_ok=False)

    # Deferred import: RED on a missing my_app.serve_writers module.
    try:
        from my_app.study_context import (  # noqa: E402
            StudyContext,
            get_current,
            reset_for_tests,
            set_current,
        )
        from my_app.serve_publish import stage_dir_for  # noqa: E402
        from my_app.serve_writers import (  # noqa: E402
            _ServeWriterMixin,
            ServeSegEmitOperator,
            ServeTimedDICOMSegmentationWriterOperator,
            ServeTimedDICOMTextSRWriterOperator,
        )
        from my_app.app import (  # noqa: E402
            TimedDICOMSegmentationWriterOperator,
            TimedDICOMTextSRWriterOperator,
        )
    except ImportError as exc:
        check("import.my_app.serve_writers", False, f"ImportError: {exc}")
        print("SERVE-WRITERS: VERDICT: UNSAFE", flush=True)
        os._exit(1)

    class FakeSpec:
        def __init__(self) -> None:
            self.inputs: List[str] = []
            self.outputs: List[str] = []

        def input(self, name: str) -> None:
            self.inputs.append(name)

        def output(self, name: str) -> None:
            self.outputs.append(name)

    def new_writer(cls, name: str):
        """Build a REAL instance of the serve writer class without running the
        C++ Operator constructor (holoscan 4.2 initializes the C++ base in
        Operator.__init__, which needs a live Fragment/graph). cls.__new__(cls)
        bypasses __init__ (pybind11's C-level __new__ allows this); the
        mixin's compute is pure Python and only touches _logger + output_folder,
        and the Timed* base compute is stubbed per case."""
        op = cls.__new__(cls)
        op._logger = logging.getLogger(f"test_serve_writers.{name}")
        op._logger.setLevel(logging.DEBUG)
        op.output_folder = None
        return op

    def make_ctx(uid: str = "1.2.3.test.55.3") -> StudyContext:
        return StudyContext(
            study_uid=uid,
            input_path=BASE / "in",
            output_path=BASE / "out" / uid,
            scratch_path=BASE / "scratch" / f"study_{uid}",
        )

    @contextlib.contextmanager
    def patched_base_compute(base_cls, calls: List[bool], exc: Optional[Exception] = None):
        """Replace the Timed* base compute with a recording stub for one case
        (restored on exit) — the unit tests the MIXIN's mechanics, not the
        DICOM writers (covered by the batch suites)."""
        orig = base_cls.compute

        def stub(self, op_input, op_output, context):  # noqa: ANN001
            calls.append(True)
            if exc is not None:
                raise exc
            return "base-computed"

        base_cls.compute = stub
        try:
            yield
        finally:
            base_cls.compute = orig

    def done_msgs(emits: List[Tuple[Any, str]], stage: str, uid: str):
        return [
            d
            for (d, n) in emits
            if n == "done" and isinstance(d, dict) and d.get("stage") == stage
            and d.get("study_uid") == uid
        ]

    try:
        # ---- M1: per-compute staging folder + done emit (SEG and SR) ------
        ctx = make_ctx()
        set_current(ctx)
        cap = LogCapture()
        uid = ctx.study_uid
        expected_seg = stage_dir_for(ctx.output_path, uid) / "SEG"
        expected_sr = stage_dir_for(ctx.output_path, uid) / "SR"

        seg_calls: List[bool] = []
        seg_op = new_writer(ServeTimedDICOMSegmentationWriterOperator, "seg")
        seg_op._logger.addHandler(cap)
        with patched_base_compute(TimedDICOMSegmentationWriterOperator, seg_calls):
            out = FakeOutput()
            ret = seg_op.compute(FakeInput(), out, None)
        # Static MRO wiring check on the REAL classes (no instantiation needed):
        # mixin FIRST so its setup/compute win; base is the real Timed* class.
        mro_seg = ServeTimedDICOMSegmentationWriterOperator.__mro__
        mro_sr = ServeTimedDICOMTextSRWriterOperator.__mro__
        m1_mro = (
            mro_seg.index(_ServeWriterMixin) < mro_seg.index(TimedDICOMSegmentationWriterOperator)
            and mro_sr.index(_ServeWriterMixin) < mro_sr.index(TimedDICOMTextSRWriterOperator)
            and ServeTimedDICOMSegmentationWriterOperator._serve_stage == "write_seg"
            and ServeTimedDICOMSegmentationWriterOperator._serve_output_subdir == "SEG"
            and ServeTimedDICOMTextSRWriterOperator._serve_stage == "write_sr"
            and ServeTimedDICOMTextSRWriterOperator._serve_output_subdir == "SR"
        )
        m1_seg_folder = seg_op.output_folder == expected_seg
        m1_seg_done = len(done_msgs(out.emits, "write_seg", uid)) == 1
        m1_seg_super = len(seg_calls) == 1 and ret == "base-computed"

        sr_calls: List[bool] = []
        sr_op = new_writer(ServeTimedDICOMTextSRWriterOperator, "sr")
        with patched_base_compute(TimedDICOMTextSRWriterOperator, sr_calls):
            out2 = FakeOutput()
            sr_op.compute(FakeInput(), out2, None)
        m1_sr_folder = sr_op.output_folder == expected_sr
        m1_sr_done = len(done_msgs(out2.emits, "write_sr", uid)) == 1

        check(
            "M1.mixin_staging_seg_sr",
            m1_mro and m1_seg_folder and m1_seg_done and m1_seg_super
            and m1_sr_folder and m1_sr_done and len(sr_calls) == 1,
            f"mro={m1_mro} seg_folder={seg_op.output_folder} (want {expected_seg}) "
            f"seg_done={m1_seg_done} sr_folder={sr_op.output_folder} (want {expected_sr})",
        )

        # ---- M2: fault injection -> record_failure + done, no base call ---
        reset_for_tests()
        ctx2 = make_ctx("1.2.3.test.55.4")
        set_current(ctx2)
        fault_calls: List[bool] = []
        fault_op = new_writer(ServeTimedDICOMSegmentationWriterOperator, "seg_fault")
        os.environ["MAP_GRPC_FAULT_INJECT"] = "write_seg"
        try:
            with patched_base_compute(TimedDICOMSegmentationWriterOperator, fault_calls):
                out3 = FakeOutput()
                fault_op.compute(FakeInput(), out3, None)
        finally:
            del os.environ["MAP_GRPC_FAULT_INJECT"]
        m2 = (
            ctx2.failure is not None
            and ctx2.failure[0] == "write_seg"
            and "MAP_GRPC_FAULT_INJECT" in ctx2.failure[1]
            and len(done_msgs(out3.emits, "write_seg", ctx2.study_uid)) == 1
            and len(fault_calls) == 0
        )
        check(
            "M2.fault_inject_write_seg",
            m2,
            f"failure={ctx2.failure} base_calls={len(fault_calls)}",
        )

        # ---- M3: base compute raises -> failure recorded, done emitted ----
        reset_for_tests()
        ctx3 = make_ctx("1.2.3.test.55.5")
        set_current(ctx3)
        raise_calls: List[bool] = []
        raise_op = new_writer(ServeTimedDICOMTextSRWriterOperator, "sr_raise")
        out4 = FakeOutput()
        with patched_base_compute(
            TimedDICOMTextSRWriterOperator, raise_calls, exc=RuntimeError("boom")
        ):
            raise_op.compute(FakeInput(), out4, None)
        m3 = (
            ctx3.failure is not None
            and ctx3.failure[0] == "write_sr"
            and "boom" in ctx3.failure[1]
            and len(done_msgs(out4.emits, "write_sr", ctx3.study_uid)) == 1
            and len(raise_calls) == 1
        )
        check(
            "M3.base_compute_raises",
            m3,
            f"failure={ctx3.failure} done={[d for (d, n) in out4.emits]}",
        )

        # ---- M4: D-57-1, HOLOSCAN_EMIT_NPY=0 -> no-op, exact log line -----
        reset_for_tests()
        ctx4 = make_ctx("1.2.3.test.55.6")
        set_current(ctx4)
        # Test-local subclass: shadows the C++ read-only `fragment` property
        # (reading it on an uninitialized pybind instance segfaults). The
        # production ServeSegEmitOperator is untouched; the base single-part
        # compute only needs fragment for get_study_id, which maps None -> "unknown".
        class _TestEmit(ServeSegEmitOperator):
            fragment = property(lambda self: None)

        emit_op = _TestEmit.__new__(_TestEmit)
        emit_op._logger = logging.getLogger("test_serve_writers.emit")
        emit_op._logger.setLevel(logging.DEBUG)
        emit_op._mode = "single"
        emit_op._part = "organs"
        emit_op._offset = 0
        emit_op._base_name = "total"
        emit_op._output_dir = BASE / "out" / "should_not_be_used"
        cap4 = LogCapture()
        emit_op._logger.addHandler(cap4)
        os.environ["HOLOSCAN_EMIT_NPY"] = "0"
        try:
            emit_op.compute(FakeInput(), FakeOutput(), None)
        finally:
            os.environ["HOLOSCAN_EMIT_NPY"] = "1"
        m4_dir_absent = not (ctx4.scratch_path / "npy").exists()
        m4_no_out = not any((BASE / "out").rglob("*.npy"))
        m4_log = any(
            "serve emit disabled (HOLOSCAN_EMIT_NPY=0)" in ln for ln in cap4.lines()
        )
        check(
            "M4.d57_1_emit_disabled",
            m4_dir_absent and m4_no_out and m4_log,
            f"npy_dir_absent={m4_dir_absent} no_npy_in_out={m4_no_out} log={m4_log}",
        )

        # ---- M5: D-57-1, HOLOSCAN_EMIT_NPY=1 -> scratch_path/"npy" --------
        reset_for_tests()
        ctx5 = make_ctx("1.2.3.test.55.7")
        set_current(ctx5)
        import numpy as np

        small = np.zeros((2, 2, 2), dtype=np.uint8)
        data = {
            "seg_merged": small,
            "seg_merged_dicom": small.copy(),
            "preprocessed_meta": {},
        }
        # (a) routing unit: the tiny resolver picks scratch/"npy" and creates it
        resolved = emit_op._serve_resolve_emit_dir(ctx5)
        m5_resolve = resolved == ctx5.scratch_path / "npy" and resolved.is_dir()
        # (b) end-to-end: base compute writes the dev npy + meta into it,
        #     and NOTHING lands under the (would-be) published output path.
        out5 = FakeOutput()
        emit_op.compute(FakeInput(data), out5, None)
        npy_dir = ctx5.scratch_path / "npy"
        files = sorted(p.name for p in npy_dir.glob("*")) if npy_dir.is_dir() else []
        m5_files = (
            npy_dir.is_dir()
            and "seg_organs_modelspace.npy" in files
            and "seg_organs_dicom.npy" in files
            and "emit_meta.json" in files
        )
        m5_opdir = Path(emit_op._output_dir) == npy_dir
        m5_no_publish_leak = not any((BASE / "out").rglob("*.npy"))
        check(
            "M5.d57_1_emit_to_scratch",
            m5_resolve and m5_files and m5_opdir and m5_no_publish_leak,
            f"resolve={resolved} files={files} opdir={emit_op._output_dir}",
        )

        # ---- M6: ServeSegEmitOperator declares NO "done" output -----------
        reset_for_tests()
        spec = FakeSpec()
        emit_op.setup(spec)
        m6 = "done" not in spec.outputs and len(spec.outputs) == 0
        check(
            "M6.no_done_port",
            m6,
            f"inputs={spec.inputs} outputs={spec.outputs}",
        )

        # slot hygiene: nothing left in the single slot after the suite body
        check("slot.cleared_after_suite", get_current() is None,
              f"leftover={get_current() and get_current().study_uid}")
    except Exception as exc:  # noqa: BLE001
        check("unhandled_exception", False, f"{type(exc).__name__}: {exc}")

    # hard sweep: no stray npy under the would-be published output tree
    stray = list((BASE / "out").rglob("*.npy"))
    if stray:
        check("sweep.no_npy_under_output", False, f"stray={stray}")

    if all(r["pass"] for r in RESULTS):
        print("SERVE-WRITERS: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
        os._exit(0)
    failed = [r["name"] for r in RESULTS if not r["pass"]]
    print(f"SERVE-WRITERS: {len(failed)} CHECK(S) FAILED: {failed}", flush=True)
    print("SERVE-WRITERS: VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    main()
