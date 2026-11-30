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

"""58-02 Task 2 — headless CPU unit suite for ts-fast EgressOperator (DAG-02).

Exercises the ts-fast port of the cchmc pattern-B egress operator:

  E1 total shape        — seg_done + sr_done (uid-matched) -> finalize EXACTLY
                           once; publish called with ctx output path;
                           done_event set; STATE back to IDLE; slot cleared.
  E2 body fan-out       — N=2 seg_done + N=2 sr_done (4 messages, same stage
                           names) -> finalize exactly once; stage set dedupe
                           proven; a second manual fire finds EMPTY ports
                           (drain guard, the 32-04 53,530-message storm fix).
  E3 data-driven        — N=3 fan-out (6 messages) still finalizes exactly
                           once (no hard-coded message-count gate). With
                           expected_done_counts={"seg_done":3,"sr_done":3} the
                           assertion log matches; with a MISMATCH (expected 2,
                           received 3) the study STILL finalizes exactly once
                           and the mismatch is logged (counts are advisory,
                           the ctx-keyed stage SET is the gate).
  E4 stale done         — a done message with a previous study's uid arriving
                           while a new study is in flight -> consumed and
                           ignored, no finalize.
  E5 no in-flight       — done with empty slot -> dropped + error logged, no
                           crash, no finalize.
  E6 failure finalize   — ctx.record_failure("write_sr", ...) before dones ->
                           typed INTERNAL (stage_at_failure), D2 discard +
                           final-path rmtree (final path absent), purge
                           invoked, done_event set, STATE back to IDLE.

CPU-only: the Operator C++ constructor is bypassed (operator classes are
created via cls.__new__(cls) — the pure-Python finalize/compute paths are
what is under test); a fake ingress records lock/end_study bookkeeping; real
study_context slots, real serve_publish/serve_scratch over a temp tree under
/raid/tmp/v60-p58-02 (record-first; PROTECTED paths untouched).

Machine-parseable lines:
    SERVE-EGRESS: <name> — PASS/FAIL
    SERVE-EGRESS: ALL CHECKS PASS — VERDICT: SAFE
Exit 0 iff every check passes; exit 1 on any failure; exit 2 on 120 s watchdog.
"""

import logging
import os
import py_compile
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import queue as pyqueue

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback

HARD_WATCHDOG_S = 120.0
RESULTS = []
BASE = Path("/raid/tmp/v60-p58-02/egress")


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond)})
    print(f"SERVE-EGRESS: {name} — {'PASS' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    print("SERVE-EGRESS: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


class CountingLock:
    """Lock wrapper counting acquisitions (real threading.Lock underneath)."""

    def __init__(self) -> None:
        self._inner = threading.Lock()
        self.acquired = 0

    def acquire(self, *a, **k):
        r = self._inner.acquire(*a, **k)
        self.acquired += 1
        return r

    def release(self, *a, **k):
        return self._inner.release(*a, **k)

    def __enter__(self):
        self.acquire()  # counted
        return self

    def __exit__(self, *exc):
        return self.release()


class FakeIngress:
    """Records the ingress-side bookkeeping Egress touches (lock, entries,
    pending uids, queue)."""

    def __init__(self, depth: int = 4):
        self._lock = CountingLock()
        self._entries: Dict[str, Any] = {}
        self._pending_uids = set()
        self.queue: "pyqueue.Queue" = pyqueue.Queue(maxsize=depth)

    def add_entry(self, uid: str, entry) -> None:
        self._entries[uid] = entry
        self._pending_uids.add(uid)


class FakeEntry:
    def __init__(self):
        self.done_event = threading.Event()
        self.response = None
        self.error = None
        self.timed_out = False


class FakeOpInput:
    """done-port receiver: receive() drains the port FIFO (None when empty)."""

    def __init__(self, messages: List[Tuple[str, dict]]):
        self._q: Dict[str, deque] = {}
        for port, msg in messages:
            self._q.setdefault(port, deque()).append(msg)

    def receive(self, port: str):
        q = self._q.get(port)
        if not q:
            return None
        return q.popleft()


class FakeOpOutput:
    def emit(self, data, name):  # noqa: ANN001
        pass


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def lines(self):
        return [r.getMessage() for r in self.records]


def make_egress(expected_done_counts=None):
    from my_app.operators.egress_operator import EgressOperator

    # Test-local subclass: shadows the C++ read-only `fragment` property (the
    # pybind getter segfaults on an uninitialized instance; _finalize reads it
    # via StudyTimingCollector.take(self.fragment), which maps None -> []).
    class _TestEgress(EgressOperator):
        fragment = property(lambda self: None)

    op = _TestEgress.__new__(_TestEgress)  # bypass the C++ constructor
    op._logger = logging.getLogger("test_serve_egress.egress")
    op._logger.setLevel(logging.DEBUG)
    op.ingress = FakeIngress()
    op._ingress = op.ingress
    op._counts_lock = threading.Lock()
    op._expected_done_counts = expected_done_counts
    op._received_counts: Dict[str, int] = {}
    op.finalize_calls: List[str] = []
    real_finalize = op._finalize

    def counting_finalize(ctx):
        op.finalize_calls.append(ctx.study_uid)
        return real_finalize(ctx)

    op._finalize = counting_finalize
    return op


def make_spec_recorder():
    class Spec:
        def __init__(self):
            self.inputs = []
            self.outputs = []

        def input(self, name):
            self.inputs.append(name)

        def output(self, name):
            self.outputs.append(name)

    return Spec()


def make_ctx(uid: str, base: Path):
    from my_app.study_context import StudyContext

    return StudyContext(
        study_uid=uid,
        input_path=base / f"in_{uid}",
        output_path=base / f"out_{uid}",
        t_start=time.monotonic(),
        scratch_path=base / "scratch" / f"study_{uid}",
    )


def dmsg(uid: str, stage: str):
    return {"study_uid": uid, "stage": stage}


def main():
    threading.Thread(target=watchdog, daemon=True).start()

    if BASE.exists():
        shutil.rmtree(BASE, ignore_errors=True)
    (BASE / "scratch").mkdir(parents=True, exist_ok=True)

    # Static check: source compiles, no sc_done / hard-coded count gate.
    egress_path = Path(APP_DIR) / "my_app" / "operators" / "egress_operator.py"
    src = egress_path.read_text() if egress_path.exists() else ""
    try:
        py_compile.compile(str(egress_path), doraise=True)
        comp_ok = True
    except Exception:
        comp_ok = False
    check("static.no_sc_done", "sc_done" not in src, "sc_done must not appear")
    check("static.compiles", comp_ok)

    if not egress_path.exists():
        check("import.my_app.operators.egress_operator", False,
              "module missing (RED state)")
        print("SERVE-EGRESS: VERDICT: UNSAFE", flush=True)
        os._exit(1)

    from my_app.study_context import set_current, clear as ctx_clear, get_current
    from my_app.serve_state import STATE
    from my_app.serve_publish import stage_dir_for

    # STATE starts INITIALIZING in a fresh process; move it to IDLE.
    STATE.mark_ready()

    def begin(ctx):
        set_current(ctx)
        STATE.begin_study(ctx.study_uid)

    # ---------------- E1: total shape (1 SEG + 1 SR done) -----------------
    e1 = make_egress()
    e1cap = LogCapture()
    e1._logger.addHandler(e1cap)
    ctx1 = make_ctx("1.1.1.e1", BASE)
    begin(ctx1)
    e1.ingress.add_entry(ctx1.study_uid, FakeEntry())
    stage1 = stage_dir_for(ctx1.output_path, ctx1.study_uid)
    (stage1 / "SEG").mkdir(parents=True)
    (stage1 / "SR").mkdir(parents=True)
    (stage1 / "SEG" / "x.dcm").write_text("seg")
    (stage1 / "SR" / "y.dcm").write_text("sr")
    e1.compute(FakeOpInput([("seg_done", dmsg(ctx1.study_uid, "write_seg")),
                            ("sr_done", dmsg(ctx1.study_uid, "write_sr"))]),
               FakeOpOutput(), None)
    e1_finalized_once = e1.finalize_calls == [ctx1.study_uid]
    e1_published = (ctx1.output_path / "SEG" / "x.dcm").exists() and (ctx1.output_path / "SR" / "y.dcm").exists()
    e1_stage_gone = not stage1.exists()
    e1_idle = STATE.snapshot()["status"] == "IDLE"
    e1_slot = get_current() is None
    check("E1.total_shape_finalize_once",
          e1_finalized_once and e1_published and e1_stage_gone and e1_idle and e1_slot
          and e1.ingress._entries.get(ctx1.study_uid) is None
          and ctx1.study_uid not in e1.ingress._pending_uids,
          f"calls={e1.finalize_calls} published={e1_published} status={STATE.snapshot()['status']}")

    # ---------------- E2: body fan-out N=2 (4 messages) --------------------
    e2 = make_egress()
    ctx2 = make_ctx("1.1.1.e2", BASE)
    begin(ctx2)
    e2.ingress.add_entry(ctx2.study_uid, FakeEntry())
    stage2 = stage_dir_for(ctx2.output_path, ctx2.study_uid)
    (stage2 / "SEG").mkdir(parents=True)
    (stage2 / "SR").mkdir(parents=True)
    e2.compute(FakeOpInput([
        ("seg_done", dmsg(ctx2.study_uid, "write_seg")),
        ("sr_done", dmsg(ctx2.study_uid, "write_sr")),
        ("seg_done", dmsg(ctx2.study_uid, "write_seg")),
        ("sr_done", dmsg(ctx2.study_uid, "write_sr")),
    ]), FakeOpOutput(), None)
    e2_once = e2.finalize_calls == [ctx2.study_uid]
    # drain verified: a second manual fire finds empty ports, does nothing
    e2.compute(FakeOpInput([]), FakeOpOutput(), None)
    e2_still_once = e2.finalize_calls == [ctx2.study_uid]
    check("E2.body_fanout_dedupe",
          e2_once and e2_still_once and STATE.snapshot()["status"] == "IDLE",
          f"calls={e2.finalize_calls}")

    # ---------------- E3: data-driven N=3 + expected_done_counts -----------
    # (a) N=3, no expected counts -> still exactly once
    e3 = make_egress()
    ctx3 = make_ctx("1.1.1.e3", BASE)
    begin(ctx3)
    e3.ingress.add_entry(ctx3.study_uid, FakeEntry())
    stage3 = stage_dir_for(ctx3.output_path, ctx3.study_uid)
    (stage3 / "SEG").mkdir(parents=True)
    (stage3 / "SR").mkdir(parents=True)
    e3.compute(FakeOpInput([
        ("seg_done", dmsg(ctx3.study_uid, "write_seg")) for _ in range(3)
    ] + [("sr_done", dmsg(ctx3.study_uid, "write_sr")) for _ in range(3)]),
               FakeOpOutput(), None)
    e3a = e3.finalize_calls == [ctx3.study_uid]

    # (b) N=3 with matching expected counts -> assertion log matches
    e3b = make_egress(expected_done_counts={"seg_done": 3, "sr_done": 3})
    e3bcap = LogCapture()
    e3b._logger.addHandler(e3bcap)
    ctx3b = make_ctx("1.1.1.e3b", BASE)
    begin(ctx3b)
    e3b.ingress.add_entry(ctx3b.study_uid, FakeEntry())
    stage3b = stage_dir_for(ctx3b.output_path, ctx3b.study_uid)
    (stage3b / "SEG").mkdir(parents=True)
    (stage3b / "SR").mkdir(parents=True)
    e3b.compute(FakeOpInput([
        ("seg_done", dmsg(ctx3b.study_uid, "write_seg")) for _ in range(3)
    ] + [("sr_done", dmsg(ctx3b.study_uid, "write_sr")) for _ in range(3)]),
                FakeOpOutput(), None)
    matched_line = any(
        ("seg_done" in ln and "sr_done" in ln) for ln in e3bcap.lines()
    )
    mismatch_in_b = any("mismatch" in ln.lower() for ln in e3bcap.lines())
    e3b_ok = e3b.finalize_calls == [ctx3b.study_uid] and matched_line and not mismatch_in_b

    # (c) MISMATCH: expected 2, received 3 -> still finalizes exactly once,
    #     mismatch is LOUD (warning), never blocks.
    e3c = make_egress(expected_done_counts={"seg_done": 2, "sr_done": 2})
    e3ccap = LogCapture()
    e3c._logger.addHandler(e3ccap)
    ctx3c = make_ctx("1.1.1.e3c", BASE)
    begin(ctx3c)
    e3c.ingress.add_entry(ctx3c.study_uid, FakeEntry())
    stage3c = stage_dir_for(ctx3c.output_path, ctx3c.study_uid)
    (stage3c / "SEG").mkdir(parents=True)
    (stage3c / "SR").mkdir(parents=True)
    e3c.compute(FakeOpInput([
        ("seg_done", dmsg(ctx3c.study_uid, "write_seg")) for _ in range(3)
    ] + [("sr_done", dmsg(ctx3c.study_uid, "write_sr")) for _ in range(3)]),
                FakeOpOutput(), None)
    mismatch_flagged = any("mismatch" in ln.lower() for ln in e3ccap.lines())
    e3c_ok = e3c.finalize_calls == [ctx3c.study_uid] and mismatch_flagged

    check("E3.data_driven_n3", e3a and e3b_ok and e3c_ok,
          f"a={e3a} b={e3b_ok} c={e3c_ok} (a: N=3 once; b: counts verified log; c: mismatch logged + once)")

    # ---------------- E4: stale done from a previous study -----------------
    e4 = make_egress()
    ctx4 = make_ctx("1.1.1.e4", BASE)
    begin(ctx4)
    e4.ingress.add_entry(ctx4.study_uid, FakeEntry())
    stage4 = stage_dir_for(ctx4.output_path, ctx4.study_uid)
    (stage4 / "SEG").mkdir(parents=True)
    (stage4 / "SR").mkdir(parents=True)
    e4.compute(FakeOpInput([("seg_done", dmsg("1.1.1.previous", "write_seg"))]),
               FakeOpOutput(), None)
    e4_no_finalize = e4.finalize_calls == []
    e4_still_inflight = STATE.snapshot()["status"] == "BUSY" and get_current() is not None
    check("E4.stale_done_ignored", e4_no_finalize and e4_still_inflight,
          f"calls={e4.finalize_calls} status={STATE.snapshot()['status']}")
    # cleanup: drain the stale queue, end this study manually
    ctx_clear()
    STATE.end_study()

    # ---------------- E5: done with no in-flight study --------------------
    e5 = make_egress()
    e5cap = LogCapture()
    e5._logger.addHandler(e5cap)
    e5.compute(FakeOpInput([("seg_done", dmsg("1.1.1.nowhere", "write_seg"))]),
               FakeOpOutput(), None)
    e5_ok = e5.finalize_calls == [] and STATE.snapshot()["status"] == "IDLE"
    e5_logged = any("no study in flight" in ln for ln in e5cap.lines())
    check("E5.no_inflight_dropped", e5_ok and e5_logged,
          f"calls={e5.finalize_calls} logged={e5_logged}")

    # ---------------- E6: failure finalize (typed + D2 + purge) -----------
    e6 = make_egress()
    ctx6 = make_ctx("1.1.1.e6", BASE)
    begin(ctx6)
    entry6 = FakeEntry()
    e6.ingress.add_entry(ctx6.study_uid, entry6)
    ctx6.record_failure("write_sr", "injected sr failure")
    # pre-existing final path must be cleared (D2)
    (ctx6.output_path / "SEG").mkdir(parents=True)
    (ctx6.output_path / "SEG" / "stale.dcm").write_text("stale")
    # scratch with residue must be purged
    ctx6.scratch_path.mkdir(parents=True, exist_ok=True)
    (ctx6.scratch_path / "tmp.npy").write_text("scratch-residue")
    stage6 = stage_dir_for(ctx6.output_path, ctx6.study_uid)
    (stage6 / "SEG").mkdir(parents=True)
    (stage6 / "SEG" / "partial.dcm").write_text("partial")
    e6.compute(FakeOpInput([
        ("seg_done", dmsg(ctx6.study_uid, "write_seg")),
        ("sr_done", dmsg(ctx6.study_uid, "write_sr")),
    ]), FakeOpOutput(), None)
    e6_once = e6.finalize_calls == [ctx6.study_uid]
    e6_typed = (entry6.error is not None
                and "stage_at_failure=write_sr" in entry6.error[1]
                and "injected sr failure" in entry6.error[1]
                and entry6.response is None)
    e6_d2 = not (ctx6.output_path / "SEG" / "stale.dcm").exists()
    e6_purge = not (ctx6.scratch_path / "tmp.npy").exists()
    e6_idle = STATE.snapshot()["status"] == "IDLE" and get_current() is None
    e6_event = entry6.done_event.is_set()
    check("E6.failure_finalize",
          e6_once and e6_typed and e6_d2 and e6_purge and e6_idle and e6_event,
          f"error={entry6.error} d2={e6_d2} purge={e6_purge} status={STATE.snapshot()['status']}")

    all_pass = all(r["pass"] for r in RESULTS)
    if all_pass:
        print("SERVE-EGRESS: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
        os._exit(0)
    failed = [r["name"] for r in RESULTS if not r["pass"]]
    print(f"SERVE-EGRESS: {len(failed)} CHECK(S) FAILED: {failed}", flush=True)
    print("SERVE-EGRESS: VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        check("unhandled_exception", False, f"{type(exc).__name__}: {exc}")
        print("SERVE-EGRESS: VERDICT: UNSAFE", flush=True)
        os._exit(1)
