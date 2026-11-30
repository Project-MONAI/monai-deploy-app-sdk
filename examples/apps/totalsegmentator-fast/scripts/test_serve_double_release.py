#!/usr/bin/env python3
"""SRV-05 negative test (2/2) — a DOUBLE release must not double-execute a study.

CPU-only, headless, no GPU, no models, no DICOM. Plain Python operators over
the SDK re-exports (monai.deploy.core -> holoscan 4.2). Run:

    /tmp/monai-env/.venv/bin/python examples/apps/totalsegmentator-fast/scripts/test_serve_double_release.py

What it proves
--------------
The real SRV-05 hazard (Pitfall 6): a second release for the SAME study entry
would re-wake the entry operator and DOUBLE-EXECUTE the study. The ReleaseGuard
is set-once per entry: the first `release` fires the transport, any further
`release` for that entry is a logged NO-OP. This test drives the REAL guard
and proves exactly one compute per DISTINCT entry.

Graph: a `source` operator gated on an AsynchronousCondition (the Ingress
shape) whose compute appends to FIRES, emits on its output port, and re-parks
— so exactly one compute per accepted release is well-defined. Caveat 1: a
fresh AsynchronousCondition still fires once spontaneously at activation, so
the source ABSORBS that fire while the test is not yet ARMED (no emit, no FIRES
record, re-park) — only real (armed) releases count. The `sink` holds its own
AsynchronousCondition in READY so it consumes EVERY message (spike-B pattern;
a CountCondition(1) would latch after message 1 and backpressure the pipeline
— 32-SPIKE-VERDICTS fact A — making "sink received exactly 2 messages"
unmeasurable).

Driver sequence (releases through the REAL ReleaseGuard, fact-B SAFE transport):
  1. r1 = guard.release(e1)  (back-to-back)   -> must be True
  2. r2 = guard.release(e1)  (immediately)    -> must be False (logged NO-OP)
  3. wait <= 30 s for exactly one compute (FIRES == 1)
  4. r3 = guard.release(e1)  (after the fire) -> must be False (logged NO-OP)
  5. guard.forget(e1); e2 = fresh entry; r4 = guard.release(e2) -> True
  6. wait <= 30 s for the second compute (FIRES == 2)
  7. assert FIRES == 2 (one per DISTINCT entry, never 2 for one entry),
     guard.releases == 2, guard.noops == 2, sink received exactly 2 messages.

Termination model (build caveat)
--------------------------------
In this holoscan-cu13 4.2 build, `Application.run()` (via the run_async
future) does not reliably return when EVENT_NEVER is written to the
conditions from a plain Python thread on a dormant graph (see the
test_serve_forgotten_release.py module docstring and
32-CONDITION-NEGATIVE-TESTS.md). The verdict is therefore gated on the
OBSERVATIONS (exactly-once execution), and the guaranteed session bound is the
300 s watchdog (os._exit(2)) plus a final hard os._exit(0/1). A best-effort
NEVER-on-all teardown is attempted and logged (informational).

Machine-parseable lines:
    release #1 (e1): True
    release #2 (e1, immediate double): False [expected False, logged NO-OP]
    release #3 (e1, after fire): False [expected False, logged NO-OP]
    release #4 (e2, fresh entry): True [expected True]
    FIRES=2 SINK_GOT=2 guard.releases=2 guard.noops=2
    VERDICT: DOUBLE_RELEASE_GUARDED
Exit 0 on all asserts; else failure details + VERDICT: DOUBLE_RELEASE_UNGUARDED
+ exit 1 (watchdog trip = exit 2).
"""

import os
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore", message=".*stack size.*")

# flat import of the pure-stdlib serve_release module (no ML deps in it)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "my_app")))
import serve_release  # noqa: E402

from monai.deploy.conditions import AsynchronousCondition, AsynchronousEventState  # noqa: E402
from monai.deploy.core import Application, Operator  # noqa: E402

WAIT_BUDGET_S = 30.0
TEARDOWN_BUDGET_S = 10.0  # best-effort; NOT a verdict gate (build caveat above)
HARD_WATCHDOG_S = 300.0

FIRES = []  # one time.monotonic() per REAL source compute (phantom startup fire excluded)
SINK_GOT = 0
ARMED = threading.Event()  # spontaneous startup fire (caveat 1) absorbed while unset


def direct_transport(cond):
    """Fact-B SAFE transport: direct cross-thread EVENT_DONE + notify."""
    cond.event_state = AsynchronousEventState.EVENT_DONE
    cond.notify_scheduler()


class Source(Operator):
    """Woken entry operator (Ingress shape): one compute per accepted release."""

    def __init__(self, fragment, cond, *args, **kwargs):
        self._cond = cond
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.output("x")

    def compute(self, op_input, op_output, context):
        if not ARMED.is_set():
            # Absorb the spontaneous startup fire (32-SPIKE-VERDICTS caveat 1)
            # — the build-time WAITING write does not survive to activation.
            # No emit / no FIRES record: the phantom never counts as a study.
            self._cond.event_state = AsynchronousEventState.EVENT_WAITING
            return
        FIRES.append(time.monotonic())
        op_output.emit({"v": len(FIRES)}, "x")
        self._cond.event_state = AsynchronousEventState.EVENT_WAITING  # re-park


class Sink(Operator):
    """Held in READY for the whole run so it consumes every message (spike B)."""

    def __init__(self, fragment, cond, *args, **kwargs):
        self._cond = cond
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.input("x")

    def compute(self, op_input, op_output, context):
        global SINK_GOT
        op_input.receive("x")
        SINK_GOT += 1


class ProbeApp(Application):
    def compose(self):
        # Parked at init (best effort — caveat 1: the source also absorbs the
        # startup fire while not ARMED, so the build-time write is belt+braces).
        self._src_cond = AsynchronousCondition(self, name="src_cond")
        self._src_cond.event_state = AsynchronousEventState.EVENT_WAITING
        self._sink_cond = AsynchronousCondition(self, name="sink_cond")
        self._sink_cond.event_state = AsynchronousEventState.READY
        self._source = Source(self, self._src_cond)
        self._sink = Sink(self, self._sink_cond)
        self.add_flow(self._source, self._sink, {("x", "x")})


def wait_for_compose(app, ref_names, timeout_s=20.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(getattr(app, n, None) is not None for n in ref_names):
            return True
        time.sleep(0.05)
    return False


def teardown(app, fut, label="GRAPH"):
    """Best-effort clean shutdown (informational, NOT a verdict gate)."""
    t0 = time.monotonic()
    for cond in (app._src_cond, app._sink_cond):
        cond.event_state = AsynchronousEventState.EVENT_NEVER
        cond.notify_scheduler()
    try:
        fut.result(timeout=TEARDOWN_BUDGET_S)
        print(f"{label} teardown: run() returned in {time.monotonic() - t0:.1f}s after NEVERs", flush=True)
    except Exception as exc:
        print(
            f"{label} teardown: run() did not return within {TEARDOWN_BUDGET_S:.0f}s "
            f"({type(exc).__name__}) — build caveat, process exits via os._exit (session bound holds)",
            flush=True,
        )


def wait_until(pred, budget):
    deadline = time.monotonic() + budget
    while not pred() and time.monotonic() < deadline:
        time.sleep(0.1)
    return pred()


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (300 s hard limit) — deadlock escaped the bound", flush=True)
    print("VERDICT: DOUBLE_RELEASE_UNGUARDED", flush=True)
    os._exit(2)


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    t0 = time.monotonic()

    guard = serve_release.ReleaseGuard(direct_transport)
    app = ProbeApp()
    fut = app.run_async()
    if not wait_for_compose(app, ("_src_cond", "_sink_cond")):
        print("FAIL: compose refs never appeared", flush=True)
        os._exit(1)
    cond = app._src_cond

    failures = []

    # Startup grace: absorb the spontaneous activation-time fire (caveat 1).
    time.sleep(2.0)
    ARMED.set()

    # 1+2: back-to-back double release on entry 1.
    e1 = object()
    r1 = guard.release(e1, cond)
    r2 = guard.release(e1, cond)
    print(f"release #1 (e1): {r1}", flush=True)
    print(f"release #2 (e1, immediate double): {r2} [expected False, logged NO-OP]", flush=True)
    if not r1:
        failures.append("r1 expected True")
    if r2:
        failures.append("r2 expected False (set-once guard)")

    # 3: exactly one compute for entry 1.
    if not wait_until(lambda: len(FIRES) >= 1, WAIT_BUDGET_S):
        failures.append(f"first compute never landed (FIRES={len(FIRES)})")
    time.sleep(1.0)  # settle: the NO-OP must not have queued a second compute
    if len(FIRES) != 1:
        failures.append(f"double execution detected: FIRES={len(FIRES)} after settle (expected 1)")

    # 4: third release on the same (already fired) entry -> NO-OP.
    r3 = guard.release(e1, cond)
    print(f"release #3 (e1, after fire): {r3} [expected False, logged NO-OP]", flush=True)
    if r3:
        failures.append("r3 expected False (set-once guard)")
    time.sleep(1.0)
    if len(FIRES) != 1:
        failures.append(f"third release executed: FIRES={len(FIRES)} (expected 1)")

    # 5+6: forget e1, admit a fresh entry 2 -> fires exactly once.
    guard.forget(e1)
    e2 = object()
    r4 = guard.release(e2, cond)
    print(f"release #4 (e2, fresh entry): {r4} [expected True]", flush=True)
    if not r4:
        failures.append("r4 expected True (fresh entry after forget)")
    if not wait_until(lambda: len(FIRES) >= 2, WAIT_BUDGET_S):
        failures.append(f"second compute never landed (FIRES={len(FIRES)})")
    time.sleep(1.0)
    if len(FIRES) != 2:
        failures.append(f"spurious third compute: FIRES={len(FIRES)} (expected 2)")

    # Final asserts (one compute per DISTINCT entry).
    print(f"FIRES={len(FIRES)} SINK_GOT={SINK_GOT} guard.releases={guard.releases} guard.noops={guard.noops}", flush=True)
    if len(FIRES) != 2:
        failures.append(f"FIRES={len(FIRES)} (expected 2: one per distinct entry)")
    if guard.releases != 2:
        failures.append(f"guard.releases={guard.releases} (expected 2)")
    if guard.noops != 2:
        failures.append(f"guard.noops={guard.noops} (expected 2)")
    if SINK_GOT != 2:
        failures.append(f"SINK_GOT={SINK_GOT} (expected 2)")

    teardown(app, fut)

    if failures:
        for f in failures:
            print(f"FAIL: {f}", flush=True)
        print("VERDICT: DOUBLE_RELEASE_UNGUARDED", flush=True)
        os._exit(1)
    print(f"VERDICT: DOUBLE_RELEASE_GUARDED (total wall {time.monotonic() - t0:.1f}s)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
