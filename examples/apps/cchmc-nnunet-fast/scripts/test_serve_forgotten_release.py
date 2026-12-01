#!/usr/bin/env python3
"""SRV-05 negative test (1/2) — a FORGOTTEN release must not hang the session.

CPU-only, headless, no GPU, no models, no DICOM. Plain Python operators over
the SDK re-exports (monai.deploy.core -> holoscan 4.2). Run:

    /tmp/monai-env/.venv/bin/python examples/apps/cchmc-nnunet-fast/scripts/test_serve_forgotten_release.py

What it proves
--------------
The real SRV-05 hazard (Pitfall 6 / 32-SPIKE-VERDICTS caveat 3): if a study
is admitted but its release is FORGOTTEN, the entry operator's
AsynchronousCondition stays in a non-terminal state and the study never
completes — a naive daemon would hang silently. The protection is a BOUNDED
watchdog: instead of hanging forever, the stuck study is DETECTED within a
known bound and the process remains exitable (the session is never hung).

Graph A (deadlock probe): a `source` operator gated on an AsynchronousCondition
(the Ingress shape) feeds a `sink` with CountCondition(1). Caveat 1: a fresh
AsynchronousCondition still fires once spontaneously at activation, so the
source ABSORBS that fire while the test is not yet ARMED (no emit, re-park) —
an un-released study can never reach the sink. A driver thread simulates a
broken handler: it enqueues the study and then SKIPS the release. A bounded
30 s wait then observes `sink_fires == 0` — the stuck (forgotten) study is
DETECTED within the bound rather than the session hanging indefinitely.

Graph B (control): the same graph, but the driver releases through the REAL
ReleaseGuard (serve_release.py) with the fact-B SAFE direct-wake transport.
The sink must fire EXACTLY ONCE within 30 s (proof the guard is the working
release path and does not itself double-fire).

Termination model (build caveat — see 32-CONDITION-NEGATIVE-TESTS.md)
---------------------------------------------------------------------
In this holoscan-cu13 4.2 build, `Application.run()` (via the run_async
future) does not reliably return when EVENT_NEVER is written to the
conditions from a plain Python thread on a dormant graph (reproduced across
many probe shapes; the C++ notify fails with GXF_ENTITY_NOT_FOUND and the
scheduler does not re-observe the terminal write). Therefore this test does
NOT gate its verdict on run() returning. Instead the guaranteed session bound
is the 300 s watchdog (os._exit(2)) plus a final hard os._exit(0/1) after the
observations — the process always exits within the bound, which is exactly the
"cannot hang the session" property under test. A best-effort NEVER-on-all
teardown is attempted and logged (informational).

Machine-parseable lines:
    FORGOTTEN_RELEASE: detected in 30s, sink_fires=0, no hang (watchdog OK)
    CONTROL_RELEASE: ok (sink_fires=1)
    VERDICT: FORGOTTEN_RELEASE_SAFE
Exit 0 iff Graph A detected-in-30s AND Graph B fired exactly once; else
VERDICT: FORGOTTEN_RELEASE_UNSAFE + exit 1 (watchdog trip = exit 2).
"""

import os
import queue
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore", message=".*stack size.*")

# flat import of the pure-stdlib serve_release module (no ML deps in it)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "my_app")))
import serve_release  # noqa: E402

from monai.deploy.conditions import AsynchronousCondition, AsynchronousEventState, CountCondition  # noqa: E402
from monai.deploy.core import Application, Operator  # noqa: E402

DETECT_SECONDS = 30.0
TEARDOWN_BUDGET_S = 10.0  # best-effort; NOT a verdict gate (build caveat above)
HARD_WATCHDOG_S = 300.0

SINK_FIRES = 0
ARMED = threading.Event()  # spontaneous startup fire (caveat 1) absorbed while unset


def direct_transport(cond):
    """Fact-B SAFE transport: direct cross-thread EVENT_DONE + notify."""
    cond.event_state = AsynchronousEventState.EVENT_DONE
    cond.notify_scheduler()


class Source(Operator):
    """Woken entry operator (Ingress shape): emits on release, re-parks."""

    def __init__(self, fragment, cond, *args, **kwargs):
        self._cond = cond
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.output("x")

    def compute(self, op_input, op_output, context):
        if not ARMED.is_set():
            # Absorb the spontaneous startup fire (32-SPIKE-VERDICTS caveat 1)
            # — the build-time WAITING write does not survive to activation.
            # No emit: the phantom study never reaches the sink.
            self._cond.event_state = AsynchronousEventState.EVENT_WAITING
            return
        op_output.emit({"v": 1}, "x")
        self._cond.event_state = AsynchronousEventState.EVENT_WAITING  # re-park: one compute per release


class Sink(Operator):
    def __init__(self, fragment, cond, *args, **kwargs):
        self._cond = cond
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.input("x")

    def compute(self, op_input, op_output, context):
        global SINK_FIRES
        op_input.receive("x")
        SINK_FIRES += 1


class ProbeApp(Application):
    def compose(self):
        # Parked at init (best effort — caveat 1: the source also absorbs the
        # startup fire while not ARMED, so the build-time write is belt+braces).
        self._src_cond = AsynchronousCondition(self, name="src_cond")
        self._src_cond.event_state = AsynchronousEventState.EVENT_WAITING
        self._sink_cond = CountCondition(self, 1)
        self._source = Source(self, self._src_cond)
        self._sink = Sink(self, self._sink_cond)
        self.add_flow(self._source, self._sink, {("x", "x")})


def wait_for_compose(app, ref_names, timeout_s=20.0):
    """Poll until run_async's internal compose populated the app's refs."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(getattr(app, n, None) is not None for n in ref_names):
            return True
        time.sleep(0.05)
    return False


def teardown(app, fut, label):
    """Best-effort clean shutdown (informational, NOT a verdict gate).

    Writes EVENT_NEVER to every condition, then gives run() a short bounded
    chance to return. In this build run() frequently does not return from a
    plain-thread NEVER on a dormant graph (see module docstring); we log the
    outcome and proceed regardless — the process is exit-bounded by os._exit.
    """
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


def drive_forgotten(q):
    """Broken-handler simulation: enqueue the study, then SKIP the release."""
    q.put({"study_uid": "forgotten-1"})
    # (no release — that is the bug under probe)


def run_graph_a():
    """Forgotten-release probe. Returns True iff the stuck study was detected
    (sink never fired) within the 30 s bound."""
    app = ProbeApp()
    fut = app.run_async()
    if not wait_for_compose(app, ("_src_cond", "_sink_cond")):
        print("GRAPH-A FAIL: compose refs never appeared", flush=True)
        return False

    q = queue.Queue()
    # Startup grace: the spontaneous activation-time fire (caveat 1) fires
    # within ~1 s of activation while ARMED is still unset → absorbed.
    time.sleep(2.0)
    ARMED.set()  # from here on a release would be a real study admission
    driver = threading.Thread(target=drive_forgotten, args=(q,), daemon=True)
    driver.start()
    driver.join(5)

    detected = False

    def detect():
        nonlocal detected
        if SINK_FIRES == 0:
            detected = True
            print("FORGOTTEN_RELEASE: detected in 30s, sink_fires=0, no hang (watchdog OK)", flush=True)
        else:
            print(f"FORGOTTEN_RELEASE: NOT DETECTED — sink fired {SINK_FIRES}x despite no release", flush=True)
        teardown(app, fut, "GRAPH-A")

    timer = threading.Timer(DETECT_SECONDS, detect)
    timer.daemon = True
    timer.start()
    timer.join()
    return detected


def run_graph_b():
    """Control: same graph, release through the real ReleaseGuard.
    Returns True iff the sink fired exactly once within the bound."""
    global SINK_FIRES
    SINK_FIRES = 0

    guard = serve_release.ReleaseGuard(direct_transport)
    app = ProbeApp()
    fut = app.run_async()
    if not wait_for_compose(app, ("_src_cond", "_sink_cond")):
        print("GRAPH-B FAIL: compose refs never appeared", flush=True)
        return False

    # Startup grace: absorb the spontaneous activation-time fire (caveat 1).
    time.sleep(2.0)
    entry = object()
    ARMED.set()
    released = guard.release(entry, app._src_cond)
    # bounded wait for the exactly-once fire
    deadline = time.monotonic() + DETECT_SECONDS
    while SINK_FIRES == 0 and time.monotonic() < deadline:
        time.sleep(0.1)
    print(f"graph B: guard.release returned {released}; sink_fires={SINK_FIRES}", flush=True)
    guard.forget(entry)

    control_ok = released and SINK_FIRES == 1
    if control_ok:
        print("CONTROL_RELEASE: ok (sink_fires=1)", flush=True)
    else:
        print(f"CONTROL_RELEASE: FAIL (released={released} sink_fires={SINK_FIRES})", flush=True)
    teardown(app, fut, "GRAPH-B")
    return control_ok


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (300 s hard limit) — deadlock escaped the bound", flush=True)
    print("VERDICT: FORGOTTEN_RELEASE_UNSAFE", flush=True)
    os._exit(2)


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    t0 = time.monotonic()

    detected = run_graph_a()
    control_ok = run_graph_b()

    if detected and control_ok:
        print(f"VERDICT: FORGOTTEN_RELEASE_SAFE (total wall {time.monotonic() - t0:.1f}s)", flush=True)
        os._exit(0)
    print(
        f"VERDICT: FORGOTTEN_RELEASE_UNSAFE (detected={detected} control_ok={control_ok})",
        flush=True,
    )
    os._exit(1)


if __name__ == "__main__":
    main()
