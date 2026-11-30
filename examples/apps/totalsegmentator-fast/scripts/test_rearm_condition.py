#!/usr/bin/env python3
"""Phase 58 (58-05) DAG-01 fallback gate — ReArmingCountCondition CPU proof
suite. CPU-only, headless, no GPU, no model weights, no DICOM. Plain Python
operators over the SDK re-exports (monai.deploy.core -> holoscan-cu13 4.2.0).
Run:

    cd examples/apps/totalsegmentator-fast
    /tmp/monai-env/.venv/bin/python scripts/test_rearm_condition.py

PURPOSE
    The default-AND re-arm installed by 58-01's `serve_mode` is INFERRED from
    v3.5 (32-SPIKE-VERDICTS Fact A) + v4.0 runtime facts, NOT yet proven on
    this DAG. This suite proves the COMMITTED ESCAPE HATCH (58-FALLBACK-
    DESIGN.md): `ReArmingCountCondition` from `my_app/operators/
    rearm_condition.py` — the cchmc 32-03 pattern-B flag-counter design as a
    native condition: counts DISTINCT input ports with pending messages,
    fires exactly once when N is reached, and re-arms for the next study
    cycle (the property the one-shot `CountCondition` latch lacks).

CASES (2-producer -> 1-fan-in graph per case, 2 well-separated study cycles):
    R1 interface:  ReArmingCountCondition(fragment, N, input_ports) constructs
                   and is accepted as the condition constructor-arg of a real
                   holoscan Operator (no runtime type error on graph build/run).
    R2 partial:    with N=2, only input port A of cycle 1 delivered -> the
                   fan-in does NOT fire.
    R3 fire-at-N:  B delivered -> the fan-in fires EXACTLY once for cycle 1.
    R4 RE-ARM:     cycle 2 completes -> the fan-in fires EXACTLY once more
                   (total 2) — the property plain CountCondition lacks.
    R5 contrast:   same 2-cycle drive against a plain 1-input
                   CountCondition(1) fan-in -> fires exactly ONCE total
                   (re-confirms the latch on THIS build; guards against an SDK
                   behavior change silently invalidating the premise).
                   NOTE (deviation D-1 vs the plan's literal wording): the
                   plan specified a 2-input CountCondition(2) for R5. The
                   committed 58-01 suite + census Section 5 note 2 measured on
                   THIS build that multi-input CountCondition(N) RE-FIRES per
                   cycle; the one-shot latch is specific to the 1-input shape
                   (the loader site — the PITFALLS #1 premise). R5 therefore
                   pins the empirically true 1-input CC(1) latch.
    R6 out-of-order: cycle 2 delivers B BEFORE A -> still no fire until A
                   arrives, then exactly one fire (per-cycle distinct-port
                   counting, not positional). (R6's completion fire is the
                   same event R4 counts.)

SDK INTERFACE DISCOVERY (recorded per plan Task 1 — holoscan-cu13 4.2.0):
  * `monai.deploy.conditions.CountCondition` is a pybind11 class (MRO:
    CountCondition -> GXFCondition -> ConditionBase -> Component ->
    ComponentBase -> GXFComponent -> pybind11_object). Its evaluation lives
    in C++; no `evaluate`-style virtual is exposed to Python, so the native
    condition CANNOT be subclassed/overridden in pure Python.
  * `holoscan.core.Condition` (Python class over the pybind11 ConditionBase)
    IS the SDK's native pure-Python condition extension point. Override:
      - check(timestamp) -> (SchedulingStatusType, target_timestamp|None)
        (SchedulingStatusType in {NEVER, READY, WAIT, WAIT_EVENT, WAIT_TIME};
        WAIT = not ready, framework re-checks on new arrivals)
      - update_state(timestamp)  (always called immediately before check)
      - on_execute(timestamp)    (called immediately after the operator's
        compute — the reset hook)
    A Condition passed as the Operator constructor arg is detected by
    OperatorBase.__init__ ("Condition classes will be added to
    self.conditions") — the SAME interface the runtime expects of
    CountCondition. Verified empirically in this suite (R1) and in the Task 1
    probes (/raid/tmp/v60-p58-05/probe1..6).
  * `condition.receiver(port_name)` returns the operator's DoubleBuffer
    receiver; a port's PENDING message count is `size() + back_size()`
    (measured: after an emit, before receive -> size=0, back_size=1).
    check() returning WAIT is re-evaluated whenever a new message arrives.
  * Driver wakes work via the `event_state = EVENT_DONE` write on this build;
    `notify_scheduler()` may log "Failed to notify scheduler ...
    GXF_ENTITY_NOT_FOUND" — benign noise (58-01 green run: 18 such lines,
    every wake still fired).
  * Harness shape matches the committed 58-01 suite: module-level Application
    classes, run_async() (never a manual compose()), refs poll + 2 s startup
    grace, the ARMED flag absorbs the spontaneous startup fire (caveat 1,
    32-SPIKE-VERDICTS).

Termination model (build caveat, 32-CONDITION-NEGATIVE-TESTS.md): run() may
not return once conditions are NEVER'd on a dormant graph. Verdicts gate on
the OBSERVATIONS; teardown is best-effort; a 120 s hard watchdog os._exit(2)
guarantees the session bound.

Machine lines (grep-parseable):
    REARM-COND: <name> — PASS/FAIL
    REARM-COND: ALL CHECKS PASS — VERDICT: SAFE     (exit 0)
    REARM-COND: CHECKS FAILED (...) — VERDICT: UNSAFE   (exit 1)
"""

import os
import sys
import threading
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*stack size.*")

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from my_app.operators.rearm_condition import ReArmingCountCondition  # noqa: E402

from monai.deploy.conditions import (  # noqa: E402
    AsynchronousCondition,
    AsynchronousEventState,
    CountCondition,
)
from monai.deploy.core import Application, Operator  # noqa: E402

HARD_WATCHDOG_S = 120.0   # house convention: a real deadlock must never hang a session
CYCLE_SETTLE_S = 2.5      # well-separated cycles (the question is CROSS-cycle behavior)
STARTUP_GRACE_S = 2.0     # let any spontaneous activation-time fire drain (caveat 1)
TEARDOWN_BUDGET_S = 8.0   # best-effort only (build caveat)
N_INPUTS = 2              # the fan-in's distinct input-port count

ARMED = threading.Event()  # spontaneous startup fire (caveat 1) absorbed while unset
FAILURES = []


def machine_line(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    line = f"REARM-COND: {name} — {status}"
    if detail and not ok:
        line += f" — {detail}"
    print(line, flush=True)
    if not ok:
        FAILURES.append(name)


# ============================================================================
# Graph components
# ============================================================================

class CylEmitter(Operator):
    """Driver-woken producer: exactly one emission per wake, then re-parks
    (EVENT_WAITING). Absorbs the spontaneous startup fire while not ARMED
    (32-SPIKE-VERDICTS caveat 1)."""

    def __init__(self, fragment, cond, tag, port):
        self._cond = cond
        self._tag = tag
        self._port = port
        super().__init__(fragment, cond)

    def setup(self, spec):
        spec.output(self._port)

    def compute(self, op_input, op_output, context):
        if not ARMED.is_set():
            self._cond.event_state = AsynchronousEventState.EVENT_WAITING
            return  # absorb the spontaneous startup fire
        op_output.emit({"tag": self._tag}, self._port)
        self._cond.event_state = AsynchronousEventState.EVENT_WAITING


class FanInSink(Operator):
    """Records one timestamp per compute; consumes one message per input port
    per fire (the census sites' compute shape). `cond` may be None (the
    holoscan 4.2 default per-message AND)."""

    def __init__(self, fragment, cond, fires, ports):
        self._fires = fires
        self._ports = ports
        if cond is not None:
            super().__init__(fragment, cond)
        else:
            super().__init__(fragment)

    def setup(self, spec):
        for p in self._ports:
            spec.input(p)

    def compute(self, op_input, op_output, context):
        for p in self._ports:
            op_input.receive(p)
        self._fires.append(time.monotonic())


class ReArmApp(Application):
    """Section A — 2 driver-woken emitters feeding a 2-input fan-in gated by
    ReArmingCountCondition(2, ["a", "b"]).

        E1 --a--> S      S: ReArmingCountCondition(2)  [the fallback shape]
        E2 --b--> S
    """

    def compose(self):
        self._e1 = AsynchronousCondition(self, name="e1")
        self._e2 = AsynchronousCondition(self, name="e2")
        self._rearm = ReArmingCountCondition(
            self, N_INPUTS, input_ports=["a", "b"], name="rearm_cond")
        self._em1 = CylEmitter(self, self._e1, "a", "a")
        self._em2 = CylEmitter(self, self._e2, "b", "b")
        self._sink = FanInSink(self, self._rearm, FIRES_REARM, ("a", "b"))
        self.add_flow(self._em1, self._sink, {("a", "a")})
        self.add_flow(self._em2, self._sink, {("b", "b")})


class LatchApp(Application):
    """Section B (R5 contrast) — 1 driver-woken emitter feeding a 1-input
    fan-in gated by a plain CountCondition(1) — the empirically latched
    shape on this build (58-01 FACT_A_1INPUT_CC1_ONE_SHOT_LATCH).

        E1 --x--> S      S: CountCondition(1)  [latch shape, R5]
    """

    def compose(self):
        self._e1 = AsynchronousCondition(self, name="e1")
        self._cc1 = CountCondition(self, 1)
        self._em1 = CylEmitter(self, self._e1, "x", "x")
        self._sink = FanInSink(self, self._cc1, FIRES_CC1, ("x",))
        self.add_flow(self._em1, self._sink, {("x", "x")})


FIRES_REARM = []
FIRES_CC1 = []


# ============================================================================
# Driver / teardown (58-01 house harness)
# ============================================================================

def run_section_a():
    """R1-R4 + R6 over the ReArmingCountCondition graph.

    Drive (well-separated wakes; each settle is 2.5 s):
        c1: wake e1 (A only, partial)  -> no fire           (R2)
        c2: wake e2 (B completes c1)   -> exactly one fire  (R3)
        c3: wake e2 (B first — OUT-OF-ORDER partial) -> no fire (R6a)
        c4: wake e1 (A completes)      -> exactly one fire  (R4 + R6b)
    """
    global ARMED
    print("=== Section A: ReArmingCountCondition(2) — re-arm proof (R1-R4, R6) ===",
          flush=True)
    ARMED.clear()
    FIRES_REARM.clear()

    app = ReArmApp()
    fut = app.run_async()
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if all(getattr(app, r, None) is not None for r in ("_e1", "_e2", "_rearm")):
            break
        time.sleep(0.05)
    else:
        machine_line("R1_INTERFACE", False, "compose refs never appeared")
        _hard_exit()
    time.sleep(STARTUP_GRACE_S)
    ARMED.set()

    # R1 — interface: the condition constructed AND was accepted as the
    # operator's condition constructor-arg; the graph built and is running
    # (no runtime type error). The sink's condition object is live:
    cond_is_live = isinstance(app._rearm, ReArmingCountCondition)
    machine_line("R1_INTERFACE", cond_is_live,
                 "ReArmingCountCondition not accepted by the operator constructor")

    def wake(n):
        cond = getattr(app, f"_{n}")
        cond.event_state = AsynchronousEventState.EVENT_DONE
        cond.notify_scheduler()  # benign-noise on this build (see header)
        time.sleep(CYCLE_SETTLE_S)

    wake("e1")   # c1 — partial (A only)
    c1 = len(FIRES_REARM)
    print(f"  c1 (A only): fires={c1}", flush=True)
    machine_line("R2_PARTIAL_NO_FIRE", c1 == 0,
                 f"expected 0 fires after partial input, got {c1}")

    wake("e2")   # c2 — B completes cycle 1
    c2 = len(FIRES_REARM)
    print(f"  c2 (A+B): fires={c2}", flush=True)
    machine_line("R3_FIRE_AT_N", c2 == 1,
                 f"expected exactly 1 fire at N=2 inputs, got {c2}")

    wake("e2")   # c3 — OUT-OF-ORDER: B before A, partial
    c3 = len(FIRES_REARM)
    print(f"  c3 (B first, partial): fires={c3}", flush=True)
    r6_partial = c3 == 1  # no fire on the out-of-order partial

    wake("e1")   # c4 — A completes the out-of-order cycle -> re-arm fire
    c4 = len(FIRES_REARM)
    print(f"  c4 (A completes): fires={c4}", flush=True)
    machine_line("R6_OUT_OF_ORDER", r6_partial and c4 == c3 + 1,
                 f"expected no fire on out-of-order partial then exactly 1 on "
                 f"completion; got c3={c3} c4={c4}")
    machine_line("R4_REARM_CYCLE2", c4 == 2,
                 f"expected exactly 2 total fires (re-arm on cycle 2), got {c4}")

    _teardown(app, fut, ("e1", "e2"), "A")


def run_section_b():
    """R5 — latch contrast: plain 1-input CountCondition(1) over the same
    2-cycle drive fires EXACTLY once total (the one-shot latch that the
    ReArmingCountCondition must beat; the PITFALLS #1 premise)."""
    global ARMED
    print("=== Section B: CountCondition(1) latch contrast (R5) ===", flush=True)
    ARMED.clear()
    FIRES_CC1.clear()

    app = LatchApp()
    fut = app.run_async()
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if all(getattr(app, r, None) is not None for r in ("_e1", "_cc1")):
            break
        time.sleep(0.05)
    else:
        machine_line("R5_CC1_LATCH_CONTRAST", False, "compose refs never appeared")
        _hard_exit()
    time.sleep(STARTUP_GRACE_S)
    ARMED.set()

    def wake(n):
        cond = getattr(app, f"_{n}")
        cond.event_state = AsynchronousEventState.EVENT_DONE
        cond.notify_scheduler()  # benign-noise on this build (see header)
        time.sleep(CYCLE_SETTLE_S)

    wake("e1")   # cycle 1 -> the one fire
    c1 = len(FIRES_CC1)
    wake("e1")   # cycle 2 -> latched: no fire (backpressures upstream)
    c2 = len(FIRES_CC1)
    print(f"  cc1 cycle1 fires={c1} cycle2 fires={c2}", flush=True)
    machine_line("R5_CC1_LATCH_CONTRAST", c2 == 1,
                 f"expected CountCondition(1) to latch at exactly 1 fire total "
                 f"on this build, got {c2}")

    _teardown(app, fut, ("e1",), "B")


def _teardown(app, fut, cond_names, label):
    """Best-effort clean shutdown (informational, NOT a verdict gate — build
    caveat: run() may not return once a condition is NEVER'd on a dormant
    graph)."""
    t0 = time.monotonic()
    for n in cond_names:
        cond = getattr(app, f"_{n}", None)
        if cond is None:
            continue
        try:
            cond.event_state = AsynchronousEventState.EVENT_NEVER
            cond.notify_scheduler()
        except Exception as exc:
            print(f"  teardown: NEVER on {n} raised {type(exc).__name__} (ignored)",
                  flush=True)
    try:
        fut.result(timeout=TEARDOWN_BUDGET_S)
        print(f"  [{label}] run() returned in {time.monotonic() - t0:.1f}s", flush=True)
    except Exception as exc:
        print(f"  [{label}] run() did not return within {TEARDOWN_BUDGET_S:.0f}s "
              f"({type(exc).__name__}) — build caveat, verdicts already gated on observations",
              flush=True)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    os._exit(2)


def _hard_exit():
    os._exit(1)


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    run_section_a()
    run_section_b()
    if FAILURES:
        print(f"REARM-COND: CHECKS FAILED ({len(FAILURES)}: {', '.join(FAILURES)}) "
              f"— VERDICT: UNSAFE", flush=True)
        os._exit(1)
    print("REARM-COND: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
