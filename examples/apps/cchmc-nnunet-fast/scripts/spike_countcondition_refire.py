#!/usr/bin/env python3
"""Spike A — does a CountCondition(1)-gated operator RE-FIRE per message cycle,
or fire only once over the graph's lifetime? (holoscan-cu13 4.2, CPU-only)

CPU-only, headless, no GPU, no models, no DICOM. Plain Python operators over
the SDK re-exports (monai.deploy.core -> holoscan). Run:

    /tmp/monai-env/.venv/bin/python spike_countcondition_refire.py [--emits 2]

Graph (mirrors the SDK loader's `CountCondition(self, 1)` entry pattern):

    emitter (AsynchronousCondition, driver-woken)  --"x"-->  sink (CountCondition(fragment, 1))

Driver (main thread, AFTER the run has started — the graph only accepts
condition writes once running): sleep through the spontaneous startup fire
(see below), then for each cycle 1..EMITS: set the emitter condition to
EVENT_DONE + notify_scheduler(), sleeping 2 s between cycles (well-separated
cycles — the question is CROSS-cycle re-fire, not back-to-back handling).
Finally: EVENT_NEVER on both conditions (CountCondition accepts event_state
writes, verified) so the run can return.

Why these exact structures (implementation notes, deviations from the bare
plan are documented in 32-SPIKE-VERDICTS.md):
  * `run_async()` is used and `compose()` is NEVER called manually: a manual
    `app.compose()` leaves the conditions' C++ entities unbound
    (gxf_eid: 0), after which notify_scheduler() fails with
    GXF_ENTITY_NOT_FOUND and state writes only half-apply. run_async's
    internal compose binds entities correctly. Condition refs are obtained by
    polling `app._emitter_cond` until the internal compose populates it.
  * The emitter's default initial condition state is READY, so it fires ONE
    spontaneous message at startup before any driver wake. The driver first
    sleeps 3 s to let this spontaneous fire drain, records the baseline
    (EMITTED / sink fires), and measures driver-wake behavior RELATIVE to the
    baseline. This is also a real daemon concern: a woken entry operator must
    be explicitly parked (EVENT_WAITING) at init or it runs once spuriously.
  * The emitter records every emission (EMITTED) BEFORE emitting, and the
    sink records every compute (SINK_FIRES), so "emitter did not emit"
    (upstream) and "sink did not re-fire" (CountCondition latch) are
    distinguishable. The emitter re-parks (EVENT_WAITING) at the end of each
    compute so exactly one emission happens per driver wake.

Prints:
    cycles=<EMITS> sink_fires=<N> APP_RUN_HANG=<bool>
    VERDICT: REFIRES     (the CountCondition-gated sink re-fired for every
                          new message in every driver cycle)
    VERDICT: ONE_SHOT    (the sink fired once over the graph's lifetime;
                          N recorded verbatim — N==1 means one-shot latch)

A detected hang is still exit 0 — the verdict line records the behavior.
A 300 s hard watchdog thread os._exit(2)s so a real deadlock can never hang
a session.
"""

import argparse
import os
import threading
import time

import warnings
warnings.filterwarnings("ignore", message=".*stack size.*")

from monai.deploy.conditions import AsynchronousCondition, AsynchronousEventState, CountCondition
from monai.deploy.core import Application, Operator

EMITS = 2
EMITTED = []   # one entry per emitter compute (message emitted)
SINK_FIRES = []  # one entry per sink compute (message consumed)


class Emitter(Operator):
    def __init__(self, fragment, cond, *args, **kwargs):
        self._cond = cond
        self._n = 0
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.output("x")

    def compute(self, op_input, op_output, context):
        n = self._n
        self._n = n + 1
        EMITTED.append(n)
        op_output.emit({"i": n}, "x")
        # re-park: exactly one emission per driver wake, never spin
        self._cond.event_state = AsynchronousEventState.EVENT_WAITING


class Sink(Operator):
    def __init__(self, fragment, cond, *args, **kwargs):
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.input("x")

    def compute(self, op_input, op_output, context):
        msg = op_input.receive("x")
        SINK_FIRES.append(msg.get("i") if hasattr(msg, "get") else msg)


class SpikeApp(Application):
    def compose(self):
        self._emitter_cond = AsynchronousCondition(self, name="emitter_cond")
        self._count_cond = CountCondition(self, 1)
        self._emitter = Emitter(self, self._emitter_cond)
        self._sink = Sink(self, self._count_cond)
        self.add_flow(self._emitter, self._sink, {("x", "x")})


def watchdog():
    time.sleep(300)
    print("WATCHDOG-TRIPPED (300 s hard limit)", flush=True)
    os._exit(2)


def main():
    global EMITS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emits", type=int, default=2, help="number of driver wake cycles")
    args = parser.parse_args()
    EMITS = args.emits

    threading.Thread(target=watchdog, daemon=True).start()

    app = SpikeApp()
    t0 = time.monotonic()

    def ts():
        return time.monotonic() - t0

    fut = app.run_async()  # composes + binds entities internally
    for _ in range(400):  # wait until the internal compose populated our refs
        if getattr(app, "_emitter_cond", None) is not None:
            break
        time.sleep(0.05)

    print(f"t={ts():.2f} refs up; initial state={app._emitter_cond.event_state}", flush=True)

    # Let the spontaneous startup fire (initial READY state) drain, then
    # record the baseline so driver-wake behavior is measured relative to it.
    time.sleep(3.0)
    base_emitted = len(EMITTED)
    base_fires = len(SINK_FIRES)
    print(
        f"t={ts():.2f} baseline after startup settle: "
        f"spontaneous_emitted={base_emitted} spontaneous_sink_fires={base_fires}",
        flush=True,
    )

    # --- driver: EMITS well-separated cross-thread wakes -------------------
    for cycle in range(1, EMITS + 1):
        app._emitter_cond.event_state = AsynchronousEventState.EVENT_DONE
        app._emitter_cond.notify_scheduler()
        print(f"t={ts():.2f} driver wake {cycle}/{EMITS} sent", flush=True)
        time.sleep(2.0)

    print(
        f"t={ts():.2f} after all wakes: EMITTED={EMITTED} SINK_FIRES={SINK_FIRES}",
        flush=True,
    )

    # --- shutdown: terminal state on BOTH operators ------------------------
    app._emitter_cond.event_state = AsynchronousEventState.EVENT_NEVER
    app._emitter_cond.notify_scheduler()
    app._count_cond.event_state = AsynchronousEventState.EVENT_NEVER
    app._count_cond.notify_scheduler()
    print(f"t={ts():.2f} NEVERs sent to emitter + CountCondition sink", flush=True)

    try:
        fut.result(timeout=30)
        hang = False
    except Exception as e:
        hang = True
        print(f"t={ts():.2f} run did not complete in time ({type(e).__name__})", flush=True)
    print(f"t={ts():.2f} run returned", flush=True)

    # --- verdict ------------------------------------------------------------
    driver_wakes = EMITS
    sink_total = len(SINK_FIRES)
    sink_refires = sink_total - base_fires
    emitted_from_wakes = len(EMITTED) - base_emitted

    print(f"emitted_from_driver_wakes={emitted_from_wakes} sink_refires={sink_refires}", flush=True)
    print(f"cycles={EMITS} sink_fires={sink_total} APP_RUN_HANG={hang}", flush=True)

    # REFIRES: the CountCondition-gated sink fired once per driver-wake
    # message (i.e. it re-arms across cycles).
    # ONE_SHOT: it fired a total of one (or fewer) time over the run.
    if (not hang) and sink_refires == driver_wakes and emitted_from_wakes == driver_wakes:
        print("VERDICT: REFIRES", flush=True)
    else:
        print(
            f"VERDICT: ONE_SHOT (sink fired {sink_total}x total "
            f"[{base_fires} spontaneous + {sink_refires} from driver cycles], "
            f"emitted_from_wakes={emitted_from_wakes}/{driver_wakes}, APP_RUN_HANG={hang})",
            flush=True,
        )
    os._exit(0)


if __name__ == "__main__":
    main()
