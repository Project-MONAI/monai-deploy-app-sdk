#!/usr/bin/env python3
"""Spike B — is cross-thread `event_state` mutation + `notify_scheduler()` safe
from a NON-scheduler plain Python thread under sustained load? (holoscan-cu13 4.2, CPU-only)

CPU-only, headless, no GPU, no models, no DICOM. Plain Python operators over
the SDK re-exports (monai.deploy.core -> holoscan). Run:

    /tmp/monai-env/.venv/bin/python spike_async_cross_thread.py [--iterations 10000]

This is the exact pattern the gRPC handler threads will use in the serve
daemon: from a plain Python thread, set the worker operator's
AsynchronousCondition to EVENT_DONE + notify_scheduler(), then wait for the
worker to run its compute once. Under sustained load (default 10,000
iterations) we check for:
  - lost wakes      (driver waited 30 s per wake and compute never ran)
  - double fires    (compute ran more times than successful wakes were sent)
  - deadlocks       (30 s per-wake timeout or 300 s hard watchdog)

Graph (the in-graph Ingress shape — a woken operator WITH an output port,
feeding a long-lived consuming sink; a portless operator is never dispatched
in 4.2, discovered during this spike — see 32-SPIKE-VERDICTS.md):

    worker (AsynchronousCondition, driver-woken)  --"x"-->  sink (own
    AsynchronousCondition held in READY so it consumes every message)
        worker.compute: FIRES.append(t); emit; fired_event.set(); re-park

Driver thread (plain Python, NOT the scheduler thread): for i in 1..N:
    clear fired_event; record notify time; set EVENT_DONE +
    notify_scheduler(); wait on fired_event (30 s timeout); record wake
    latency (notify -> compute entry). Finally: EVENT_NEVER on both
    conditions so the run can return.

Prints:
    iterations=N fires=M lost_wakes=k double_fires=k p50_wake_ms=... p99_wake_ms=...
    VERDICT: SAFE    (all N wakes produced exactly one compute, none lost, no hang)
    VERDICT: UNSAFE  (any mismatch, lost wake, or watchdog trip)

Implementation notes (deviations from the bare plan documented in
32-SPIKE-VERDICTS.md):
  * `run_async()` is used and `compose()` is NEVER called manually — a manual
    `app.compose()` leaves the conditions' C++ entities unbound (gxf_eid: 0);
    notify_scheduler() then fails with GXF_ENTITY_NOT_FOUND and state writes
    only half-apply. run_async's internal compose binds entities correctly;
    condition refs are obtained by polling until the internal compose
    populates them.
  * The worker re-parks itself (EVENT_WAITING) at the END of each compute so
    it runs exactly once per driver wake; without that a DONE-state operator
    would re-fire uncontrollably and "double_fires" would be meaningless.
  * The worker's default initial state is READY, so it fires ONE spontaneous
    message at startup before any driver wake. The main thread waits through
    the startup grace, records the baseline fire count, and the driver
    measures fires RELATIVE TO THAT BASELINE so the spontaneous fire cannot
    pollute the SAFE/UNSAFE accounting. (Daemon implication: a woken entry
    operator must be parked at init or it runs once spuriously.)
  * The sink holds its own AsynchronousCondition in READY for the whole run
    so it consumes every message (a CountCondition(1) sink latches after its
    first message — see spike A — and the resulting backpressure would read
    as lost wakes, measuring the wrong thing).
  * a 300 s hard watchdog thread os._exit(2)s, printing VERDICT: UNSAFE
    first, so a real deadlock can never hang a session; a per-wake 30 s
    timeout records a lost wake and breaks the loop, after which the process
    shuts down cleanly and prints its verdict (exit 0).
"""

import argparse
import os
import statistics
import threading
import time

import warnings
warnings.filterwarnings("ignore", message=".*stack size.*")

from monai.deploy.conditions import AsynchronousCondition, AsynchronousEventState
from monai.deploy.core import Application, Operator

FIRES = []          # one entry per worker compute
SINK_GOT = 0        # sink computes (message-consumption counter)
fired_event = threading.Event()


class Worker(Operator):
    def __init__(self, fragment, cond, *args, **kwargs):
        self._cond = cond
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.output("x")  # the Ingress shape: woken operator with an output port

    def compute(self, op_input, op_output, context):
        FIRES.append(time.monotonic())
        op_output.emit({"v": 1}, "x")
        fired_event.set()
        # re-park: exactly one compute per driver wake
        self._cond.event_state = AsynchronousEventState.EVENT_WAITING


class Sink(Operator):
    def __init__(self, fragment, cond, *args, **kwargs):
        self._cond = cond
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.input("x")

    def compute(self, op_input, op_output, context):
        global SINK_GOT
        op_input.receive("x")
        SINK_GOT += 1


class SpikeApp(Application):
    def compose(self):
        self._worker_cond = AsynchronousCondition(self, name="worker_cond")
        self._sink_cond = AsynchronousCondition(self, name="sink_cond")
        self._worker = Worker(self, self._worker_cond)
        self._sink = Sink(self, self._sink_cond)
        self.add_flow(self._worker, self._sink, {("x", "x")})


def drive(n, worker_cond, result):
    """Drive `n` cross-thread wakes. `result` collects lost-wake info."""
    for i in range(n):
        fired_event.clear()
        notify_time = time.monotonic()
        worker_cond.event_state = AsynchronousEventState.EVENT_DONE
        worker_cond.notify_scheduler()
        if not fired_event.wait(30.0):
            print(f"LOST WAKE at iteration {i + 1}/{n} (30 s timeout)", flush=True)
            result["lost_at"] = i + 1
            break
        result["latencies"].append(time.monotonic() - notify_time)
        fired_event.clear()
    else:
        result["lost_at"] = None
    # terminal state so the run can return (sink's NEVER is sent by main)
    worker_cond.event_state = AsynchronousEventState.EVENT_NEVER
    worker_cond.notify_scheduler()
    print(f"driver finished ({len(FIRES)} fires total so far)", flush=True)


def watchdog():
    time.sleep(300)
    print("WATCHDOG-TRIPPED (300 s hard limit)", flush=True)
    print("VERDICT: UNSAFE", flush=True)
    os._exit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10000)
    args = parser.parse_args()
    n = args.iterations

    threading.Thread(target=watchdog, daemon=True).start()

    app = SpikeApp()
    t0 = time.monotonic()
    fut = app.run_async()  # composes + binds entities internally
    for _ in range(400):  # wait until the internal compose populated our refs
        if getattr(app, "_worker_cond", None) is not None:
            break
        time.sleep(0.05)

    # Startup grace: let the graph come up and the spontaneous startup fire
    # (worker's default READY state) drain, then make the sink consume for
    # the whole run and record the baseline.
    time.sleep(2.0)
    app._sink_cond.event_state = AsynchronousEventState.READY
    time.sleep(1.0)
    baseline = len(FIRES)
    print(f"baseline spontaneous startup fires: {baseline} (sink_got={SINK_GOT})", flush=True)

    driver_result = {"lost_at": None, "latencies": []}
    driver = threading.Thread(
        target=drive, args=(n, app._worker_cond, driver_result), daemon=True
    )
    driver.start()
    driver.join(300)
    # after the driver's worker-NEVER, send the sink its NEVER too
    app._sink_cond.event_state = AsynchronousEventState.EVENT_NEVER
    app._sink_cond.notify_scheduler()

    try:
        fut.result(timeout=120)
        hang = False
    except Exception:
        hang = True
        print("run did not return after driver finished", flush=True)
    print(f"run returned in {time.monotonic() - t0:.1f}s", flush=True)

    # --- metrics -----------------------------------------------------------
    m = len(FIRES)
    lost_wakes = 1 if driver_result["lost_at"] else 0
    latencies = [x for x in driver_result["latencies"] if x is not None]
    wakes_ok = len(latencies)
    fires_from_wakes = m - baseline
    double_fires = max(0, fires_from_wakes - wakes_ok)
    if latencies:
        p50 = statistics.median(latencies) * 1000
        p99 = sorted(latencies)[min(len(latencies) - 1, int(0.99 * len(latencies)))] * 1000
    else:
        p50 = p99 = -1.0

    print(
        f"iterations={n} fires={m} lost_wakes={lost_wakes} double_fires={double_fires} "
        f"p50_wake_ms={p50:.3f} p99_wake_ms={p99:.3f}",
        flush=True,
    )
    safe = (fires_from_wakes == wakes_ok) and (double_fires == 0) and (lost_wakes == 0) \
        and (wakes_ok == n - lost_wakes) and (not hang)
    print(f"VERDICT: {'SAFE' if safe else 'UNSAFE'}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
