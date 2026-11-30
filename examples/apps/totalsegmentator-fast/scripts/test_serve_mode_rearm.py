#!/usr/bin/env python3
"""Phase 58 (58-01) DAG-01 gate — CPU condition semantics proof + serve_mode
signature suite. CPU-only, headless, no GPU, no model weights, no DICOM.
Plain Python operators over the SDK re-exports (monai.deploy.core ->
holoscan-cu13 4.2.0). Run:

    cd examples/apps/totalsegmentator-fast
    /tmp/monai-env/.venv/bin/python scripts/test_serve_mode_rearm.py

WHAT IT PROVES (measured on THIS SDK build — the v3.5 Fact A reproduction for
the totalsegmentator-fast tree, extended to multi-input shapes)

Section A.1 — the LATCH graph. Two driver-woken emitters (E1, E2), each
re-parking (EVENT_WAITING) after one emission, feeding three 2-or-1-input
fan-in sinks:

    E1 --out--> cc1.x        cc1: 1-input CountCondition(1)   [latch shape]
    E1 --out--> cc2.a        cc2: 2-input CountCondition(2)
    E2 --out--> cc2.b
    E1 --out--> da.a         da:  2-input DEFAULT condition (holoscan 4.2
    E2 --out--> da.b                       per-message AND — the serve-mode
                                           replacement installed by serve_mode)

The driver delivers two well-separated message cycles (2.5 s apart). Facts
asserted (each measured, not assumed):
  * cc1 fires EXACTLY ONCE total — on cycle 1; cycle 2 never fires it.
    This is the committed cchmc Fact A (32-SPIKE-VERDICTS) ONE_SHOT latch,
    re-proven on this build: a latched CountCondition(1) stops draining its
    channel and backpressures its upstream emitter, which stalls every
    sibling branch on a shared fan-out (PITFALLS #1 — silent study 2+
    stall in serve mode).
  * cc2 (2-input CountCondition(2)) re-fires once per cycle on this build —
    a NEW finding that refines Fact A: the one-shot latch is specific to
    CountCondition(1); multi-input CountCondition(N) behaves per-cycle.
  * da (2-input default AND) fired exactly once in cycle 1 in the latch
    graph — it is healthy; its cycle-2 fate in the presence of the latched
    cc1 is timing-dependent (channel buffer occupancy) and is NOT asserted.

Section A.2 — the RE-ARM graph (same emitters, only the default-AND fan-in,
no latched sibling). Asserts: exactly ONE fire in cycle 1 AND exactly ONE in
cycle 2 — the default per-message AND re-arms per cycle, which is the
serve-mode contract that serve_mode=True installs in place of CountCondition.

Termination model (build caveat, 32-CONDITION-NEGATIVE-TESTS.md): run() may
not return once conditions are NEVER'd on a dormant graph. Verdicts gate on
the OBSERVATIONS; teardown is best-effort; a 120 s hard watchdog os._exit(2)
guarantees the session bound.

Section B — serve_mode signature acceptance (RED before 58-01 Task 2): for
each of the 8 shared mid-DAG fan-in operator classes, assert __init__
declares a `serve_mode` parameter defaulting to False (default = today's
CountCondition batch behavior verbatim):

  SlideWindowOperator (gated site)  operators/slidewindow_operator.py
  MergeRemapOperator                operators/merge_5part_operator.py
  MergeOperator                     operators/merge_operator.py
  MultiMainMergeOperator            app.py
  CascadePrepOp / CropMaskOp / CropOp / PasteOp   operators/cascade_ops.py

Import + inspect.signature is primary; if a module's import has side effects
on this host, fall back to ast.parse of the file and the class's __init__
argument list (plan-sanctioned fallback).

Machine lines (grep-parseable):
    REARM: <name> — PASS/FAIL
    REARM: ALL CHECKS PASS — VERDICT: SAFE     (exit 0)
    REARM: CHECKS FAILED (...) — VERDICT: UNSAFE   (exit 1)
"""

import ast
import importlib
import inspect
import os
import sys
import threading
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*stack size.*")

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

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

ARMED = threading.Event()  # spontaneous startup fire (caveat 1) absorbed while unset
FAILURES = []

# (class name, module, repo-relative file for the ast fallback)
TARGETS = [
    ("SlideWindowOperator", "my_app.operators.slidewindow_operator",
     "my_app/operators/slidewindow_operator.py"),
    ("MergeRemapOperator", "my_app.operators.merge_5part_operator",
     "my_app/operators/merge_5part_operator.py"),
    ("MergeOperator", "my_app.operators.merge_operator",
     "my_app/operators/merge_operator.py"),
    ("MultiMainMergeOperator", "my_app.app", "my_app/app.py"),
    ("CascadePrepOp", "my_app.operators.cascade_ops",
     "my_app/operators/cascade_ops.py"),
    ("CropMaskOp", "my_app.operators.cascade_ops",
     "my_app/operators/cascade_ops.py"),
    ("CropOp", "my_app.operators.cascade_ops",
     "my_app/operators/cascade_ops.py"),
    ("PasteOp", "my_app.operators.cascade_ops",
     "my_app/operators/cascade_ops.py"),
]


def machine_line(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    line = f"REARM: {name} — {status}"
    if detail and not ok:
        line += f" — {detail}"
    print(line, flush=True)
    if not ok:
        FAILURES.append(name)


# ============================================================================
# Section A — graph components (shared by A.1 latch graph and A.2 re-arm graph)
# ============================================================================

class CylEmitter(Operator):
    """Driver-woken producer: exactly one emission per wake, then re-parks
    (EVENT_WAITING) — the Ingress shape. Absorbs the spontaneous startup fire
    while not ARMED (32-SPIKE-VERDICTS caveat 1)."""

    def __init__(self, fragment, cond, tag, *args, **kwargs):
        self._cond = cond
        self._tag = tag
        super().__init__(fragment, cond, *args, **kwargs)

    def setup(self, spec):
        spec.output("out")

    def compute(self, op_input, op_output, context):
        if not ARMED.is_set():
            self._cond.event_state = AsynchronousEventState.EVENT_WAITING
            return
        op_output.emit({"tag": self._tag}, "out")
        self._cond.event_state = AsynchronousEventState.EVENT_WAITING


class FanIn(Operator):
    """Fan-in sink recording one timestamp per compute. `cond=None` selects
    the holoscan 4.2 DEFAULT condition (per-message AND across input ports)."""

    def __init__(self, fragment, cond, fires, ports, *args, **kwargs):
        self._fires = fires
        self._ports = ports
        if cond is not None:
            super().__init__(fragment, cond, *args, **kwargs)
        else:
            super().__init__(fragment, *args, **kwargs)

    def setup(self, spec):
        for p in self._ports:
            spec.input(p)

    def compute(self, op_input, op_output, context):
        for p in self._ports:
            op_input.receive(p)
        self._fires.append(time.monotonic())


def _drive_cycles(app, cond_names, cycles=2):
    """Wait for activation, absorb the startup fire, then deliver `cycles`
    well-separated driver wakes. Returns per-cycle (start, end) windows."""
    refs = tuple(f"_{n}" for n in cond_names)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if all(getattr(app, r, None) is not None for r in refs):
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("compose refs never appeared — cannot drive cycles")

    time.sleep(STARTUP_GRACE_S)
    ARMED.set()
    windows = {}
    for cyc in range(1, cycles + 1):
        start = time.monotonic()
        for n in cond_names:
            cond = getattr(app, f"_{n}")
            cond.event_state = AsynchronousEventState.EVENT_DONE
            cond.notify_scheduler()
        time.sleep(CYCLE_SETTLE_S)
        windows[cyc] = (start, time.monotonic())
        print(f"  cycle {cyc} delivered", flush=True)
    return windows


def _teardown(app, fut, cond_names, label):
    """Best-effort clean shutdown (informational, NOT a verdict gate — build
    caveat: run() may not return once a latched sink's condition is NEVER'd)."""
    t0 = time.monotonic()
    for n in cond_names:
        cond = getattr(app, f"_{n}", None)
        if cond is None:
            continue
        try:
            cond.event_state = AsynchronousEventState.EVENT_NEVER
            cond.notify_scheduler()
        except Exception as exc:
            print(f"  teardown: NEVER on {n} raised {type(exc).__name__} (ignored)", flush=True)
    try:
        fut.result(timeout=TEARDOWN_BUDGET_S)
        print(f"  [{label}] run() returned in {time.monotonic() - t0:.1f}s", flush=True)
    except Exception as exc:
        print(f"  [{label}] run() did not return within {TEARDOWN_BUDGET_S:.0f}s "
              f"({type(exc).__name__}) — build caveat, verdicts already gated on observations",
              flush=True)


def _in_window(fires, windows, cyc):
    start, end = windows[cyc]
    cap = windows[2][0] if cyc == 1 else end + 0.5
    return sum(1 for t in fires if start <= t < cap)


class LatchApp(Application):
    """A.1 — cc1 (1-input CC(1), latch shape) + cc2 (2-input CC(2)) +
    da (2-input default AND), all fed by the same two emitters."""

    def compose(self):
        self._e1 = AsynchronousCondition(self, name="e1")
        self._e2 = AsynchronousCondition(self, name="e2")
        self._cc1 = CountCondition(self, 1)
        self._cc2 = CountCondition(self, 2)
        self._em1 = CylEmitter(self, self._e1, "E1")
        self._em2 = CylEmitter(self, self._e2, "E2")
        self._s_cc1 = FanIn(self, self._cc1, FIRES_CC1, ("x",))
        self._s_cc2 = FanIn(self, self._cc2, FIRES_CC2, ("a", "b"))
        self._s_da = FanIn(self, None, FIRES_DA1, ("a", "b"))
        self.add_flow(self._em1, self._s_cc1, {("out", "x")})
        self.add_flow(self._em1, self._s_cc2, {("out", "a")})
        self.add_flow(self._em2, self._s_cc2, {("out", "b")})
        self.add_flow(self._em1, self._s_da, {("out", "a")})
        self.add_flow(self._em2, self._s_da, {("out", "b")})


FIRES_CC1, FIRES_CC2, FIRES_DA1, FIRES_DA2 = [], [], [], []


class ReArmApp(Application):
    """A.2 — only the 2-input default-AND fan-in (no latched sibling)."""

    def compose(self):
        self._e1 = AsynchronousCondition(self, name="e1")
        self._e2 = AsynchronousCondition(self, name="e2")
        self._em1 = CylEmitter(self, self._e1, "E1")
        self._em2 = CylEmitter(self, self._e2, "E2")
        self._s_da = FanIn(self, None, FIRES_DA2, ("a", "b"))
        self.add_flow(self._em1, self._s_da, {("out", "a")})
        self.add_flow(self._em2, self._s_da, {("out", "b")})


def run_section_a():
    global ARMED
    print("=== Section A.1: LATCH graph (cc1=CC(1) 1-in | cc2=CC(2) 2-in | da=default-AND 2-in) ===",
          flush=True)
    ARMED.clear()
    app = LatchApp()
    fut = app.run_async()
    windows = _drive_cycles(app, ("e1", "e2", "cc1", "cc2"))
    _teardown(app, fut, ("e1", "e2", "cc1", "cc2"), "A.1")

    c1_1, c1_2 = _in_window(FIRES_CC1, windows, 1), _in_window(FIRES_CC1, windows, 2)
    c2_1, c2_2 = _in_window(FIRES_CC2, windows, 1), _in_window(FIRES_CC2, windows, 2)
    da1_1, da1_2 = _in_window(FIRES_DA1, windows, 1), _in_window(FIRES_DA1, windows, 2)
    print(f"  A.1 attribution: cc1 c1={c1_1} c2={c1_2} total={len(FIRES_CC1)} | "
          f"cc2 c1={c2_1} c2={c2_2} total={len(FIRES_CC2)} | "
          f"da c1={da1_1} c2={da1_2} total={len(FIRES_DA1)}", flush=True)

    machine_line(
        "FACT_A_1INPUT_CC1_ONE_SHOT_LATCH",
        len(FIRES_CC1) == 1 and c1_1 == 1 and c1_2 == 0,
        f"expected exactly 1 fire on cycle 1 (cycle 2 never fires); got c1={c1_1} c2={c1_2} "
        f"total={len(FIRES_CC1)}")
    machine_line(
        "CC2_2INPUT_REFIRES_PER_CYCLE",
        c2_1 == 1 and c2_2 == 1 and len(FIRES_CC2) == 2,
        f"expected 1 fire per cycle (new finding: multi-input CC re-arms on this build); "
        f"got c1={c2_1} c2={c2_2} total={len(FIRES_CC2)}")
    machine_line(
        "DA1_CYCLE1_FIRED_ONCE",
        da1_1 == 1,
        f"expected exactly 1 default-AND fire in cycle 1; got {da1_1} "
        f"(cycle 2 in the latch graph is timing-dependent and NOT asserted: c2={da1_2})")

    print("=== Section A.2: RE-ARM graph (2-in default AND, no latched sibling) ===",
          flush=True)
    ARMED.clear()
    app2 = ReArmApp()
    fut2 = app2.run_async()
    windows2 = _drive_cycles(app2, ("e1", "e2"))
    _teardown(app2, fut2, ("e1", "e2"), "A.2")

    da2_1, da2_2 = _in_window(FIRES_DA2, windows2, 1), _in_window(FIRES_DA2, windows2, 2)
    print(f"  A.2 attribution: da c1={da2_1} c2={da2_2} total={len(FIRES_DA2)}", flush=True)
    machine_line(
        "DEFAULT_AND_REARMS_PER_CYCLE",
        da2_1 == 1 and da2_2 == 1 and len(FIRES_DA2) == 2,
        f"expected 1 fire on cycle 1 AND 1 on cycle 2 (re-arm contract); got "
        f"c1={da2_1} c2={da2_2} total={len(FIRES_DA2)}")


# ============================================================================
# Section B — serve_mode signature acceptance (RED before 58-01 Task 2)
# ============================================================================

def _ast_init_defaults(file_path: Path, class_name: str):
    """Fallback: ast.parse the file; return {param: default_node} for __init__
    (positional-or-keyword params, excluding self). None if class not found."""
    tree = ast.parse(file_path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__init__":
                    a = item.args
                    names = [x.arg for x in a.args][1:]  # drop self
                    offset = len(names) - len(a.defaults)
                    defaults = {n: None for n in names[:offset]}
                    for i, d in enumerate(a.defaults):
                        defaults[names[offset + i]] = d
                    # keyword-only params (after *args) live in kwonlyargs/kw_defaults
                    for x, d in zip(a.kwonlyargs, a.kw_defaults):
                        defaults[x.arg] = d
                    return defaults
    return None


def check_class(class_name, module, rel_path):
    try:
        mod = importlib.import_module(module)
        cls = getattr(mod, class_name)
        params = inspect.signature(cls.__init__).parameters
        if "serve_mode" not in params:
            return False, "no serve_mode parameter in __init__"
        p = params["serve_mode"]
        if p.default is not False:
            return False, f"serve_mode default is {p.default!r}, expected False"
        return True, "import + inspect.signature"
    except Exception as exc:  # import side effects on this host -> ast fallback
        defaults = _ast_init_defaults(APP_ROOT / rel_path, class_name)
        if defaults is None:
            return False, f"import failed ({type(exc).__name__}) and ast found no {class_name}"
        if "serve_mode" not in defaults:
            return False, "no serve_mode parameter in __init__ (ast)"
        d = defaults["serve_mode"]
        if d is None or not (isinstance(d, ast.Constant) and d.value is False):
            return False, (f"serve_mode default is "
                           f"{ast.unparse(d) if d is not None else 'MISSING'}, expected False")
        return True, "ast.parse fallback"


def run_section_b():
    print("=== Section B: serve_mode signature acceptance (8 fan-in classes) ===", flush=True)
    for class_name, module, rel_path in TARGETS:
        ok, detail = check_class(class_name, module, rel_path)
        machine_line(class_name, ok, detail)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit) — deadlock escaped the bound", flush=True)
    print("REARM: CHECKS FAILED (watchdog) — VERDICT: UNSAFE", flush=True)
    os._exit(2)


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    run_section_a()
    run_section_b()
    if FAILURES:
        print(f"REARM: CHECKS FAILED ({len(FAILURES)}: {', '.join(FAILURES)}) — VERDICT: UNSAFE",
              flush=True)
        os._exit(1)
    print("REARM: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
