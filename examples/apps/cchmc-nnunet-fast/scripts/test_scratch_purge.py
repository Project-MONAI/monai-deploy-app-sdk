#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""33-01 SCR-01 — headless exit-path tests for the per-study scratch lifecycle.

CPU-only, no GPU, no models, no DICOM. Proves, with fake entries/contexts
(the test_serve_forgotten_release.py pattern), that the scratch dir created
at admission is purged on EVERY exit path:

  A. egress  _finalize SUCCESS      (ctx.failure None)   -> scratch gone
  B. egress  _finalize FAILURE      (ctx.failure set)    -> scratch gone (+ D2 output purge)
  C. ingress _finalize_entry        (load failure)       -> scratch gone (+ D2 output purge)
  D. rejection-before-create        (scratch_path=None)  -> finalize no-ops cleanly

plus the unit lifecycle (create / free-space shortfall -> ScratchError /
stale-dir purge-at-start / purge no-op on None).

Run:
    /tmp/monai-env/.venv/bin/python examples/apps/cchmc-nnunet-fast/scripts/test_scratch_purge.py

Machine-parseable lines:
    SCRATCH-PURGE: <name> — <detail>
    SCRATCH-PURGE: ALL EXIT PATHS PURGE — VERDICT: SAFE
Exit 0 iff every check passes; exit 1 on any failure; exit 2 on 300 s watchdog.
"""

import logging
import os
import shutil
import sys
import tempfile
import threading
import time

logging.disable(logging.INFO)  # keep machine lines clean

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback inside my_app modules

from pathlib import Path  # noqa: E402

from my_app.study_context import StudyContext, set_current, clear as ctx_clear  # noqa: E402
from my_app import serve_state  # noqa: E402
from my_app.operators import egress_operator as eg_mod  # noqa: E402
from my_app.operators import grpc_ingress_operator as gi_mod  # noqa: E402
from my_app.serve_scratch import (  # noqa: E402
    ScratchError,
    create_study_scratch,
    purge_study_scratch,
)
from my_app.serve_publish import stage_dir_for  # noqa: E402

HARD_WATCHDOG_S = 300.0
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond), "detail": detail})
    print(f"SCRATCH-PURGE: {name} — {'PASS' if cond else 'FAIL'} {detail}")
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (300 s hard limit)", flush=True)
    print("SCRATCH-PURGE: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


class FakeEntry:
    def __init__(self):
        self.done_event = threading.Event()
        self.response = None
        self.error = None
        self.timed_out = False


class FakeQueue:
    def qsize(self):
        return 0


class FakeIngress:
    """Minimal stand-in for the attributes _finalize / _finalize_entry touch."""

    def __init__(self, entry=None):
        self._lock = threading.Lock()
        self._entries = {"TESTUID": entry} if entry is not None else {}
        self._pending_uids = {"TESTUID"} if entry is not None else set()
        self.queue = FakeQueue()


def make_ctx(base, with_scratch=True, failed=False):
    out = Path(base) / "out"
    # ENT-02 (34-02): writers write into the per-study STAGING dir
    # (<out>.tmp-<uid>); Egress publish_study() atomically renames the
    # subdirs to the final output path. Simulate that here.
    stage = stage_dir_for(out, "TESTUID")
    (stage / "SEG").mkdir(parents=True, exist_ok=True)
    (stage / "SEG" / "seg.dcm").touch()
    ctx = StudyContext(
        study_uid="TESTUID",
        input_path=Path(base) / "in",
        output_path=out,
        t_start=time.monotonic(),
    )
    if with_scratch:
        ctx.scratch_path = Path(base) / "study_TESTUID"
        (ctx.scratch_path / "temp").mkdir(parents=True, exist_ok=True)
        (ctx.scratch_path / "temp" / "overlay.dcm").touch()
    if failed:
        ctx.record_failure("write_seg", "injected test failure")
    return ctx


def reset_state_busy(uid="TESTUID"):
    serve_state.STATE.status = serve_state.IDLE  # deterministic start
    serve_state.STATE.begin_study(uid)


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    base = tempfile.mkdtemp(prefix="scratch_purge_")
    os.environ["MAP_SCRATCH_ROOT"] = base  # call-time env: unit tests use this root

    # ---- unit lifecycle ----------------------------------------------------
    d, _ = create_study_scratch("UNIT1")
    check("unit.create", d.is_dir() and str(d) == os.path.join(base, "study_UNIT1"), f"path={d}")

    try:
        create_study_scratch("UNIT1")  # stale dir: must purge + re-create
        stale_ok = d.is_dir()
    except ScratchError:
        stale_ok = False
    check("unit.stale_recreate", stale_ok)

    os.environ["MAP_SCRATCH_REQUIRED_MB"] = "999999999"
    try:
        create_study_scratch("UNIT1")
        short_ok = False
        detail = ""
    except ScratchError as exc:
        short_ok = "insufficient" in str(exc) and "999999999" in str(exc)
        detail = str(exc)
    check("unit.free_space_short", short_ok, detail)
    os.environ.pop("MAP_SCRATCH_REQUIRED_MB", None)

    purge_study_scratch(d)
    purge_study_scratch(None)  # no-op safe
    check("unit.purge", not d.exists())

    # ---- A. egress _finalize SUCCESS ---------------------------------------
    # _finalize never touches holoscan runtime state, so the instance is built
    # via __new__ (the C++ OperatorBase.__init__ segfaults non-deterministically
    # on a never-run Application). The read-only `fragment` property is shadowed
    # on the Python subclass (test process only) and StudyTimingCollector.take
    # is stubbed, so _finalize runs end-to-end on pure-Python fakes.
    eg_mod.EgressOperator.fragment = property(lambda self: None)  # shadow C++ read-only attr
    eg_mod.StudyTimingCollector.take = classmethod(lambda cls, fragment: [])
    eg = eg_mod.EgressOperator.__new__(eg_mod.EgressOperator)  # skip holoscan __init__
    eg._logger = logging.getLogger("test.egress")
    entry_a = FakeEntry()
    eg._ingress = FakeIngress(entry_a)
    ctx_a = make_ctx(os.path.join(base, "caseA"))
    set_current(ctx_a)
    reset_state_busy()
    eg._finalize(ctx_a)
    check(
        "egress.success_purge",
        not ctx_a.scratch_path.exists()
        and entry_a.done_event.is_set()
        and entry_a.error is None
        and (ctx_a.output_path / "SEG" / "seg.dcm").exists()  # published to final path
        and not stage_dir_for(ctx_a.output_path, "TESTUID").exists(),  # stage consumed
        f"scratch_gone={not ctx_a.scratch_path.exists()} resp_set={entry_a.response is not None}",
    )
    ctx_clear()

    # ---- B. egress _finalize FAILURE ---------------------------------------
    entry_b = FakeEntry()
    eg._ingress = FakeIngress(entry_b)
    ctx_b = make_ctx(os.path.join(base, "caseB"), failed=True)
    set_current(ctx_b)
    reset_state_busy()
    eg._finalize(ctx_b)
    check(
        "egress.failure_purge",
        not ctx_b.scratch_path.exists()
        and not ctx_b.output_path.exists()  # D2 output rmtree
        and entry_b.error is not None
        and "stage_at_failure=write_seg" in entry_b.error[1],
        f"err={entry_b.error}",
    )
    ctx_clear()

    # ---- C. ingress _finalize_entry (load failure) --------------------------
    ig = gi_mod.GrpcIngressOperator.__new__(gi_mod.GrpcIngressOperator)  # skip heavy __init__
    ig._logger = logging.getLogger("test.ingress")
    entry_c = FakeEntry()
    ig._ingress_lock = ig._lock = threading.Lock()
    ig._entries = {"TESTUID": entry_c}
    ig._pending_uids = {"TESTUID"}
    ig.queue = FakeQueue()
    ctx_c = make_ctx(os.path.join(base, "caseC"), failed=True)
    set_current(ctx_c)
    reset_state_busy()
    ig._finalize_entry(ctx_c, ok=False)
    check(
        "ingress.finalize_entry_purge",
        not ctx_c.scratch_path.exists()
        and not ctx_c.output_path.exists()
        and entry_c.done_event.is_set()
        and entry_c.error is not None
        and "stage_at_failure=write_seg" in entry_c.error[1],
        f"err={entry_c.error}",
    )
    ctx_clear()

    # ---- D. rejection-before-create (scratch never created) ------------------
    entry_d = FakeEntry()
    eg._ingress = FakeIngress(entry_d)
    ctx_d = make_ctx(os.path.join(base, "caseD"), with_scratch=False)
    ctx_d.scratch_path = None  # rejected before create
    set_current(ctx_d)
    reset_state_busy()
    try:
        eg._finalize(ctx_d)
        d_ok = True
    except Exception as exc:  # noqa: BLE001
        d_ok = False
    check("reject.before_create_noop", d_ok and entry_d.done_event.is_set())

    shutil.rmtree(base, ignore_errors=True)

    n_fail = sum(1 for r in RESULTS if not r["pass"])
    if n_fail == 0:
        print("SCRATCH-PURGE: ALL EXIT PATHS PURGE — VERDICT: SAFE", flush=True)
        os._exit(0)
    print(f"SCRATCH-PURGE: {n_fail}/{len(RESULTS)} FAILED — VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    main()
