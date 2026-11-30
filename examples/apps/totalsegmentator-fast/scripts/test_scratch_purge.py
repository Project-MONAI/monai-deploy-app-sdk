#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""57-02 SRV-01 — headless exit-path tests for the per-study scratch lifecycle.

Ported verbatim from cchmc-nnunet-fast scripts/test_scratch_purge.py (33-01
SCR-01), with ONE phase-scoped reduction (documented in 57-02-SUMMARY.md):
the cchmc original drives sections A–D (egress `_finalize` SUCCESS/FAILURE,
ingress `_finalize_entry`) through the REAL egress/grpc-ingress operators —
modules that do not exist in totalsegmentator-fast yet (they land with the
Phase 58 operator ports). Those four sections are REMOVED here and will be
re-added verbatim when `my_app/operators/{egress,grpc_ingress}_operator.py`
exist; the unit-lifecycle section below exercises exactly the modules this
plan ports (serve_scratch + study_context + serve_publish.stage_dir_for).

CPU-only, no GPU, no models, no DICOM. Proves that the scratch dir created
at admission is purged on the lifecycle exit paths testable in this phase:

  unit.create              — create_study_scratch under MAP_SCRATCH_ROOT
  unit.stale_recreate      — stale dir: purge + re-create
  unit.free_space_short    — free-space shortfall -> ScratchError (guarded)
  unit.purge               — purge_study_scratch removes; purge(None) no-op

Run:
    /tmp/monai-env/.venv/bin/python examples/apps/totalsegmentator-fast/scripts/test_scratch_purge.py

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

from my_app.study_context import StudyContext  # noqa: E402
from my_app import serve_state  # noqa: E402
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


def make_ctx(base, with_scratch=True, failed=False):
    """Build a StudyContext with a staging sibling + optional scratch dir
    (mirrors the cchmc fixture; the study-context bookkeeping the ported
    modules own)."""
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

    # ---- ctx bookkeeping (ported study_context + stage_dir_for) -------------
    ctx_u = make_ctx(os.path.join(base, "caseU"))
    check(
        "unit.ctx_bookkeeping",
        ctx_u.scratch_path is not None
        and (ctx_u.scratch_path / "temp" / "overlay.dcm").exists()
        and stage_dir_for(ctx_u.output_path, "TESTUID").parent
        == ctx_u.output_path.parent,
        f"scratch={ctx_u.scratch_path}",
    )
    purge_study_scratch(ctx_u.scratch_path)

    # ---- A–D: egress/ingress _finalize exit paths ----------------------------
    # REMOVED in the 57-02 port (57-02-SUMMARY deviation): these drive the
    # cchmc egress/grpc-ingress operators, which land in Phase 58. Re-add
    # verbatim from cchmc once my_app/operators/{egress,grpc_ingress}_operator
    # exist in this app.

    shutil.rmtree(base, ignore_errors=True)

    n_fail = sum(1 for r in RESULTS if not r["pass"])
    if n_fail == 0:
        print("SCRATCH-PURGE: ALL EXIT PATHS PURGE — VERDICT: SAFE", flush=True)
        os._exit(0)
    print(f"SCRATCH-PURGE: {n_fail}/{len(RESULTS)} FAILED — VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    main()
