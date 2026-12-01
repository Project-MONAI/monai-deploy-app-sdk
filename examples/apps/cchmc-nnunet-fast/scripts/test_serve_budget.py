#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""33-02 SCR-02 — headless per-RPC budget-gate tests.

CPU-only, no GPU, no models, no holoscan graph: module-level imports +
fakes only (the test_scratch_purge.py pattern — the C++ OperatorBase ctor
segfaults on a never-run Application, so no operator is ever constructed;
only the production module-level `_reject_budget` helper is exercised,
which is exactly the function the ProcessStudy reject path calls).

Cases:
  A. small-free-vram rejection — check_study_budget with free_vram_bytes=1000
     returns (False, detail) with "insufficient GPU memory" and both the
     required- and free-MiB numbers.
  B. reject-after-create wiring (the SCR-01 leak guard): a REAL per-study
     scratch dir is created via production create_study_scratch (MAP_SCRATCH_ROOT
     pointed at a temp root), a sentinel file is written inside, a fake ctx
     is passed through the production _reject_budget, and the test asserts
     the return code is grpc.StatusCode.RESOURCE_EXHAUSTED AND the scratch
     dir + sentinel are GONE (a bare-abort regression would leave the dir
     and fail here).
  C. residue sweep — os.scandir of the temp root shows zero study_* entries.

Run:
    /tmp/monai-env/.venv/bin/python examples/apps/cchmc-nnunet-fast/scripts/test_serve_budget.py

Machine-parseable lines:
    SERVE-BUDGET: <name> — PASS|FAIL <detail>
    SERVE-BUDGET: REJECT-AFTER-CREATE PURGES — VERDICT: SAFE
Exit 0 iff every check passes; exit 1 on any failure; exit 2 on 300 s watchdog.
"""

import logging
import os
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

logging.disable(logging.INFO)  # keep machine lines clean

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback inside my_app modules

from pathlib import Path  # noqa: E402

import grpc  # noqa: E402

from my_app.mem_budget import check_study_budget  # noqa: E402
from my_app.serve_scratch import create_study_scratch  # noqa: E402
from my_app.operators import grpc_ingress_operator as gi_mod  # noqa: E402

HARD_WATCHDOG_S = 300.0
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond), "detail": detail})
    print(f"SERVE-BUDGET: {name} — {'PASS' if cond else 'FAIL'} {detail}")
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (300 s hard limit)", flush=True)
    print("SERVE-BUDGET: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


def _cfg(name, preprocessed, cropped, heads, channels=1):
    return {
        "config_name": name,
        "num_input_channels": channels,
        "num_segmentation_heads": heads,
        "preprocessed_shape": preprocessed,
        "cropped_shape": cropped,
    }


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    # Temp work under /raid/tmp/33-gate/ (record-first: the base dir is LEFT
    # on disk as a run record; the test asserts zero study_* residue inside).
    base = Path(tempfile.mkdtemp(prefix="serve_budget_", dir="/raid/tmp/33-gate"))
    os.environ["MAP_SCRATCH_ROOT"] = str(base)  # call-time env, 33-01 convention
    logger = logging.getLogger("test.serve_budget")

    # ---- A. small-free-vram rejection --------------------------------------
    # The three airway-like median-size cfg mappings (same shape as
    # app.py._budget_cfgs output / test_mem_budget.py).
    cfgs = [
        _cfg("3d_fullres", (1, 240, 240, 240), (1, 216, 216, 216), heads=2),
        _cfg("3d_lowres", (1, 240, 240, 240), (1, 216, 216, 216), heads=2),
        _cfg("3d_cascade_fullres", (1, 240, 240, 240), (1, 216, 216, 216), heads=2),
    ]
    ok, detail = check_study_budget(cfgs, free_vram_bytes=1000)
    check(
        "reject.small_free_vram",
        ok is False
        and detail.startswith("insufficient GPU memory")
        and detail.count("MiB") >= 2,
        detail,
    )

    # ---- B. reject-after-create wiring (SCR-01 leak guard) ------------------
    # Production scratch creation: real study_<uid> dir under the temp root.
    uid = "BUDGETREJ"
    scratch_path, _ = create_study_scratch(uid)
    sentinel = scratch_path / "sentinel.txt"
    sentinel.write_text("sentinel")
    assert scratch_path.is_dir() and sentinel.is_file()

    # Fake ctx: _reject_budget only touches study_uid + scratch_path.
    ctx = SimpleNamespace(study_uid=uid, scratch_path=scratch_path)
    code = gi_mod._reject_budget(ctx, logger, detail)

    check(
        "reject.typed_code",
        code == grpc.StatusCode.RESOURCE_EXHAUSTED,
        f"code={code} expected={grpc.StatusCode.RESOURCE_EXHAUSTED}",
    )
    check(
        "reject.after_create_purged",
        not scratch_path.exists() and not sentinel.exists(),
        f"dir_exists={scratch_path.exists()} sentinel_exists={sentinel.exists()}",
    )

    # ---- C. residue sweep ----------------------------------------------------
    residue = [e.name for e in os.scandir(base) if e.name.startswith("study_")]
    check("residue.sweep_zero_study_dirs", residue == [], f"residue={residue}")

    n_fail = sum(1 for r in RESULTS if not r["pass"])
    if n_fail == 0:
        print("SERVE-BUDGET: REJECT-AFTER-CREATE PURGES — VERDICT: SAFE", flush=True)
        os._exit(0)
    print(f"SERVE-BUDGET: {n_fail}/{len(RESULTS)} FAILED — VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    main()
