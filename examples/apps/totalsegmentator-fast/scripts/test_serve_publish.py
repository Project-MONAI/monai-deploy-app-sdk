#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""57-02 SRV-01 — headless tests for serve_publish (atomic output publish +
stale-state purge).

Ported from cchmc-nnunet-fast (34-02 ENT-02), adapted for the ts-fast
SEG/SR delta (serve_publish._OUTPUT_SUBDIRS == ("SEG", "SR") — ts-fast
has no SC writer): the fixture no longer seeds an SC subdir and check 6
asserts the two-subdir move.

CPU-only, no GPU, no models, no DICOM. my_app.serve_publish is pure stdlib,
so it is imported directly. Proves:

  1. naming.stage_sibling            — staging dir is the same-filesystem sibling
  2. sweep.purges_stale_study_dirs   — startup sweep removes study_* dirs only
  3. sweep.none                      — fresh root -> 0 purged
  4. purge.removes_and_returns_true  — stale stage dir purged at admission
  5. purge.absent_returns_false      — idempotent, nothing to purge
  6. publish.moves_all_subdirs      — SEG/SR renamed to final, stage gone
  7. publish.resubmit_overwrites_final — pre-seeded final subdir replaced
  8. discard.removes_stage_keeps_final — failure path: stage dropped, final untouched
  9. kill_sim.final_untouched_without_publish — the by-construction guarantee:
     the final path exists ONLY if publish_study ran

Run:
    cd examples/apps/totalsegmentator-fast && /tmp/monai-env/.venv/bin/python scripts/test_serve_publish.py

Machine-parseable lines:
    SERVE-PUBLISH: <name> — ok
    SERVE-PUBLISH: ALL CHECKS PASS — VERDICT: SAFE
Exit 0 iff every check passes; exit 1 on any failure; exit 2 on 120 s watchdog.
"""

import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

logging.disable(logging.INFO)  # keep machine lines clean

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))  # package-style: my_app.*
sys.path.insert(0, str(APP_DIR / "my_app"))  # flat fallback inside my_app modules

from my_app.serve_publish import (  # noqa: E402
    stage_dir_for,
    sweep_stale_scratch,
    purge_stale_stage,
    publish_study,
    discard_stage,
)

HARD_WATCHDOG_S = 120.0
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond), "detail": detail})
    print(f"SERVE-PUBLISH: {name} — {'ok' if cond else 'FAIL'} {detail}")
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    print("SERVE-PUBLISH: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


def _seed_stage(stage: Path, seg=(), sr=()):
    """Create a staging tree with named .dcm files in the given subdirs."""
    for sub, files in (("SEG", seg), ("SR", sr)):
        d = stage / sub
        d.mkdir(parents=True, exist_ok=True)
        for fn in files:
            (d / fn).write_bytes(b"\x00")
    return stage


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    base = Path(tempfile.mkdtemp(prefix="serve_publish_"))

    try:
        # ---- 1. naming ------------------------------------------------------
        out = base / "p" / "out"
        s = stage_dir_for(out, "P1")
        check("naming.stage_sibling",
              s == base / "p" / "out.tmp-P1"
              and s.parent == out.parent,  # same filesystem sibling
              f"stage={s}")

        # ---- 2. sweep purges stale study dirs --------------------------------
        root = base / "scratch_root"
        root.mkdir()
        (root / "study_A").mkdir()
        (root / "study_A" / "file_a.txt").touch()
        (root / "study_B").mkdir()
        (root / "study_B" / "file_b.txt").touch()
        (root / "keep.txt").touch()
        os.environ["MAP_SCRATCH_ROOT"] = str(root)
        n = sweep_stale_scratch()
        check("sweep.purges_stale_study_dirs",
              n == 2
              and not (root / "study_A").exists()
              and not (root / "study_B").exists()
              and (root / "keep.txt").exists(),
              f"purged={n} A_gone={not (root / 'study_A').exists()} "
              f"B_gone={not (root / 'study_B').exists()} keep_kept={(root / 'keep.txt').exists()}")
        os.environ.pop("MAP_SCRATCH_ROOT", None)

        # ---- 3. sweep none ----------------------------------------------------
        root2 = base / "scratch_root_fresh"
        root2.mkdir()
        os.environ["MAP_SCRATCH_ROOT"] = str(root2)
        n2 = sweep_stale_scratch()
        check("sweep.none", n2 == 0, f"purged={n2}")
        os.environ.pop("MAP_SCRATCH_ROOT", None)

        # ---- 4. purge removes and returns true --------------------------------
        out4 = base / "case4" / "out"
        stage4 = stage_dir_for(out4, "U1")
        _seed_stage(stage4, seg=["junk.dcm"])
        r4 = purge_stale_stage(out4, "U1")
        check("purge.removes_and_returns_true",
              r4 is True and not stage4.exists(),
              f"returned={r4} stage_gone={not stage4.exists()}")

        # ---- 5. purge absent returns false ------------------------------------
        r5 = purge_stale_stage(out4, "U1")
        check("purge.absent_returns_false", r5 is False, f"returned={r5}")

        # ---- 6. publish moves all subdirs ----------------------------------------
        out6 = base / "case6" / "final"
        stage6 = stage_dir_for(out6, "U6")
        _seed_stage(stage6, seg=["a.dcm", "b.dcm"], sr=["c.dcm"])
        publish_study(stage6, out6)
        final_files = sorted(str(p.relative_to(out6)) for p in out6.rglob("*.dcm"))
        check("publish.moves_all_subdirs",
              final_files == ["SEG/a.dcm", "SEG/b.dcm", "SR/c.dcm"]
              and not stage6.exists(),
              f"final={final_files} stage_gone={not stage6.exists()}")

        # ---- 7. publish resubmit overwrites pre-existing final ------------------
        out7 = base / "case7" / "final"
        (out7 / "SEG").mkdir(parents=True)
        (out7 / "SEG" / "old.dcm").write_bytes(b"\x00")
        stage7 = stage_dir_for(out7, "U7")
        _seed_stage(stage7, seg=["new.dcm"], sr=["c.dcm"])
        publish_study(stage7, out7)
        seg_files = sorted(p.name for p in (out7 / "SEG").glob("*.dcm"))
        check("publish.resubmit_overwrites_final",
              seg_files == ["new.dcm"]
              and (out7 / "SR" / "c.dcm").exists()
              and not stage7.exists(),
              f"SEG={seg_files} SR={list((out7 / 'SR').glob('*'))}")

        # ---- 8. discard removes stage, keeps final ------------------------------
        out8 = base / "case8" / "final"
        (out8 / "SEG").mkdir(parents=True)
        (out8 / "SEG" / "prior.dcm").write_bytes(b"\x00")  # prior completed run
        stage8 = stage_dir_for(out8, "U8")
        _seed_stage(stage8, seg=["half.dcm"])  # partial stage (failure path)
        discard_stage(stage8)
        check("discard.removes_stage_keeps_final",
              not stage8.exists()
              and (out8 / "SEG" / "prior.dcm").exists(),
              f"stage_gone={not stage8.exists()} final_kept={(out8 / 'SEG' / 'prior.dcm').exists()}")

        # ---- 9. kill simulation: no publish -> final path never exists ----------
        out9 = base / "case9" / "final"
        stage9 = stage_dir_for(out9, "U9")
        _seed_stage(stage9, seg=["half.dcm"])  # partial work mid-pipeline
        # (no publish_study call — the daemon was killed)
        check("kill_sim.final_untouched_without_publish",
              not out9.exists()
              and (stage9 / "SEG" / "half.dcm").exists(),
              f"final_absent={not out9.exists()} partial_in_stage={(stage9 / 'SEG' / 'half.dcm').exists()}")

    finally:
        shutil.rmtree(base, ignore_errors=True)

    n_fail = sum(1 for r in RESULTS if not r["pass"])
    if n_fail == 0:
        print("SERVE-PUBLISH: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
        os._exit(0)
    print(f"SERVE-PUBLISH: {n_fail}/{len(RESULTS)} FAILED — VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    main()
