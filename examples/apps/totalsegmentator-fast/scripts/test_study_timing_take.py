#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""57-04 SRV-01 — headless CPU unit suite for the ADDITIVE
StudyTimingCollector.take() method (served-mode per-study latency capture).

Ported from cchmc-nnunet-fast (take() landed there with the Phase 32
serve stack; ts-fast's collector predates it and lacked the method).
take() atomically pops and returns ALL records of the root application —
used by the Phase 58 egress _finalize to read per-study stages[] +
latency_ms exactly once at finalization (SRV-04). The batch path never
calls take(): its records are still read via studies() and left in place
for the end-of-run summary, so this edit is batch-neutral.

CPU-only, no GPU, no models, no DICOM. my_app.operators.gpu_util imports
only stdlib + torch, so the collector is importable and runnable headless.

Proves:
  1. take.returns_all_records   — 3 distinct records for one fragment come
                                  back exactly, order preserved
  2. take.pops_records          — a second take(fragment) returns [] (popped)
  3. take.fragment_isolation    — records under fragment B are untouched by
                                  take(fragment A) (distinct _root keys)
  4. take.empty_returns_empty_list — take() on a never-recorded fragment
                                  returns []
  5. batch.studies_unchanged    — WITHOUT calling take(), studies(fragment)
                                  groups records by their 'study' field
                                  exactly as before (batch semantics intact)

Fake fragments are plain objects with no application/fragment attributes,
so _root() falls through to the object itself and distinct fakes give
distinct keys (the class-level _records dict is cleared between checks).

Run:
    cd examples/apps/totalsegmentator-fast && /tmp/monai-env/.venv/bin/python scripts/test_study_timing_take.py

Machine-parseable lines:
    TIMING-TAKE: <name> — PASS/FAIL
    TIMING-TAKE: ALL CHECKS PASS — VERDICT: SAFE
Exit 0 iff every check passes; exit 1 on any failure; exit 2 on 120 s watchdog.
"""

import os
import sys
import threading
import time

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback

try:
    from my_app.operators.gpu_util import StudyTimingCollector  # noqa: E402
except ImportError:  # flat fallback, mirrors app.py import idiom
    from operators.gpu_util import StudyTimingCollector  # noqa: E402

HARD_WATCHDOG_S = 120.0
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond)})
    print(f"TIMING-TAKE: {name} — {'PASS' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    print("TIMING-TAKE: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


class FakeFragment:
    """Plain object: no application/fragment attrs -> _root() is the object."""
    pass


def make_record(op, study, i):
    return {"operator": op, "study": study, "i": i, "duration_ms": 1.0 + i}


def main():
    threading.Thread(target=watchdog, daemon=True).start()

    frag_a = FakeFragment()
    frag_b = FakeFragment()

    try:
        # ---- 1. take returns all records, order preserved -------------------
        StudyTimingCollector.clear()
        recs = [make_record("preprocess", "S1", 1),
                make_record("slidewindow", "S1", 2),
                make_record("postprocess", "S1", 3)]
        for r in recs:
            StudyTimingCollector.record(frag_a, r)
        got = StudyTimingCollector.take(frag_a)
        check("take.returns_all_records",
              got == recs and len(got) == 3,
              f"n={len(got)} order_ok={[r['i'] for r in got] == [1, 2, 3]}")

        # ---- 2. take pops (second take is empty) ----------------------------
        got2 = StudyTimingCollector.take(frag_a)
        check("take.pops_records", got2 == [], f"second_take={got2}")

        # ---- 3. fragment isolation ------------------------------------------
        StudyTimingCollector.clear()
        StudyTimingCollector.record(frag_a, make_record("preprocess", "SA", 1))
        StudyTimingCollector.record(frag_b, make_record("preprocess", "SB", 1))
        taken_a = StudyTimingCollector.take(frag_a)
        remaining_b = StudyTimingCollector.take(frag_b)
        check("take.fragment_isolation",
              len(taken_a) == 1 and taken_a[0]["study"] == "SA"
              and len(remaining_b) == 1 and remaining_b[0]["study"] == "SB",
              f"a={[r['study'] for r in taken_a]} b={[r['study'] for r in remaining_b]}")

        # ---- 4. empty fragment -> empty list ---------------------------------
        StudyTimingCollector.clear()
        frag_c = FakeFragment()
        got_empty = StudyTimingCollector.take(frag_c)
        check("take.empty_returns_empty_list", got_empty == [],
              f"got={got_empty}")

        # ---- 5. batch semantics untouched (no take() involved) --------------
        StudyTimingCollector.clear()
        StudyTimingCollector.record(frag_a, make_record("preprocess", "SA", 1))
        StudyTimingCollector.record(frag_a, make_record("postprocess", "SA", 2))
        StudyTimingCollector.record(frag_a, make_record("preprocess", "SB", 3))
        grouped = StudyTimingCollector.studies(frag_a)
        # studies() must have read (NOT popped): a re-read returns the same data
        grouped_again = StudyTimingCollector.studies(frag_a)
        check("batch.studies_unchanged",
              set(grouped.keys()) == {"SA", "SB"}
              and len(grouped["SA"]) == 2 and len(grouped["SB"]) == 1
              and grouped == grouped_again
              and len(StudyTimingCollector._records.get(id(frag_a), [])) == 3,
              f"groups={ {k: len(v) for k, v in grouped.items()} } "
              f"records_still_present={len(StudyTimingCollector._records.get(id(frag_a), []))}")
    finally:
        StudyTimingCollector.clear()

    all_pass = all(r["pass"] for r in RESULTS)
    if all_pass:
        print("TIMING-TAKE: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
        os._exit(0)
    else:
        failed = [r["name"] for r in RESULTS if not r["pass"]]
        print(f"TIMING-TAKE: {len(failed)} CHECK(S) FAILED: {failed}", flush=True)
        print("TIMING-TAKE: VERDICT: UNSAFE", flush=True)
        os._exit(1)


if __name__ == "__main__":
    main()
