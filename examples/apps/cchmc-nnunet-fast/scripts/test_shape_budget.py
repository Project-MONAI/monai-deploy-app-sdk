#!/usr/bin/env python
"""Headless tests for the 33-04 shape-aware admission gate.

No GPU, no daemon, no gRPC. Covers:
  1. Shape-aware admit: estimate x safety <= headroom.
  2. Shape-aware reject: estimate x safety > headroom; message says why.
  3. Free-VRAM independence: a tiny free-VRAM read (post-large-study floor)
     does NOT flip an otherwise-admissible study — the RMM pool reuses
     freed blocks, so free VRAM is informational only.
  4. Fallback: study_peak_mib=None -> 33-02 flat plans-median behavior
     (unchanged from the 33-02 contract, which test_serve_budget pins).
  5. Fallback: headroom_mib=None (pynvml ceiling unmeasured) -> flat path.
  6. Boundary: estimate x safety exactly equal to headroom ADMITS
     (inclusive <=, mirroring compute_memory_budget's inclusive semantics).
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from my_app.mem_budget import check_study_budget  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


# Minimal cfg mapping with the keys _budget_bytes needs (flat fallback path).
CFGS = [
    {
        "config_name": "3d_fullres",
        "num_input_channels": 1,
        "num_segmentation_heads": 2,
        "preprocessed_shape": (1, 256, 256, 256),
        "cropped_shape": (1, 256, 256, 256),
    }
]
GB = 1024**3
MB = 1024**2


def main() -> int:
    print("test_shape_budget")

    # 1. Shape-aware admit.
    ok, detail = check_study_budget(
        CFGS, free_vram_bytes=2 * GB,
        study_peak_mib=10 * 1024.0, headroom_mib=35 * 1024.0,
    )
    check("shape-aware admit (10 GiB est x1.15 <= 35 GiB headroom)", ok, detail)
    check("admit message is shape-aware", "shape-aware" in detail, detail)

    # 2. Shape-aware reject.
    ok, detail = check_study_budget(
        CFGS, free_vram_bytes=1.8 * GB,
        study_peak_mib=35 * 1024.0, headroom_mib=35 * 1024.0,
    )
    check("shape-aware reject (35 GiB est x1.15 > 35 GiB headroom)", not ok, detail)
    check("reject message names the gap", "will not fit" in detail and "pre-pipeline" in detail, detail)

    # 3. Free-VRAM independence (post-large-study: free VRAM sags, pool reuse covers it).
    ok, detail = check_study_budget(
        CFGS, free_vram_bytes=1800 * MB,  # ~1.8 GiB free like after S61512
        study_peak_mib=20 * 1024.0, headroom_mib=35 * 1024.0,
    )
    check("tiny free VRAM does not reject a shape-fitting study", ok, detail)

    # 4. Fallback: no estimate -> 33-02 flat behavior (median ~256^3-based estimate).
    ok_big, detail_big = check_study_budget(
        CFGS, free_vram_bytes=100 * GB,
    )
    ok_small, detail_small = check_study_budget(
        CFGS, free_vram_bytes=100 * MB,
    )
    check("flat fallback admits with ample free VRAM", ok_big, detail_big)
    check("flat fallback rejects with tiny free VRAM", not ok_small, detail_small)
    check("flat fallback message unchanged in shape", "insufficient GPU memory" in detail_small, detail_small)

    # 5. Fallback: estimate present but headroom None -> flat path (defensive).
    ok, detail = check_study_budget(
        CFGS, free_vram_bytes=100 * GB, study_peak_mib=50 * 1024.0, headroom_mib=None,
    )
    check("headroom None falls back to flat (admits)", ok, detail)

    # 6. Boundary: estimate x safety exactly == headroom ADMITS (inclusive <=).
    ok, detail = check_study_budget(
        CFGS, free_vram_bytes=1 * GB,
        study_peak_mib=35 * 1024.0 / 1.15, headroom_mib=35 * 1024.0,
    )
    check("inclusive boundary admits (est x 1.15 == headroom)", ok, detail)

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
