#!/usr/bin/env python
"""Run-once calibration of the shape-aware VRAM admission model (33-04).

Fits the peak-working-set model

    peak_mib = a * vsum^2 + b * vsum + c      (vsum in M-voxels)

to the THREE measured floor increments of the 33-03 honest soak
(committed evidence: 33-soak-evidence.json, run of commit 8b4f6c61):

    study    payload        measured floor increment (MiB)
    S44238   payloads/soak_a    4,762   (B1 9,857 - B0 5,095)
    S64199   payloads/soak_b    8,064   (B2 13,159 - B1 9,857)
    S61512   payloads/soak_c2  21,656   (B3 26,751 - B2 13,159)

Vsum per study is COMPUTED by the estimator (my_app/study_vram) from the
staged DICOM payloads, so the calibration is self-consistent with the
runtime code path. S31322 (payloads/soak_c) is NOT a fit point (it OOMed);
it is a validation target: the fitted model must predict it far beyond the
device headroom (it in fact OOMed at 40,381/40,960 MiB in the OOM probe).

The fitted coefficients are written to my_app/study_vram_calibration.json
and committed. Re-run ONLY when the measured working set changes (new
weights or pipeline change) and the payload dir is still available.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from my_app import study_vram  # noqa: E402

# Measured floor increments, provenance: 33-soak-evidence.json (honest run,
# commit 8b4f6c61; B0=5,095, post_A=9,857, post_B=13,159, post_C=26,751 MiB).
FIT_POINTS = [
    ("S44238", "soak_a", 4762.0),
    ("S64199", "soak_b", 8064.0),
    ("S61512", "soak_c2", 21656.0),
]
VALIDATION = ("S31322", "soak_c")  # OOMed; not a fit point


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payloads", default="/raid/tmp/33-gate/payloads")
    ap.add_argument("--model", default=str(APP_DIR))
    ap.add_argument(
        "--out",
        default=str(APP_DIR / "my_app" / "study_vram_calibration.json"),
    )
    args = ap.parse_args()
    payloads = Path(args.payloads)

    def vsum_for(subdir: str) -> float:
        d = payloads / subdir
        if not d.is_dir():
            return None
        geom = study_vram.study_geometry(d)
        plans = json.loads(
            (APP_DIR / "jsonpkls" / "plans.json").read_text()
        ) if (APP_DIR / "jsonpkls").is_dir() else None
        # run_list = the serve run list (all three configs in this bundle)
        run_list = [
            "3d_lowres",
            "3d_fullres",
            "3d_cascade_fullres",
        ]
        per_cfg = study_vram.resampled_voxels_per_config(
            geom, args.model, run_list
        )
        return study_vram.vsum_mvox(per_cfg)

    pts = []
    for uid, sub, measured in FIT_POINTS:
        v = vsum_for(sub)
        if v is None:
            print(f"SKIP {uid}: {payloads / sub} not present")
            continue
        pts.append({"study": uid, "payload": sub, "vsum_mvox": round(v, 3),
                    "peak_mib": measured,
                    "source": "33-soak-evidence.json (honest run 8b4f6c61)"})
    if len(pts) < 3:
        print(f"FAIL: need 3 fit points, have {len(pts)}")
        return 1

    # Exact 3-point quadratic interpolation (Vandermonde, solved by
    # substitution-free linear algebra on the tiny 3x3).
    import numpy as np
    V = np.array([p["vsum_mvox"] for p in pts])
    Y = np.array([p["peak_mib"] for p in pts])
    M = np.vstack([V * V, V, np.ones_like(V)]).T
    a, b, c = np.linalg.solve(M, Y)

    # Report fit quality (exact by construction at the 3 points) + validation.
    for p in pts:
        pred = a * p["vsum_mvox"] ** 2 + b * p["vsum_mvox"] + c
        p["predicted_mib"] = round(pred, 1)
        p["fit_err_pct"] = round(100.0 * (pred - p["peak_mib"]) / p["peak_mib"], 3)

    val = {"study": VALIDATION[0], "payload": VALIDATION[1],
           "expected": "REJECT (study OOMed the A100 in the OOM probe; 40,381/40,960 MiB)"}
    vv = vsum_for(VALIDATION[1])
    if vv is not None:
        val["vsum_mvox"] = round(vv, 3)
        val["predicted_mib"] = round(a * vv * vv + b * vv + c, 1)

    cal = {
        "model": "quadratic_in_vsum",
        "formula": "peak_mib = a*vsum^2 + b*vsum + c   (vsum in M-voxels)",
        "vsum_definition": (
            "resampled FULL-volume (pre-crop upper bound) voxel count of the "
            "lowres + fullres configs (cascading config excluded: same space "
            "as fullres, runs after lowres; the fitted peak absorbs the small "
            "fullres/cascade overlap)"
        ),
        "a": round(float(a), 6),
        "b": round(float(b), 4),
        "c": round(float(c), 2),
        "safety_factor_default": 1.15,
        "fit_points": pts,
        "validation": val,
        "provenance": (
            "33-03 honest soak (evidence/vram_soak.json, commit 8b4f6c61): "
            "B0=5095, floors 9857/13159/26751 MiB on GPU 1 (40,960 MiB A100); "
            "payloads /raid/tmp/33-gate/payloads (soak_a/soak_b/soak_c2); "
            "airway 15-fold bundle; venv /tmp/monai-env/.venv. S31322 "
            "(soak_c) OOM-probe: RMM pool extension refused at 40,381/40,960 "
            "MiB (evidence/oom_survival.json, 2026-09-10)."
        ),
        "recompute_when": (
            "weights or pipeline change, or a new corpus study is measured "
            "that deviates from the model by > 25%"
        ),
    }
    out = Path(args.out)
    out.write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps(cal, indent=2))
    print(f"\nWROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
