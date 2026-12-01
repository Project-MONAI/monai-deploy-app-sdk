#!/usr/bin/env python
"""Headless unit tests for my_app/study_vram.py (33-04 / SCR-02 option C).

No GPU, no gRPC, no daemon. Verifies:
  1. resampled-voxel math reproduces the pipeline's logged new_shape values
     (ground truth from 33-03 soak / OOM-probe daemon logs) on synthetic
     geometry dicts — isolates the _compute_new_shape replica from DICOM I/O.
  2. vsum_mvox counts lowres + fullres only (cascade excluded).
  3. The committed calibration JSON reproduces its three fit points within
     0.5% and is monotonically increasing for v > 0.
  4. nvml_device_index() CUDA_VISIBLE_DEVICES mapping (F2 fix).
  5. study_geometry raises StudyShapeError on an empty directory.
  6. (env-gated) end-to-end estimate_study_peak_mib against the staged
     /raid/tmp/33-gate payloads, if present.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from my_app import study_vram  # noqa: E402
from my_app.study_vram import StudyShapeError, nvml_device_index  # noqa: E402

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


def test_shape_math():
    """1. Resampled-voxel math vs pipeline-logged new_shape (ground truth)."""
    print("test_shape_math")
    run_list = ["3d_lowres", "3d_fullres", "3d_cascade_fullres"]
    cases = [
        # (label, geom, expected new_shape per config) — from daemon logs; spacings from the staged DICOM headers
        ("S44238", dict(n_slices=42, rows=512, cols=512, sx=0.462891, sy=0.462891, sz=2.0),
         {"3d_lowres": (266, 94, 266), "3d_fullres": (337, 119, 337)}),
        ("S64199", dict(n_slices=217, rows=512, cols=512, sx=0.449219, sy=0.449219, sz=2.0),
         {"3d_lowres": (258, 487, 258), "3d_fullres": (327, 617, 327)}),
        ("S61512", dict(n_slices=300, rows=512, cols=512, sx=0.625, sy=0.625, sz=2.0),
         {"3d_lowres": (359, 674, 359), "3d_fullres": (455, 853, 455)}),
        ("S31322", dict(n_slices=345, rows=512, cols=512, sx=0.898438, sy=0.898438, sz=2.0),
         {"3d_lowres": (516, 775, 516), "3d_fullres": (654, 981, 654)}),
    ]
    for label, geom, expected in cases:
        per = study_vram.resampled_voxels_per_config(geom, APP_DIR, run_list)
        for cfg, exp_shape in expected.items():
            got = tuple(per[cfg]["new_shape"])
            check(f"{label}/{cfg} shape {exp_shape}", got == tuple(exp_shape), f"got {got}")
    # cascade == fullres space (documented invariant of the bundle)
    per = study_vram.resampled_voxels_per_config(cases[2][1], APP_DIR, run_list)
    check(
        "cascade == fullres voxels (S61512)",
        per["3d_cascade_fullres"]["voxels"] == per["3d_fullres"]["voxels"],
    )


def test_vsum_definition():
    """2. vsum = lowres + fullres; cascade excluded."""
    print("test_vsum_definition")
    per = {
        "3d_lowres": {"new_shape": (266, 94, 266), "voxels": 6_654_096},
        "3d_fullres": {"new_shape": (337, 119, 337), "voxels": 13_529_021},
        "3d_cascade_fullres": {"new_shape": (337, 119, 337), "voxels": 13_529_021},
    }
    v = study_vram.vsum_mvox(per)
    exp = (6_654_096 + 13_529_021) / 1e6
    check("vsum excludes cascade", abs(v - exp) < 1e-6, f"got {v}, want {exp}")


def test_calibration_model():
    """3. Committed calibration reproduces fit points; monotone for v > 0."""
    print("test_calibration_model")
    cal = study_vram.load_calibration(APP_DIR / "my_app" / "study_vram_calibration.json")
    a, b, c = float(cal["a"]), float(cal["b"]), float(cal["c"])

    def f(v: float) -> float:
        return a * v * v + b * v + c

    for p in cal["fit_points"]:
        pred = f(p["vsum_mvox"])
        err = abs(pred - p["peak_mib"]) / p["peak_mib"]
        check(f"fit point {p['study']} within 0.5%", err < 0.005, f"pred {pred:.1f} vs {p['peak_mib']}")

    vs = [x * 1.0 for x in range(1, 2000, 7)]
    vals = [f(v) for v in vs]
    mono = all(x2 > x1 for x1, x2 in zip(vals, vals[1:]))
    check("monotone increasing for v > 0", mono)

    val = cal["validation"]
    check(
        "S31322 predicted > 35 GiB (must reject)",
        f(val["vsum_mvox"]) > 35 * 1024,
        f"pred {f(val['vsum_mvox']):.0f} MiB",
    )


def test_nvml_index():
    """4. F2 fix: NVML physical index follows CUDA_VISIBLE_DEVICES first entry."""
    print("test_nvml_index")
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        check("unset -> 0", nvml_device_index() == 0)
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        check("'1' -> 1", nvml_device_index() == 1)
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
        check("'2,3' -> 2 (first entry)", nvml_device_index() == 2)
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-uuid-abc"
        check("UUID -> 0", nvml_device_index() == 0)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        check("-1 -> 0", nvml_device_index() == 0)
        os.environ["CUDA_VISIBLE_DEVICES"] = "  "
        check("blank -> 0", nvml_device_index() == 0)
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved


def test_geometry_errors():
    """5. Empty dir -> StudyShapeError."""
    print("test_geometry_errors")
    with tempfile.TemporaryDirectory() as td:
        try:
            study_vram.study_geometry(Path(td))
            check("empty dir raises", False, "no exception raised")
        except StudyShapeError:
            check("empty dir raises StudyShapeError", True)
    # unparseable .dcm -> fail loud (flat-estimate fallback upstream), never a silent undercount
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "corrupt.dcm").write_text("not a dicom file\n")
        try:
            study_vram.study_geometry(Path(td))
            check("unparseable .dcm raises", False, "no exception raised")
        except StudyShapeError:
            check("unparseable .dcm raises StudyShapeError", True)
    # readable instance without image dimensions -> no image instance -> StudyShapeError
    import pydicom

    real_read = study_vram._read_header

    def fake_read(path):
        return pydicom.Dataset()  # no tags at all

    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "meta-only.dcm").write_text("")
        study_vram._read_header = fake_read
        try:
            study_vram.study_geometry(Path(td))
            check("no-dim instance raises", False, "no exception raised")
        except StudyShapeError:
            check("readable-but-no-dims instance raises StudyShapeError", True)
        finally:
            study_vram._read_header = real_read


def test_end_to_end_staged():
    """6. (env-gated) full estimate against staged 33-gate payloads."""
    print("test_end_to_end_staged")
    payloads = Path("/raid/tmp/33-gate/payloads")
    if not payloads.is_dir():
        print("  skip /raid/tmp/33-gate/payloads not present")
        return
    cal = study_vram.load_calibration()
    expect = {
        "soak_a": 4762.0,   # S44238
        "soak_b": 8064.0,   # S64199
        "soak_c2": 21656.0,  # S61512
    }
    for sub, exp_mib in expect.items():
        est, detail = study_vram.estimate_study_peak_mib(
            payloads / sub, APP_DIR, ["3d_lowres", "3d_fullres", "3d_cascade_fullres"], cal
        )
        err = abs(est - exp_mib) / exp_mib
        check(
            f"e2e {sub} ~ measured increment",
            err < 0.02,  # exact by construction (fit point); 2% for float round-trip
            f"est {est:.1f} vs {exp_mib}",
        )
    est, _ = study_vram.estimate_study_peak_mib(
        payloads / "soak_c", APP_DIR, ["3d_lowres", "3d_fullres", "3d_cascade_fullres"], cal
    )
    check("e2e S31322 estimate > 35 GiB", est > 35 * 1024, f"est {est:.0f} MiB")


def main() -> int:
    test_shape_math()
    test_vsum_definition()
    test_calibration_model()
    test_nvml_index()
    test_geometry_errors()
    test_end_to_end_staged()
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
