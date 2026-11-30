#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""59-04 RED/GREEN — CPU unit suite for the ts-fast shape-aware VRAM
estimator (my_app.study_vram, SCR-02).

No GPU, no torch, no daemon. Synthetic DICOM headers are written with
pydicom to a temp dir and read back through the module's own
``stop_before_pixels`` path — exactly the read the gRPC handler thread
performs (ML-free).

Cases:
  V1  geometry            — synthetic 3-instance series, exact
                            {n_slices, rows, cols, sx, sy, sz}; SliceThickness
                            fallback series
  V2  no spacing          — StudyShapeError (median-z exhausted, no ST)
  V3  per-part resample   — resampled voxel count at plans spacing matches
                            hand-computed ceil-to-voxel math; axis-pairing
                            pinned by an anisotropic case
  V4  MAX-OVER-PARTS      — the load-bearing case: with two parts the vsum
                            is the LARGEST part's voxel count (parts are
                            serialized per the P9 OOM fix), NEVER the sum;
                            head count does not change the vsum
  V5  quadratic model     — estimate == a*v^2 + b*v + c exactly (synthetic
                            a/b/c — NOT cchmc's numbers); safety factor in
                            the budget comparison
  V6  check_study_budget  — inclusive <= boundary ADMIT; > headroom REJECT
                            with both numbers in the detail; free VRAM
                            informational only (not consulted); calibration
                            missing -> StudyShapeError (the ingress's flat
                            fallback trigger)
  V7  load_calibration    — missing file -> None (no exception); v6.0-schema
                            file -> parsed; cchmc's committed JSON loads from
                            its own repo path with DIFFERENT a/b/c (copy-paste
                            guard: the ts-fast module source contains none of
                            cchmc's values; with ts-fast's own JSON absent the
                            default load is None -> flat fallback active)

Run:
    cd examples/apps/totalsegmentator-fast && /tmp/monai-env/.venv/bin/python scripts/test_study_vram.py

Machine-parseable lines:
    VRAM: <name> — PASS/FAIL
    VRAM: ALL CHECKS PASS — VERDICT: SAFE
Exit 0 iff every check passes; exit 1 on any failure; exit 2 on 120 s watchdog.
"""

import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback

CCHMC_CAL = (
    Path(APP_DIR).parent / "cchmc-nnunet-fast" / "my_app" / "study_vram_calibration.json"
)
# cchmc's committed coefficients — present here ONLY so the copy-paste guard
# can assert the ts-fast module source does not contain them.
CCHMC_ABC = (0.164953, 22.6545, 4238.07)

HARD_WATCHDOG_S = 120.0
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond)})
    print(f"VRAM: {name} — {'PASS' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    print("VRAM: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


def _write_instance(dirpath, fname, rows, cols, pixel_spacing, ipp=None, st=None):
    """Minimal CT header-only instance (no PixelData; stop_before_pixels)."""
    import pydicom
    d = pydicom.Dataset()
    d.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    d.Modality = "CT"
    d.file_meta = pydicom.Dataset()
    d.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    # digits-only UID suffix (pydicom UI VR is strict about characters)
    d.file_meta.MediaStorageSOPInstanceUID = "1.2.3." + ("".join(filter(str.isdigit, fname)) or "1")
    d.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    d.Rows = rows
    d.Columns = cols
    if pixel_spacing is not None:
        d.PixelSpacing = pixel_spacing
    if ipp is not None:
        d.ImagePositionPatient = ipp
    if st is not None:
        d.SliceThickness = st
    p = Path(dirpath) / fname
    d.save_as(str(p), write_like_original=False)


def _series_a(dirpath):
    """3 instances; middle one MISSING IPP; PS=[0.5, 1.0] (row, col)."""
    _write_instance(dirpath, "im1.dcm", 128, 64, [0.5, 1.0], ipp=[10.0, 20.0, 0.0], st=2.0)
    _write_instance(dirpath, "im2.dcm", 128, 64, [0.5, 1.0], ipp=None, st=2.0)
    _write_instance(dirpath, "im3.dcm", 128, 64, [0.5, 1.0], ipp=[10.0, 20.0, 4.0], st=2.0)


def _series_st_fallback(dirpath):
    """3 instances, NO IPP at all; ST medians to 2.0; PS=[0.7, 0.8]."""
    for i, st in enumerate([2.0, 3.0, 2.0], start=1):
        _write_instance(dirpath, f"im{i}.dcm", 512, 256, [0.7, 0.8], ipp=None, st=st)


def _series_no_zspacing(dirpath):
    """3 instances with PS but no IPP and no SliceThickness."""
    for i in range(3):
        _write_instance(dirpath, f"im{i+1}.dcm", 256, 256, [0.5, 0.5], ipp=None, st=None)


def _part(part, spacing, heads=26, channels=1, config_name="3d_fullres"):
    return {
        "part": part,
        "config_name": config_name,
        "spacing": spacing,  # (x, y, z) mm — target spacing per LPS axis
        "num_segmentation_heads": heads,
        "num_input_channels": channels,
    }


def main():
    import my_app.study_vram as sv
    from my_app.study_vram import StudyShapeError

    threading.Thread(target=watchdog, daemon=True).start()

    tmp = Path(tempfile.mkdtemp(prefix="vram_test_"))
    saved_override = os.environ.get("MAP_VRAM_CALIBRATION")
    try:
        # Synthetic a/b/c (deliberately different from cchmc's 0.164953/22.6545/4238.07)
        CAL = {"a": 0.2, "b": 10.0, "c": 5000.0}
        A, B, C = CAL["a"], CAL["b"], CAL["c"]

        def f(v):
            return A * v * v + B * v + C

        # ============================ V1 geometry ============================
        d_a = tmp / "series_a"
        d_a.mkdir()
        _series_a(d_a)
        g = sv.study_geometry(d_a)
        exp = {"n_slices": 3, "rows": 128, "cols": 64, "sx": 1.0, "sy": 0.5, "sz": 4.0}
        check("V1.median_z_with_missing_ipp", g == exp, f"got {g}, want {exp}")

        d_b = tmp / "series_st"
        d_b.mkdir()
        _series_st_fallback(d_b)
        gb = sv.study_geometry(d_b)
        expb = {"n_slices": 3, "rows": 512, "cols": 256, "sx": 0.8, "sy": 0.7, "sz": 2.0}
        check("V1.st_fallback_median", gb == expb, f"got {gb}, want {expb}")

        # ============================ V2 no spacing ==========================
        d_c = tmp / "series_noz"
        d_c.mkdir()
        _series_no_zspacing(d_c)
        try:
            sv.study_geometry(d_c)
            check("V2.no_spacing_raises", False, "no exception raised")
        except StudyShapeError:
            check("V2.no_spacing_raises", True)

        d_d = tmp / "series_nops"
        d_d.mkdir()
        _write_instance(d_d, "im1.dcm", 64, 64, None, ipp=[0, 0, 0], st=2.0)
        try:
            sv.study_geometry(d_d)
            check("V2.no_pixelspacing_raises", False, "no exception raised")
        except StudyShapeError:
            check("V2.no_pixelspacing_raises", True)

        # ======================= V3 per-part resample ========================
        # geometry G: extents x = 200*0.5 = 100 mm, y = 100*0.5 = 50 mm,
        #              z = 10*2.0 = 20 mm
        G = {"n_slices": 10, "rows": 100, "cols": 200, "sx": 0.5, "sy": 0.5, "sz": 2.0}
        p15 = _part("organs", (1.5, 1.5, 1.5), heads=26)
        p30 = _part("vertebrae", (3.0, 3.0, 3.0), heads=5)
        per = sv.resampled_voxels_per_part(G, [p15, p30])
        # 1.5 mm iso: (ceil(20/1.5), ceil(50/1.5), ceil(100/1.5)) = (14, 34, 67)
        exp15 = (14, 34, 67)
        got15 = tuple(per["organs"]["new_shape"])
        check("V3.iso15_shape", got15 == exp15, f"got {got15}, want {exp15}")
        check("V3.iso15_voxels", per["organs"]["voxels"] == 14 * 34 * 67,
              f"got {per['organs']['voxels']}, want {14 * 34 * 67}")
        # 3.0 mm iso: (ceil(20/3), ceil(50/3), ceil(100/3)) = (7, 17, 34)
        exp30 = (7, 17, 34)
        got30 = tuple(per["vertebrae"]["new_shape"])
        check("V3.iso30_shape", got30 == exp30, f"got {got30}, want {exp30}")
        check("V3.iso30_voxels", per["vertebrae"]["voxels"] == 7 * 17 * 34,
              f"got {per['vertebrae']['voxels']}, want {7 * 17 * 34}")
        # anisotropic (x,y,z) = (1.0, 1.0, 4.0) — pins the axis pairing:
        # x: ceil(100/1.0)=100, y: ceil(50/1.0)=50, z: ceil(20/4.0)=5
        paniso = _part("lungs", (1.0, 1.0, 4.0), heads=3)
        peran = sv.resampled_voxels_per_part(G, [paniso])
        expa = (5, 50, 100)  # (d, h, w)
        gota = tuple(peran["lungs"]["new_shape"])
        check("V3.aniso_axis_pairing", gota == expa, f"got {gota}, want {expa}")
        check("V3.aniso_voxels", peran["lungs"]["voxels"] == 5 * 50 * 100,
              f"got {peran['lungs']['voxels']}, want {5 * 50 * 100}")

        # ====================== V4 MAX-OVER-PARTS (load-bearing) =============
        v15 = per["organs"]["voxels"] / 1e6   # 31.892
        v30 = per["vertebrae"]["voxels"] / 1e6  # 4.046
        vmax = max(v15, v30)
        vsum = sv.vsum_max_mvox(per)
        check("V4.vsum_is_max_not_sum", vsum == vmax, f"vsum {vsum}, max {vmax}")
        check("V4.not_the_sum", vsum != (v15 + v30), f"vsum {vsum} == sum?")
        # two parts, identical geometry (only head counts differ) -> vsum
        # equals the single part's count, not double
        per_same = {"a": {"voxels": 31892}, "b": {"voxels": 31892}}
        check("V4.same_geom_heads_irrelevant", sv.vsum_max_mvox(per_same) == 31892 / 1e6,
              f"got {sv.vsum_max_mvox(per_same)}")
        # end-to-end (on series_a's own geometry): estimate == f(max-part
        # vsum), NOT f(sum of parts)
        per_da = sv.resampled_voxels_per_part(g, [p15, p30])
        vmax_a = max(v["voxels"] for v in per_da.values()) / 1e6
        est, detail = sv.estimate_study_peak_mib(d_a, [p15, p30], calibration=CAL)
        exp_est = f(vmax_a)
        exp_sum_est = f(sum(v["voxels"] for v in per_da.values()) / 1e6)
        check("V4.e2e_estimate_max_part", est == exp_est,
              f"est {est:.6f}, want {exp_est:.6f}")
        check("V4.e2e_not_sum_estimate", est != exp_sum_est,
              f"est {est:.6f} == sum-based {exp_sum_est:.6f}?")
        check("V4.detail_carries_per_part_and_vsum",
              detail.get("vsum_mvox") is not None and "per_part" in detail
              and "organs" in detail["per_part"] and "geom" in detail
              and "model" in detail,
              f"detail keys {sorted(detail)}")

        # ========================= V5 quadratic model ========================
        v5 = 14.824  # arbitrary M-vox value
        check("V5.quadratic_exact", f(v5) == A * v5 * v5 + B * v5 + C)
        # safety factor: boundary is inclusive in check_study_budget (V6a
        # exercises the exact == case with the real default 1.15)
        ok_s, det_s = sv.check_study_budget(f(v5), f(v5) * 1.15, 10 * 1024 * 2**20)
        check("V5.safety_boundary_admit", ok_s, f"detail {det_s}")
        ok_s2, _ = sv.check_study_budget(f(v5), f(v5) * 1.15 - 1.0, 10 * 1024 * 2**20)
        check("V5.safety_just_over_reject", not ok_s2)

        # ======================== V6 check_study_budget ======================
        est6 = f(14.824)
        req = est6 * 1.15  # same expression the implementation uses
        ok, det = sv.check_study_budget(est6, req, 8 * 1024 * 2**20)
        check("V6.inclusive_boundary_admit", ok, f"detail {det}")
        check("V6.admit_detail_shape",
              "shape-aware" in det and "informational" in det
              and f"{req:.0f}" in det and f"{req:.0f}" in det,
              f"detail {det}")
        headr = req - 1.0
        ok2, det2 = sv.check_study_budget(est6, headr, 8 * 1024 * 2**20)
        check("V6.over_headroom_reject", not ok2, f"detail {det2}")
        check("V6.reject_detail_both_numbers",
              f"{req:.0f}" in det2 and f"{headr:.0f}" in det2, f"detail {det2}")
        # free VRAM must NOT be consulted: two very different free values ->
        # identical decision, detail marks it informational
        ok_lo, _ = sv.check_study_budget(est6, req + 1000.0, 100 * 2**20)
        ok_hi, _ = sv.check_study_budget(est6, req + 1000.0, 40 * 1024 * 2**20)
        check("V6.free_vram_informational_only", ok_lo == ok_hi and ok_lo,
              f"lo={ok_lo} hi={ok_hi}")
        # OOM-class study: a 625 M-vox study against a ~30 GiB headroom must
        # REJECT (the cchmc S31322 analog, ts-fast-free numbers)
        big_v = 625.938
        ok_big, det_big = sv.check_study_budget(f(big_v), 30000.0, 8 * 1024 * 2**20)
        check("V6.oom_class_reject", not ok_big and "will not fit" in det_big,
              f"ok={ok_big} detail {det_big}")
        # calibration missing -> StudyShapeError (the ingress flat-fallback
        # trigger): point the override at a nonexistent file
        os.environ["MAP_VRAM_CALIBRATION"] = str(tmp / "absent_calibration.json")
        try:
            sv.estimate_study_peak_mib(d_a, [p15], calibration=None)
            check("V6.no_calibration_flat_fallback_trigger", False, "no exception")
        except StudyShapeError as e:
            check("V6.no_calibration_flat_fallback_trigger",
                  "calibration" in str(e).lower(), f"msg: {e}")

        # ========================= V7 load_calibration =======================
        os.environ["MAP_VRAM_CALIBRATION"] = str(tmp / "absent_calibration.json")
        check("V7.missing_file_none", sv.load_calibration() is None)
        # v6.0-schema file parses
        schema = dict(CAL, model="quadratic_in_vsum",
                      formula="peak_mib = a*vsum^2 + b*vsum + c   (vsum in M-voxels)",
                      vsum_definition="max-over-parts resampled voxel count (M-voxels)",
                      safety_factor_default=1.15,
                      fit_points=[{"study": "syn", "vsum_mvox": 1.0, "peak_mib": 1.0}],
                      validation={"study": "syn", "expected": "synthetic"},
                      provenance="synthetic test file",
                      recompute_when="weights or pipeline change")
        calpath = tmp / "cal.json"
        calpath.write_text(__import__("json").dumps(schema))
        os.environ["MAP_VRAM_CALIBRATION"] = str(calpath)
        loaded = sv.load_calibration()
        check("V7.schema_file_parses",
              loaded is not None and float(loaded["a"]) == 0.2
              and loaded["model"] == "quadratic_in_vsum", f"got {loaded}")
        # copy-paste guard 1: cchmc's committed JSON loads with ITS values...
        cc = sv.load_calibration(CCHMC_CAL)
        check("V7.cchmc_json_loads",
              cc is not None and tuple(round(float(cc[k]), 6) for k in ("a", "b", "c"))
              == CCHMC_ABC,
              f"got {None if cc is None else (cc.get('a'), cc.get('b'), cc.get('c'))}")
        # ...while the ts-fast module source contains NONE of them
        src = Path(sv.__file__).read_text()
        check("V7.no_cchmc_numbers_in_module",
              all(str(v) not in src for v in CCHMC_ABC),
              "module source must not hard-code cchmc's a/b/c")
        # copy-paste guard 2: with ts-fast's own JSON absent (this phase),
        # the default load is None -> the flat fallback is the live path
        os.environ.pop("MAP_VRAM_CALIBRATION", None)
        ts_default = Path(sv.__file__).resolve().parent / "study_vram_calibration.json"
        if not ts_default.exists():
            check("V7.ts_fast_cal_absent_flat_active", sv.load_calibration() is None)
        else:  # forward-compat: once 59-05 commits it, it must parse
            check("V7.ts_fast_cal_parses", sv.load_calibration() is not None)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("unhandled_exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        if saved_override is None:
            os.environ.pop("MAP_VRAM_CALIBRATION", None)
        else:
            os.environ["MAP_VRAM_CALIBRATION"] = saved_override
        shutil.rmtree(tmp, ignore_errors=True)

    all_pass = all(r["pass"] for r in RESULTS)
    if all_pass:
        print(f"VRAM: ALL CHECKS PASS ({len(RESULTS)}/{len(RESULTS)}) — VERDICT: SAFE",
              flush=True)
        os._exit(0)
    else:
        failed = [r["name"] for r in RESULTS if not r["pass"]]
        print(f"VRAM: {len(failed)} CHECK(S) FAILED: {failed}", flush=True)
        print("VRAM: VERDICT: UNSAFE", flush=True)
        os._exit(1)


if __name__ == "__main__":
    main()
