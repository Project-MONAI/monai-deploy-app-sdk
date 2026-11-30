# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shape-aware per-study VRAM estimation for the ts-fast serve daemon
(59-04 / SCR-02 — the multi-part generalization of the cchmc-nnunet-fast
33-04 estimator, ported with the vsum generalized to MAX-OVER-PARTS).

The flat plan-based budget gate (``my_app.mem_budget``) uses the plans.json
MEDIAN study size as its shape term — identical for every study — so an
oversized study sails through admission and OOMs the long-lived daemon
mid-pipeline (the cchmc OOM-survival probe showed that failure bricks the
gRPC server; the only reliable protection is rejecting studies that cannot
fit BEFORE the pipeline starts).

The admission-side estimator:

* :func:`study_geometry` — header-only DICOM walk (``stop_before_pixels``;
  no pixel data, no torch, no CUDA) yielding native shape + spacing.
* :func:`resampled_voxels_per_part` — per-part resampled target shape +
  voxel count from the per-part plan info (compose-time derived, so this
  module never imports TaskSpec/plans.json itself): per axis
  ``ceil(native_extent_mm / target_spacing_mm)`` over the FULL
  (pre-crop) volume — a safe upper bound (the crop only shrinks).
* :func:`vsum_max_mvox` — Vsum in M-voxels = the MAXIMUM part's voxel
  count. **Parts are SERIALIZED** (the P9 OOM fix: one resident part at a
  time, per-part fan-in re-arms), so the resident peak is the largest
  single part's logit stack — never a sum. Summing would over-reject
  ~5x on the total task (5 same-config parts).
* :func:`estimate_study_peak_mib` — ``peak_mib = a*v^2 + b*v + c`` with
  the calibrated coefficients from ``study_vram_calibration.json``
  (59-05 commits the ts-fast fit; this module deliberately contains NO
  a/b/c constants and no cchmc numbers — until the JSON lands,
  :func:`load_calibration` returns None and the ingress uses the flat
  ``mem_budget`` fallback).

The estimate is compared at admission against the STARTUP-HEADROOM
constant (device total - startup used - slack, measured once at compose
after the warm pool) — NOT live free VRAM: the RMM pool is grow-only, so
free VRAM sags after a large study yet smaller studies still fit from pool
reuse (cchmc 33-03 soak A->B->C->D; 33-04 headroom fix). Free VRAM is
logged informationally only.

This module imports NO torch/cupy/cuda at module level — it runs on the
gRPC handler thread, which stays ML-free (pydicom + pure arithmetic).
"""

from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "StudyShapeError",
    "nvml_device_index",
    "study_geometry",
    "resampled_voxels_per_part",
    "vsum_max_mvox",
    "load_calibration",
    "estimate_study_peak_mib",
    "check_study_budget",
]

# v6.0 calibration JSON schema — the fields a committed ts-fast
# study_vram_calibration.json must carry (59-05 fits a/b/c to the ts-fast
# soak; schema mirrors the cchmc JSON, values are ts-fast's own).
_CALIBRATION_SCHEMA_KEYS = (
    "model",
    "formula",
    "vsum_definition",
    "a",
    "b",
    "c",
    "safety_factor_default",
    "fit_points",
    "validation",
    "provenance",
    "recompute_when",
)


class StudyShapeError(RuntimeError):
    """The study's geometry cannot be derived from its DICOM headers.

    Raised on missing/unreadable headers, missing spacing, empty series,
    or a malformed part-plan list. The ingress catches this and falls back
    to the flat (plans-median) estimate with a warning — an estimation
    failure must never hard-fail an admissible study, and never let the
    pipeline start blind.
    """


def nvml_device_index() -> int:
    """Physical NVML index of the device this daemon should budget against.

    Ported verbatim from cchmc study_vram (33-02 finding F2-NVML-
    PHYSICAL-INDEX): NVML indices are PHYSICAL and ignore
    CUDA_VISIBLE_DEVICES. The daemon is launched with
    CUDA_VISIBLE_DEVICES=<gpu>, so the first visible-device entry is the
    physical index we want. Unset/empty -> 0 (production single-GPU
    container: the only device). UUID or MIG-form values -> 0 (index form
    is all this deployment uses). Do NOT "fix" this to 0.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    first = raw.split(",")[0].strip()
    try:
        idx = int(first)
        return idx if idx >= 0 else 0
    except ValueError:
        return 0


def _read_header(path: Path):
    import pydicom

    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception as exc:  # noqa: BLE001 - fail loud: unreadable payloads must not silently undercount slices
        raise StudyShapeError(
            f"unreadable DICOM file {path.name}: {type(exc).__name__}: {exc}"
        ) from exc


def study_geometry(dicom_dir: Path) -> Dict[str, Any]:
    """Header-only study geometry (port of the cchmc walker, unchanged).

    Returns ``{"n_slices", "rows", "cols", "sx", "sy", "sz"}`` where
    (n_slices, rows, cols) is the native (D, H, W) array order the
    DICOMSeriesToVolumeOperator produces, and (sx, sy, sz) the physical
    spacing in (x, y, z) LPS axes: x = PixelSpacing[1] (column spacing),
    y = PixelSpacing[0] (row spacing), z = median |delta
    ImagePositionPatient z| over sorted slice positions (SliceThickness
    median fallback when no positive z deltas exist).

    Raises :class:`StudyShapeError` when the series is empty or spacing
    cannot be derived.
    """
    p = Path(dicom_dir)
    files = sorted(f for f in p.rglob("*") if f.suffix.lower() in (".dcm", ".dicom"))
    if not files:
        raise StudyShapeError(f"no DICOM instances under {p}")

    headers = [_read_header(f) for f in files]
    # Tag-based access for the dimension elements: pydicom >= 3.0 renamed
    # the ImageRows/ImageColumns keyword aliases, while (0028,0010)/
    # (0028,0011) tag access is stable.
    TAG_ROWS = (0x0028, 0x0010)
    TAG_COLS = (0x0028, 0x0011)
    TAG_PSPACING = (0x0028, 0x0030)
    TAG_IPP = (0x0020, 0x0032)
    TAG_ST = (0x0018, 0x0050)

    first = None
    zs: List[float] = []
    thicknesses: List[float] = []
    n_image_instances = 0
    for ds in headers:
        try:
            int(ds[TAG_ROWS].value)
        except Exception:  # noqa: BLE001 - not an image instance
            continue
        n_image_instances += 1
        if first is None:
            try:
                float(ds[TAG_PSPACING].value[0])
            except Exception:  # noqa: BLE001
                pass  # image instance without PixelSpacing; keep looking
            else:
                first = ds
        try:
            zs.append(float(ds[TAG_IPP].value[2]))
        except Exception:  # noqa: BLE001
            pass
        try:
            thicknesses.append(float(ds[TAG_ST].value))
        except Exception:  # noqa: BLE001
            pass
    if first is None:
        raise StudyShapeError(f"no image instance with rows/PixelSpacing under {p}")
    rows = int(first[TAG_ROWS].value)
    cols = int(first[TAG_COLS].value)
    pixel_spacing = [float(v) for v in first[TAG_PSPACING].value]  # [row, col]

    sz: Optional[float] = None
    if len(zs) >= 2:
        z_sorted = sorted(zs)
        dz = [z_sorted[i + 1] - z_sorted[i] for i in range(len(zs) - 1)]
        dz = [d for d in dz if d > 0]
        if dz:
            sz = statistics.median(dz)
    if sz is None and thicknesses:
        sz = statistics.median(t for t in thicknesses if t > 0)
    if sz is None or sz <= 0:
        raise StudyShapeError("cannot derive slice spacing (no ImagePositionPatient z deltas or SliceThickness)")

    return {
        "n_slices": n_image_instances,
        "rows": rows,
        "cols": cols,
        "sx": pixel_spacing[1],
        "sy": pixel_spacing[0],
        "sz": float(sz),
    }


def _part_name(part: Mapping[str, Any]) -> str:
    name = part.get("part") or part.get("name")
    if not name:
        raise StudyShapeError(f"part plan missing 'part'/'name' key: {dict(part)!r}")
    return str(name)


def _part_spacing(part: Mapping[str, Any]) -> Tuple[float, float, float]:
    raw = part.get("spacing")
    if raw is None:
        raise StudyShapeError(f"part plan {_part_name(part)!r} missing 'spacing'")
    try:
        spx, spy, spz = (float(v) for v in raw)
    except (TypeError, ValueError):
        raise StudyShapeError(
            f"part plan {_part_name(part)!r} spacing must be (x, y, z) in mm, got {raw!r}"
        ) from None
    if not (spx > 0 and spy > 0 and spz > 0):
        raise StudyShapeError(f"part plan {_part_name(part)!r} spacing must be all > 0, got {raw!r}")
    return spx, spy, spz


def resampled_voxels_per_part(
    geom: Mapping[str, Any], part_plans: Sequence[Mapping[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """Per-part resampled target shape + voxel count (pre-crop upper bound).

    For each part plan (compose-time derived per-part plan info; see the
    module docstring — this function never reads plans.json itself) the
    target shape is, per axis, ``ceil(native_extent_mm / spacing_mm)``
    where the native extents are ``cols*sx`` (x), ``rows*sy`` (y),
    ``n_slices*sz`` (z) and the part's target spacing is given in (x, y,
    z) LPS order. ``ceil`` (not the pipeline's ``round``) makes the
    estimate a strict upper bound; the quadratic calibration (59-05) is
    fit against exactly this convention, so the estimator is the single
    source of truth for both fit and admission.

    The crop step (nonzero-mask bbox) is skipped deliberately: it only
    SHRINKS the volume, so the full-volume target is safe for admission.

    Returns ``{part_name: {"new_shape": (d, h, w), "voxels": int}}`` with
    new_shape in the native (D, H, W) order the pipeline uses.

    Raises :class:`StudyShapeError` on an empty/malformed part-plan list.
    """
    if not part_plans:
        raise StudyShapeError("empty part_plans")
    n_slices = int(geom["n_slices"])
    rows = int(geom["rows"])
    cols = int(geom["cols"])
    sx = float(geom["sx"])
    sy = float(geom["sy"])
    sz = float(geom["sz"])
    if min(n_slices, rows, cols, sx, sy, sz) <= 0:
        raise StudyShapeError(f"non-positive geometry components: {dict(geom)!r}")

    extent_x = cols * sx  # mm
    extent_y = rows * sy  # mm
    extent_z = n_slices * sz  # mm

    out: Dict[str, Dict[str, Any]] = {}
    for part in part_plans:
        name = _part_name(part)
        spx, spy, spz = _part_spacing(part)
        if name in out:
            raise StudyShapeError(f"duplicate part name {name!r} in part_plans")
        d = math.ceil(extent_z / spz)
        h = math.ceil(extent_y / spy)
        w = math.ceil(extent_x / spx)
        out[name] = {"new_shape": (d, h, w), "voxels": d * h * w}
    return out


def vsum_max_mvox(per_part: Mapping[str, Mapping[str, Any]]) -> float:
    """Vsum in M-voxels = the MAXIMUM part's resampled voxel count.

    Parts are SERIALIZED per the P9 OOM fix (one resident part at a time;
    per-part fan-in re-arms), so the resident logit-stack peak is the
    largest SINGLE part — never a sum. Summing the 5 same-config total
    parts would over-reject ~5x. Documented: the quadratic model
    (``a*v^2 + b*v + c``) is fit by 59-05 against exactly this definition,
    so the fitted peak already absorbs the shared (pre-part) working set.
    """
    if not per_part:
        return 0.0
    return max(float(info["voxels"]) for info in per_part.values()) / 1e6


def _calibration_path() -> Path:
    override = os.environ.get("MAP_VRAM_CALIBRATION")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "study_vram_calibration.json"


def load_calibration(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Load the ts-fast calibration (a/b/c coefficients + provenance).

    * missing file -> **None** (no exception — callers degrade to the
      flat ``mem_budget`` path; 59-04 ships with the JSON deliberately
      absent so the shape-aware path is inert until 59-05 fits it);
    * present file -> parsed + schema-checked against the v6.0 fields; a
      PRESENT but broken file raises :class:`ValueError` (a committed
      calibration that does not parse is a deployment bug — the ingress
      still guards with a warning + flat fallback, it never bricked the
      RPC).
    """
    p = Path(path) if path is not None else _calibration_path()
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"ts-fast VRAM calibration {p} unreadable: {exc}") from exc
    missing = [k for k in _CALIBRATION_SCHEMA_KEYS if k not in data]
    if missing:
        raise ValueError(f"ts-fast VRAM calibration {p} missing v6.0 schema fields: {missing}")
    for key in ("a", "b", "c"):
        float(data[key])  # validate presence/type
    return data


def estimate_study_peak_mib(
    dicom_dir: Path,
    part_plans: Sequence[Mapping[str, Any]],
    calibration: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Estimate the study's peak GPU working set (MiB above the startup
    floor).

    Model: ``peak_mib = a * vsum^2 + b * vsum + c`` with ``vsum`` in
    M-voxels (see :func:`vsum_max_mvox`) — the quadratic interpolates the
    59-05 ts-fast soak fit points exactly and is convex (conservative)
    beyond them.

    ``part_plans`` is the compose-time per-part plan info (a list of
    mappings with ``part``/``name``, ``spacing`` (x, y, z) mm, and
    optional ``num_segmentation_heads``/``num_input_channels`` metadata)
    — the gRPC thread never imports TaskSpec/plans.json.

    Returns ``(peak_mib, detail)``; detail carries the geometry, the
    per-part target shapes/voxel counts, the vsum, and the model string
    (for the admission log line). Raises :class:`StudyShapeError` on
    unreadable geometry, malformed part plans, or NO available
    calibration (the ingress's flat-fallback trigger).
    """
    if not part_plans:
        raise StudyShapeError("empty part_plans")
    cal: Optional[Dict[str, Any]]
    if calibration is not None:
        cal = dict(calibration)
    else:
        cal = load_calibration()
    if cal is None:
        raise StudyShapeError(
            "no ts-fast VRAM calibration available (study_vram_calibration.json "
            "absent — committed by 59-05); caller must use the flat plan-based "
            "budget fallback"
        )
    geom = study_geometry(dicom_dir)
    per_part = resampled_voxels_per_part(geom, part_plans)
    vsum = vsum_max_mvox(per_part)
    peak = float(cal["a"]) * vsum * vsum + float(cal["b"]) * vsum + float(cal["c"])
    by_name = {_part_name(p): p for p in part_plans}
    detail = {
        "geom": {k: geom[k] for k in ("n_slices", "rows", "cols", "sx", "sy", "sz")},
        "per_part": {
            name: {
                "new_shape": info["new_shape"],
                "voxels": info["voxels"],
                **{
                    k: by_name[name][k]
                    for k in ("num_segmentation_heads", "num_input_channels", "config_name")
                    if k in by_name[name]
                },
            }
            for name, info in per_part.items()
        },
        "vsum_mvox": round(vsum, 3),
        "model": f"peak_mib = {cal['a']}v^2 + {cal['b']}v + {cal['c']} (v in M-voxels, vsum = max-over-parts)",
    }
    return peak, detail


def check_study_budget(
    estimate_mib: float,
    headroom_mib: float,
    free_vram_bytes: Optional[int],
    safety_factor: float = 1.15,
) -> Tuple[bool, str]:
    """Shape-aware admission decision (59-04 / SCR-02).

    Admit iff ``estimate_mib * safety_factor <= headroom_mib`` — the
    INCLUSIVE ``<=`` semantics: a study exactly at the headroom fits.
    ``headroom_mib`` is the STARTUP-HEADROOM constant (device total -
    startup used - slack, measured once at compose after the warm pool).
    The decision is deliberately INDEPENDENT of ``free_vram_bytes``: the
    RMM pool is grow-only, so after a large study free VRAM is low yet
    smaller studies still fit from pool reuse — free VRAM appears in the
    detail string as informational only. Message shape mirrors cchmc's
    33-04 lines so log lines stay familiar across apps.

    (The flat ``mem_budget`` path is a separate ingress branch — it does
    not route through this helper.)
    """
    required_mib = float(estimate_mib) * float(safety_factor)
    free_mb = (int(free_vram_bytes) / 2**20) if free_vram_bytes is not None else float("nan")
    if required_mib <= float(headroom_mib):
        return True, (
            f"budget ok: shape-aware estimate ~{required_mib:.0f} MiB (incl. "
            f"{safety_factor}x safety) <= pool headroom ~{float(headroom_mib):.0f} MiB "
            f"(free VRAM ~{free_mb:.0f} MiB, informational)"
        )
    return False, (
        f"study will not fit: shape-aware estimate ~{required_mib:.0f} MiB (incl. "
        f"{safety_factor}x safety) > pool headroom ~{float(headroom_mib):.0f} MiB "
        f"(free VRAM ~{free_mb:.0f} MiB, informational); rejected pre-pipeline"
    )
