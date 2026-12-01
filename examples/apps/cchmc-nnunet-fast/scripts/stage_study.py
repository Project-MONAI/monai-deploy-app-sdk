#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
#
"""SEL-01-style DICOM staging helper (Phase 33-03, SCR-03).

Copies a source DICOM study directory and patches HEADERS ONLY — the image
(pixel) bytes are byte-identical in the staged copy (verified by the
callers; this script does a raw-pixel compare on a sample of files before
reporting STAGED and refuses to claim success if any differ).

Fields patched (metadata-only, per instance):

* ``StudyID``          := ``<new_uid>``  (the daemon's admission guard
  compares the on-disk StudyID against the request's study_uid)
* ``StudyInstanceUID`` := ``<new_uid>``  (33-03 plan: the staged study is
  identified by its new uid end-to-end)
* ``SeriesInstanceUID``:= one fresh ``pydicom.uid.generate_uid()`` per
  staged copy (all instances in the copy share the single series)
* ``SOPInstanceUID``   := fresh ``generate_uid()`` per instance (and the
  FileMeta ``MediaStorageSOPInstanceUID`` is kept in sync)
* ``FrameOfReferenceUID`` := fresh ``generate_uid()`` per staged copy
  (documented extension of the plan's patch list — see note below)
* ``StudyDescription`` := ``--desc`` (default: dest dir stem)
* ``Modality``         := ``--modality`` (default ``MR`` — the cchmc app's
  series rule is ``Modality: (?i)MR``)
* ``SliceThickness``   := ``--thickness`` (default ``1.0`` — series rule
  requires ``SliceThickness <= 1``)

FrameOfReferenceUID note (recorded, not assumed): the plan's patch list
named StudyInstanceUID / SeriesInstanceUID / SOPInstanceUID. The source
corpus files also carry a shared ``FrameOfReferenceUID`` (VR=UI) that a
full VR=='UI' walk would attribute to BOTH copies of the same source,
while the app's SEG writer copies FrameOfReferenceUID from the input into
the output — so without patching it, the UID-differential gate (study A
inputs vs study B outputs) would show a false-positive overlap of a
SOURCE-shared value, not a cross-study state leak. Patching it keeps A
and B fully UID-disjoint so the gate measures what it is meant to
measure (cross-study daemon state). Image bytes are still untouched.

Safety:
* refuses to write outside /raid/tmp/ (dest is resolved and prefix-checked)
* refuses to write INTO a PROTECTED tree (any path under
  /raid/map_outputs or /raid/tmp/ts_baseline is rejected even if it were
  inside /raid/tmp — belt-and-braces)
* idempotent: if the dest exists and its first instance's
  StudyInstanceUID already equals ``<new_uid>``, nothing is written and
  the script exits 0 with a SKIP note

Prints (final line): ``STAGED <new_uid> -> <dest> (n files, k instances)``
or ``SKIPPED (idempotent) <new_uid> -> <dest>``.
"""

import argparse
import shutil
import sys
from pathlib import Path

import pydicom
from pydicom.uid import generate_uid

ALLOWED_ROOT = Path("/raid/tmp")
PROTECTED_PREFIXES = (Path("/raid/map_outputs"), Path("/raid/tmp/ts_baseline"))


def _refuse(dest: Path) -> None:
    rp = dest.resolve()
    if not str(rp).startswith(str(ALLOWED_ROOT) + "/") and rp != ALLOWED_ROOT:
        sys.exit(f"ERROR: refusing to write outside {ALLOWED_ROOT}: {rp}")
    for pfx in PROTECTED_PREFIXES:
        if str(rp).startswith(str(pfx)):
            sys.exit(f"ERROR: refusing to write into protected tree {pfx}: {rp}")


def _first_dcm(d: Path):
    files = sorted(f for f in d.rglob("*") if f.suffix.lower() in (".dcm", ".dicom"))
    if not files:
        sys.exit(f"ERROR: no DICOM files under {d}")
    return files


def stage(src: Path, dest: Path, new_uid: str, modality: str,
          thickness: str, desc: str) -> None:
    _refuse(dest)
    if not src.is_dir():
        sys.exit(f"ERROR: source dir not found: {src}")

    # idempotency: already staged with this uid -> no-op
    if dest.exists():
        try:
            first = pydicom.dcmread(_first_dcm(dest)[0], stop_before_pixels=True)
            if str(first.StudyInstanceUID).strip() == new_uid:
                n = sum(1 for x in dest.rglob("*") if x.is_file())
                print(f"SKIPPED (idempotent) {new_uid} -> {dest} ({n} files)")
                return
        except Exception:
            pass  # unreadable dest -> fall through and re-stage
        # dest exists but with a different uid: re-staging is allowed
        # (record-first: the prior tree is replaced, both live under
        # /raid/tmp and are the gate's own artifacts).

    # ---- copy (image bytes preserved: copy2, no re-encode of pixels) ----
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    files = _first_dcm(src)
    n_copied = 0
    for f in sorted(src.iterdir()):
        if f.is_file():
            shutil.copy2(f, dest / f.name)
            n_copied += 1

    # ---- header patch (metadata only) ----
    # ONE fresh SeriesInstanceUID and ONE fresh FrameOfReferenceUID per staged
    # copy (all instances of the series share them — highdicom's SEG writer
    # requires all source images to be one consistent series); SOP UIDs are
    # per-instance.
    series_uid = generate_uid()
    frame_uid = generate_uid()
    for f in files:
        dst = dest / f.name
        ds = pydicom.dcmread(dst)
        ds.StudyID = new_uid
        ds.StudyInstanceUID = new_uid
        ds.SeriesInstanceUID = series_uid
        sop = generate_uid()
        ds.SOPInstanceUID = sop
        if "MediaStorageSOPInstanceUID" in ds.file_meta:
            ds.file_meta.MediaStorageSOPInstanceUID = sop
        ds.FrameOfReferenceUID = frame_uid
        ds.StudyDescription = desc
        ds.Modality = modality
        ds.SliceThickness = thickness
        ds.save_as(str(dst), write_like_original=False)

    # ---- pixel-byte identity check (all files) ----
    # Uncompressed explicit-VR-LE corpus: the raw PixelData element bytes
    # ARE the pixel bytes (no decode needed, no force=True).
    bad = []
    for f in files:
        a = pydicom.dcmread(src / f.name)
        b = pydicom.dcmread(dest / f.name)
        pa = bytes(a["PixelData"].value) if "PixelData" in a else b""
        pb = bytes(b["PixelData"].value) if "PixelData" in b else b""
        if pa != pb:
            bad.append(f.name)
    if bad:
        sys.exit(f"ERROR: pixel bytes differ in {len(bad)} file(s) after staging: {bad[:5]}")

    print(f"STAGED {new_uid} -> {dest} ({n_copied} files, {len(files)} instances)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", type=Path, help="source DICOM study directory (read-only)")
    p.add_argument("dest", type=Path, help="dest directory under /raid/tmp/")
    p.add_argument("new_uid", help="new StudyID/StudyInstanceUID for the staged copy")
    p.add_argument("--modality", default="MR", help="Modality to set (default MR)")
    p.add_argument("--thickness", default="1.0", help="SliceThickness to set (default 1.0)")
    p.add_argument("--desc", default=None, help="StudyDescription (default: dest stem)")
    a = p.parse_args()
    desc = a.desc if a.desc is not None else a.dest.name
    stage(a.src, a.dest, a.new_uid, a.modality, a.thickness, desc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
