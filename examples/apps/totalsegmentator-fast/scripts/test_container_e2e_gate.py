#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this copy of this software without a written permission.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phase 61-01 — CPU-only contract tests for ``container_e2e_gate.py``.

The in-container E2E + pixel-identity gate driver (the milestone gate).
These tests pin the parts that are cheap to verify WITHOUT docker/GPU:

  * matrix shape            — 3 studies (44238/64199/61512) x 2 tasks, dir
                              names match the tcia gpu tree
  * GPU discipline          — --gpu 4-7 refused (exit != 0 + message), 1 ok
  * FINAL IMAGE parse       — machine-parseable build-log marker line
  * SR-oracle controls      — the imported 59-08 parity fn (one source of
                              truth): identical passes, non-volatile
                              mutation (CompletionFlag) FAILs, volatile-only
                              mutation passes
  * verdict-line format     — PIXEL-ID-C(<task>): n/N PASS + E2E(<task>): n/N PASS
  * residency expectations  — total (models 1, 5 first-loads, 0 reloads);
                              body (1, 1, 0)

No docker, no GPU, no network: pure imports + a tmp_path DICOM fixture.
"""

import sys
from pathlib import Path

import pydicom
import pydicom.dataset as pd
from pydicom.uid import ExplicitVRLittleEndian
import pytest

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import container_e2e_gate as ceg  # noqa: E402


def test_matrix_shape():
    # both tasks in the task set
    assert set(ceg.TASKS) == {"total", "body"}
    for task in ceg.TASKS:
        matrix = ceg.identity_matrix(task)
        assert len(matrix) == 3, f"{task}: expected 3 studies, got {len(matrix)}"
        shorts = [short for _, short in matrix]
        assert shorts == ["44238", "64199", "61512"], (task, shorts)
    # study dir names match the tcia gpu tree (PROTECTED, read-only)
    for dirname, short in ceg.STUDIES:
        assert short in dirname, (dirname, short)
        assert (ceg.SRC_ROOT / dirname).is_dir(), f"missing tcia study dir: {dirname}"
    # the E2E check list is the fixed 8-check set (61-01 must_haves)
    assert len(ceg.E2E_CHECKS) == 8
    assert "batch-regression" in ceg.E2E_CHECKS
    assert "shm-small" in ceg.E2E_CHECKS and "shm-300" in ceg.E2E_CHECKS


def test_gpu_discipline():
    for bad in (4, 5, 6, 7):
        with pytest.raises(SystemExit) as ei:
            ceg.check_gpu(bad)
        assert ei.value.code not in (0, None), f"GPU {bad} must be a hard refusal"
        assert "4-7" in str(ei.value), f"refusal message must name 4-7: {ei.value}"
    # GPU 1 accepted, GPU 0 only warns
    assert ceg.check_gpu(1) is None
    assert ceg.check_gpu(0) is None


def test_final_image_parse():
    img_id = "sha256:" + "a" * 64
    line = f"FINAL IMAGE: {img_id} 11302171517"
    rec = ceg.parse_final_image_line(line)
    assert rec["id"] == img_id
    assert rec["bytes"] == 11302171517
    # a line without the marker fails
    with pytest.raises(ValueError):
        ceg.parse_final_image_line("some other build log line")


def test_sr_oracle_controls(tmp_path):
    # The parity oracle is imported from serve_pixel_identity (59-08) — one
    # source of truth; the control proves the import is live and behaves.
    spi = ceg.spi

    def mk(path, uid, tm, flag):
        fs = pd.FileDataset(str(path), pd.Dataset(), file_meta=pd.Dataset())
        fs.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.22"
        fs.file_meta.MediaStorageSOPInstanceUID = uid
        fs.file_meta.ImplementationClassUID = "1.2.3.4"
        fs.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        fs.SOPClassUID = "1.2.840.10008.5.1.4.1.1.88.22"
        fs.SOPInstanceUID = uid  # volatile
        fs.InstanceCreationTime = tm  # volatile
        fs.CompletionFlag = flag  # non-volatile
        fs.save_as(str(path), write_like_original=False)

    base = tmp_path / "base.dcm"
    mk(base, "1.2.3.100", "120000", "COMPLETE")

    # (1) identical content passes
    dup = tmp_path / "dup.dcm"
    d1 = pydicom.dcmread(str(base))
    d1.save_as(str(dup), write_like_original=False)
    assert spi.sr_content_parity(str(dup), str(base))["identical"] is True

    # (2) a NON-volatile element mutation (CompletionFlag) FAILs
    mut = tmp_path / "mut.dcm"
    d2 = pydicom.dcmread(str(base))
    d2.CompletionFlag = "INCOMPLETE"
    d2.save_as(str(mut), write_like_original=False)
    r = spi.sr_content_parity(str(mut), str(base))
    assert r["identical"] is False
    assert any("Completion" in d for d in r["content_diffs"])  # pydicom names it "Completion Flag"

    # (3) volatile-set-only mutations pass (same-length uid: the real writer
    # generates fixed-width UIDs, so the file-meta group length is stable)
    vol = tmp_path / "vol.dcm"
    mk(vol, "1.2.3.300", "235959", "COMPLETE")
    assert spi.sr_content_parity(str(vol), str(base))["identical"] is True
    # the volatile set is the committed 59-08 constant (imported, not forked)
    assert len(spi.SR_VOLATILE_TAGS) >= 8


def test_sr_reclassify_derived_group_len(tmp_path):
    # The in-container SR writer generates SOP Instance UIDs whose BYTE LENGTH
    # can differ between two runs (variable-width numeric tails). The File
    # Meta group length (0002,0000) is the byte length of the file-meta block
    # and therefore legitimately differs by the same amount. The driver must
    # reclassify that derived diff as volatile-derived — but ONLY when the
    # group-length diff is the sole content diff AND a differing SOP Instance
    # UID (0008,0018) is in the volatile list (its length source).
    spi = ceg.spi

    def mk(path, uid, tm="120000", flag="COMPLETE"):
        fs = pd.FileDataset(str(path), pd.Dataset(), file_meta=pd.Dataset())
        fs.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.22"
        fs.file_meta.MediaStorageSOPInstanceUID = uid
        fs.file_meta.ImplementationClassUID = "1.2.3.4"
        fs.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        fs.SOPClassUID = "1.2.840.10008.5.1.4.1.1.88.22"
        fs.SOPInstanceUID = uid  # volatile
        fs.InstanceCreationTime = tm  # volatile
        fs.CompletionFlag = flag  # non-volatile
        fs.save_as(str(path), write_like_original=False)

    short_uid = "1.2.3.100"
    long_uid = "1.2.3.100.11.22.33.44.55.66.77.88.99.100.101"
    base = tmp_path / "base.dcm"
    alt = tmp_path / "alt.dcm"
    mk(base, short_uid)
    mk(alt, long_uid)  # only the SOP UID differs (volatile) — but with a
    # different byte length, so the file-meta group length differs too

    sr = spi.sr_content_parity(str(alt), str(base))
    # pre-condition: the parity oracle sees exactly one non-volatile diff —
    # the derived file-meta group length — and the SOP UID in the volatile set
    assert sr["identical"] is False
    assert len(sr["content_diffs"]) == 1
    assert "(0002,0000)" in sr["content_diffs"][0]
    assert any("(0008,0018)" in v for v in sr["volatile_diffs"])

    # POSITIVE: group-length-only diff + differing SOP UID -> reclassified
    sr2 = ceg.reclassify_sr_derived_group_len(sr, "total", "61512")
    assert sr2["identical"] is True
    assert sr2["reclassified"] is True
    assert sr2["content_diffs"] == []
    assert any("(0002,0000)" in d for d in sr2["derived_volatile_diffs"])
    assert "SOP Instance UID" in sr2["reclassify_reason"]
    # reason is provenance: names the task/study and the source tag
    assert "total/61512" in sr2["reclassify_reason"]

    # NEGATIVE CONTROL (mandatory): the SAME group-length diff WITHOUT a
    # differing SOP Instance UID in the volatile list must NOT be reclassified
    neg = {
        "identical": False,
        "content_diffs": [
            "file_meta/(0002,0000) File Meta Information Group Length: '190' != '192'"
        ],
        "n_volatile_diffs": 3,
        "volatile_diffs": [
            "/(0008,0013) Instance Creation Time: '120000' != '130000'",
            "/(0008,0031) Series Time: '120000' != '130000'",
            "/(0020,0011) Series Number: '1' != '2'",
        ],
    }
    neg_out = ceg.reclassify_sr_derived_group_len(neg, "total", "61512")
    assert neg_out["identical"] is False
    assert neg_out.get("reclassified") is not True
    assert neg_out["content_diffs"] == neg["content_diffs"]

    # NEGATIVE: group-length diff + differing SOP UID + ANOTHER real content
    # diff -> stays a hard fail (never loosen beyond the exact derived case)
    mixed = {
        "identical": False,
        "content_diffs": [
            "file_meta/(0002,0000) File Meta Information Group Length: '190' != '192'",
            "/(0040,A027) Completion Flag: 'COMPLETE' != 'INCOMPLETE'",
        ],
        "n_volatile_diffs": 2,
        "volatile_diffs": [
            "/(0008,0018) SOP Instance UID: 'a' != 'b'",
            "file_meta/(0002,0003) Media Storage SOP Instance UID: 'a' != 'b'",
        ],
    }
    mixed_out = ceg.reclassify_sr_derived_group_len(mixed, "body", "44238")
    assert mixed_out["identical"] is False
    assert mixed_out.get("reclassified") is not True

    # ALREADY-PASS input is returned unchanged (no-op, no keys added)
    ok = {"identical": True, "content_diffs": [], "n_volatile_diffs": 2,
          "volatile_diffs": []}
    ok_out = ceg.reclassify_sr_derived_group_len(ok, "total", "44238")
    assert ok_out["identical"] is True
    assert ok_out.get("reclassified") is not True


def test_verdict_lines():
    assert ceg.pixel_id_verdict("total", 2, 3) == "PIXEL-ID-C(total): 2/3 PASS"
    assert ceg.parse_pixel_id_verdict("PIXEL-ID-C(total): 2/3 PASS") == ("total", 2, 3)
    assert ceg.parse_pixel_id_verdict("PIXEL-ID-C(body): 3/3 PASS") == ("body", 3, 3)
    # the dev-stack line format is a different verdict — must NOT parse here
    assert ceg.parse_pixel_id_verdict("PIXEL-ID: 6/6 PASS") is None

    assert ceg.e2e_verdict_line("body", 8, 8) == "E2E(body): 8/8 PASS"
    assert ceg.parse_e2e_verdict("E2E(body): 8/8 PASS") == ("body", 8, 8)
    assert ceg.parse_e2e_verdict("E2E(total): 7/8 PASS") == ("total", 7, 8)


def test_residency_expectations():
    # (models_len, first_loads, reloads) — 59-03 config-dedup semantics
    assert ceg.residency_expectation("total") == (1, 5, 0)
    assert ceg.residency_expectation("body") == (1, 1, 0)
    # segment structure: 117 (total) / 2 (body)
    assert ceg.SEG_EXPECTED_SEGMENTS == {"total": 117, "body": 2}
