#!/usr/bin/env python
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version.0 (the "License");
# you may not use this copy of this software without a written permission.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phase 59-08 — contract test for serve_pixel_identity.py (VAL-01 dev half).

CPU-only: imports the driver module and asserts its gate contract WITHOUT
launching any daemon or touching the GPU. The live 6-pair run (Task 2) is
the runtime proof; this test pins the driver's static contract so a
regression in the matrix/GPU-discipline/verdict format fails here first:

  * VLLM_GPUS (4-7) hard-refused, GPU 1 the default
  * exactly the 6-pair matrix: {total, body} x {44238, 64199, 61512}
  * record-first work root /raid/tmp/v60-p59-identity/
  * one SEG comparator source of truth (the committed cchmc pixel_diff.py —
    sys.path import, no forked copy)
  * the machine verdict format PIXEL-ID <task>/<study>: PASS|FAIL and the
    final PIXEL-ID: n/6 PASS line
  * SR sha256 helper is content-hashed (stable)
"""

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import serve_pixel_identity as drv  # noqa: E402


def test_gpu_discipline():
    assert drv.VLLM_GPUS == (4, 5, 6, 7), "GPUs 4-7 must be the hard-refused set"
    assert drv.DEFAULT_GPU == 1, "GPU 1 is the designated dev GPU"
    for g in (4, 5, 6, 7):
        try:
            drv.check_gpu(g)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"check_gpu({g}) must sys.exit (vLLM GPUs never)")


def test_matrix_is_exactly_6_pairs():
    pairs = drv.identity_matrix("both")
    assert len(pairs) == 6, f"expected 6 (task, study) pairs, got {len(pairs)}"
    tasks = {t for t, _ in pairs}
    studies = {s for _, s in pairs}
    assert tasks == {"total", "body"}, tasks
    assert studies == {"44238", "64199", "61512"}, studies
    # per-task matrix for single-task runs
    assert len(drv.identity_matrix("total")) == 3
    assert len(drv.identity_matrix("body")) == 3


def test_work_root_and_comparator_source():
    assert drv.WORK_ROOT == Path("/raid/tmp/v60-p59-identity"), drv.WORK_ROOT
    pd = drv.comparator_module()
    assert Path(pd.__file__).resolve().name == "pixel_diff.py"
    assert "cchmc-nnunet-fast" in str(Path(pd.__file__).resolve().parent.parent), (
        "SEG comparator must be the committed cchmc pixel_diff.py "
        "(one source of truth — no forked copy in ts-fast scripts/)"
    )


def test_verdict_format():
    v = drv.verdict_line("total", "44238", True)
    assert v == "PIXEL-ID total/44238: PASS", v
    v = drv.verdict_line("body", "61512", False)
    assert v == "PIXEL-ID body/61512: FAIL", v
    final = drv.final_verdict([{"pass": True}] * 6)
    assert final == "PIXEL-ID: 6/6 PASS", final
    assert drv.final_verdict(
        [{"pass": t} for t in (True, False, True, False, True, False)]
    ) == "PIXEL-ID: 3/6 PASS"


def test_sr_sha256_stable():
    blob = b"segmentation-report-bytes"
    a = drv.file_sha256(_tmp(tmpdir_path() / "a.bin", blob))
    b = drv.file_sha256(_tmp(tmpdir_path() / "b.bin", blob))
    assert a == b == hashlib.sha256(blob).hexdigest(), (a, b)


def _tmp(p: Path, data: bytes) -> Path:
    import tempfile
    return _TMP.ensure(p, data)


_TMP = None


def tmpdir_path() -> Path:
    import tempfile
    global _TMP
    if _TMP is None:
        _TMP = _TmpRoot(Path(tempfile.mkdtemp(prefix="p5908_test_")))
    return _TMP.root


class _TmpRoot:
    def __init__(self, root: Path):
        self.root = root

    def ensure(self, p: Path, data: bytes) -> Path:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p


def test_sr_content_parity_oracle():
    """SR parity: volatile metadata (timestamps/UIDs) tolerated, ANY content
    difference fails — the cross-run bar the plan's raw-sha256 oracle
    cannot meet (writer embeds wall-clock + random UIDs in both modes)."""
    import pydicom.dataset as pd
    from pydicom.uid import ExplicitVRLittleEndian

    def mk(path, uid, tm, flag):
        fs = pd.FileDataset(str(path), pd.Dataset(), file_meta=pd.Dataset())
        fs.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.22"
        fs.file_meta.MediaStorageSOPInstanceUID = uid
        fs.file_meta.ImplementationClassUID = "1.2.3.4"
        fs.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        fs.SOPClassUID = "1.2.840.10008.5.1.4.1.1.88.22"
        fs.SOPInstanceUID = uid
        fs.SeriesInstanceUID = "1.2.3.9"
        fs.SeriesNumber = "7"
        fs.ContentTime = tm
        fs.InstanceCreationTime = tm
        fs.CompletionFlag = flag
        fs.save_as(str(path), write_like_original=False)

    a = tmpdir_path() / "sr_a.dcm"
    b = tmpdir_path() / "sr_b.dcm"
    mk(a, "1.2.3.100", "120000", "COMPLETE")
    mk(b, "1.2.3.200", "130000", "COMPLETE")  # volatile only
    r = drv.sr_content_parity(a, b)
    assert r["identical"] is True, r["content_diffs"]
    assert r["n_volatile_diffs"] >= 3  # SOP uid, content time, instance creation time, series num
    # negative: a content (non-volatile) difference must fail with the tag named
    import pydicom
    ds = pydicom.dcmread(str(b))
    ds.CompletionFlag = "INCOMPLETE"
    c = tmpdir_path() / "sr_c.dcm"
    ds.save_as(str(c), write_like_original=False)
    r2 = drv.sr_content_parity(a, c)
    assert r2["identical"] is False
    assert any("Completion Flag" in d for d in r2["content_diffs"]), r2["content_diffs"]


def test_parser_contract():
    ap = drv.build_parser()
    ns = ap.parse_args(["--gpu", "1"])
    assert ns.gpu == 1 and ns.task == "both"
    ns = ap.parse_args(["--task", "body", "--port", "8791"])
    assert ns.task == "body" and ns.port == 8791


def main() -> int:
    tests = [
        test_gpu_discipline,
        test_matrix_is_exactly_6_pairs,
        test_work_root_and_comparator_source,
        test_verdict_format,
        test_sr_sha256_stable,
        test_sr_content_parity_oracle,
        test_parser_contract,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"test_pixel_identity_gate: {len(tests) - failed}/{len(tests)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
