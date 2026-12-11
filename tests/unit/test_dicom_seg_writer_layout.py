# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for ``DICOMSegmentationWriterOperator._to_highdicom_frame_major``."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def _fake_series(rows: int, cols: int, num_frames: int):
    inst = SimpleNamespace(get_native_sop_instance=lambda: SimpleNamespace(Rows=rows, Columns=cols))
    return SimpleNamespace(get_sop_instances=lambda: [inst] * num_frames)


def test_whd_preserves_singleton_width_and_squeezes_channel_first():
    """2-segment whd (1, 6, 4, 2) preserves singleton width; channel-first (1, W, H, D) squeezes."""
    from monai.deploy.operators.dicom_seg_writer_operator import DICOMSegmentationWriterOperator

    op = DICOMSegmentationWriterOperator.__new__(DICOMSegmentationWriterOperator)
    op._input_array_layout = "whd"

    # Case 1: two-segment whd with singleton width W=1, H=6, D=4, segs=2 -> (D=4, H=6, W=1, segs=2)
    arr_multi = np.zeros((1, 6, 4, 2), dtype=np.uint8)
    out_multi = op._to_highdicom_frame_major(arr_multi, _fake_series(rows=6, cols=1, num_frames=4))
    assert out_multi.shape == (4, 6, 1, 2)

    # Case 2: channel-first single-channel (1, W=5, H=6, D=4) -> squeezed then transposed to (D=4, H=6, W=5)
    arr_ch = np.zeros((1, 5, 6, 4), dtype=np.uint8)
    out_ch = op._to_highdicom_frame_major(arr_ch, _fake_series(rows=6, cols=5, num_frames=4))
    assert out_ch.shape == (4, 6, 5)


def test_dhw_and_legacy_preserve_single_frame_and_cubic():
    """Explicit dhw preserves (1, R, C, segs); legacy preserves cubic (N, N, N) and frame-major 4D."""
    from monai.deploy.operators.dicom_seg_writer_operator import DICOMSegmentationWriterOperator

    op_dhw = DICOMSegmentationWriterOperator.__new__(DICOMSegmentationWriterOperator)
    op_dhw._input_array_layout = "dhw"
    arr_1f = np.zeros((1, 6, 8, 2), dtype=np.uint8)
    assert op_dhw._to_highdicom_frame_major(arr_1f, _fake_series(rows=6, cols=8, num_frames=1)).shape == (1, 6, 8, 2)

    op_legacy = DICOMSegmentationWriterOperator.__new__(DICOMSegmentationWriterOperator)
    op_legacy._input_array_layout = None
    arr_cubic = np.arange(8, dtype=np.uint8).reshape((2, 2, 2))
    out_cubic = op_legacy._to_highdicom_frame_major(arr_cubic, _fake_series(rows=2, cols=2, num_frames=2))
    assert np.array_equal(out_cubic, arr_cubic)

    arr_4d_fm = np.zeros((10, 6, 8, 2), dtype=np.uint8)
    out_4d = op_legacy._to_highdicom_frame_major(arr_4d_fm, _fake_series(rows=6, cols=8, num_frames=10))
    assert out_4d.shape == (10, 6, 8, 2)
