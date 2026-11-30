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

"""Serve-only writer subclasses for totalsegmentator-fast built on ``monai.deploy.serve``."""

import os
from pathlib import Path

try:  # package-style (my_app.*)
    from my_app.app import (
        TimedDICOMSegmentationWriterOperator,
        TimedDICOMTextSRWriterOperator,
    )
    from my_app.operators.seg_emit_operator import SegEmitOperator
except ImportError:  # flat import (my_app dir on sys.path)
    from app import (
        TimedDICOMSegmentationWriterOperator,
        TimedDICOMTextSRWriterOperator,
    )
    from operators.seg_emit_operator import SegEmitOperator

from monai.deploy.serve import ServeWriterMixin, get_current

__all__ = [
    "ServeTimedDICOMSegmentationWriterOperator",
    "ServeTimedDICOMTextSRWriterOperator",
    "ServeSegEmitOperator",
]


class _TotalSegServeWriterMixin(ServeWriterMixin):
    """TotalSeg serve writer mixin: one-shot fault injection + dynamic input-port draining."""

    _serve_fault_inject_oneshot = True

    def _drain_inputs(self, op_input) -> None:
        for attr in (
            "input_name_seg",
            "input_name_series",
            "input_name_output_folder",
            "input_name_dict",
            "input_name_dcm_series",
        ):
            port = getattr(self, attr, None)
            if port is not None:
                op_input.receive(port)


class ServeTimedDICOMSegmentationWriterOperator(_TotalSegServeWriterMixin, TimedDICOMSegmentationWriterOperator):
    _serve_stage = "write_seg"
    _serve_output_subdir = "SEG"


class ServeTimedDICOMTextSRWriterOperator(_TotalSegServeWriterMixin, TimedDICOMTextSRWriterOperator):
    _serve_stage = "write_sr"
    _serve_output_subdir = "SR"


class ServeSegEmitOperator(SegEmitOperator):
    """Serve-mode dev-npy emit (no ``done`` port; dev evidence only)."""

    def _serve_resolve_emit_dir(self, ctx) -> Path:
        d = Path(ctx.scratch_path) / "npy"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _drain_inputs(self, op_input) -> None:
        if self._mode == "total":
            ports = (SegEmitOperator.INPUT_MERGED, SegEmitOperator.INPUT_DHW, SegEmitOperator.INPUT_META)
        else:
            ports = (SegEmitOperator.INPUT_MERGED, SegEmitOperator.INPUT_DICOM, SegEmitOperator.INPUT_META)
        for port in ports:
            op_input.receive(port)

    def compute(self, op_input, op_output, context):
        if os.environ.get("HOLOSCAN_EMIT_NPY") == "0":
            self._drain_inputs(op_input)
            self._logger.info("serve emit disabled (HOLOSCAN_EMIT_NPY=0)")
            return None
        ctx = get_current()
        if ctx is None:
            self._drain_inputs(op_input)
            self._logger.warning(
                "%s: late compute with no study in flight (slot already "
                "cleared by egress finalize); dropping dev-emit no-op",
                type(self).__name__,
            )
            return None
        self._output_dir = self._serve_resolve_emit_dir(ctx)
        return super().compute(op_input, op_output, context)
