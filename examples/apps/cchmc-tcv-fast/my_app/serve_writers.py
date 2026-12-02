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

"""Serve-only Postprocess/writer subclasses built on :class:`monai.deploy.serve.ServeWriterMixin`."""

try:  # package-style (my_app.*)
    from my_app.app import (
        TimedDICOMSCWriterOperator,
        TimedDICOMSegmentationWriterOperator,
        TimedDICOMTextSRWriterOperator,
    )
    from my_app.operators import PostprocessOperator
except ImportError:  # flat import (my_app dir on sys.path)
    from app import (
        TimedDICOMSCWriterOperator,
        TimedDICOMSegmentationWriterOperator,
        TimedDICOMTextSRWriterOperator,
    )
    from operators import PostprocessOperator

from monai.deploy.serve import ServeWriterMixin, get_current

__all__ = [
    "ServePostprocessOperator",
    "ServeTimedDICOMSegmentationWriterOperator",
    "ServeTimedDICOMTextSRWriterOperator",
    "ServeTimedDICOMSCWriterOperator",
]


class ServePostprocessOperator(PostprocessOperator):
    """Serve-mode postprocess routing the SC overlay temp dir into per-study scratch."""

    def compute(self, op_input, op_output, context):
        ctx = get_current()
        if ctx is None:
            raise RuntimeError("ServePostprocessOperator: compute with no study in flight (slot empty)")
        self.output_folder = ctx.scratch_path if ctx.scratch_path is not None else ctx.output_path
        return super().compute(op_input, op_output, context)


class ServeTimedDICOMSegmentationWriterOperator(ServeWriterMixin, TimedDICOMSegmentationWriterOperator):
    _serve_stage = "write_seg"
    _serve_output_subdir = "SEG"
    _serve_input_ports = ("seg_image", "study_selected_series_list")


class ServeTimedDICOMTextSRWriterOperator(ServeWriterMixin, TimedDICOMTextSRWriterOperator):
    _serve_stage = "write_sr"
    _serve_output_subdir = "SR"
    _serve_input_ports = ("text", "study_selected_series_list")


class ServeTimedDICOMSCWriterOperator(ServeWriterMixin, TimedDICOMSCWriterOperator):
    _serve_stage = "write_sc"
    _serve_output_subdir = "SC"
    _serve_input_ports = ("dicom_sc_dir", "study_selected_series_list")
