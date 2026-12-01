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

"""Serve-mode writer mixin wrapping batch DICOM/output writers.

Mix :class:`ServeWriterMixin` FIRST in the MRO before a batch writer operator::

    class ServeSegWriter(ServeWriterMixin, DICOMSegmentationWriterOperator):
        _serve_stage = "write_seg"
        _serve_output_subdir = "SEG"
        _serve_input_ports = ("seg_image", "study_selected_series_list")

It adds four serve-mode invariants without modifying the batch writer:
1. Per-study staging output folder ``<output_path>.tmp-<slug>/<subdir>``.
2. A ``done`` output port that always emits ``{"study_uid", "stage"}`` on
   completion (success or failure) so :class:`EgressOperator` never deadlocks.
3. Mandatory input draining (:meth:`_drain_inputs`) on any fault/skip path so
   stale messages cannot stay armed and fire against the next study.
4. Optional fault injection via ``MAP_GRPC_FAULT_INJECT=<stage>`` (one-shot per
   process when ``_serve_fault_inject_oneshot`` is ``True``).
"""

from __future__ import annotations

import logging
import os
from typing import Any, ClassVar, Set, Tuple

from .context import get_current
from .publish import stage_dir_for

__all__ = ["ServeWriterMixin"]

_LOG = logging.getLogger(__name__)


class ServeWriterMixin:
    """Mixin adding per-study staging, ``done`` signaling, and fault draining."""

    _serve_stage: ClassVar[str] = ""
    _serve_output_subdir: ClassVar[str] = ""
    _serve_input_ports: ClassVar[Tuple[str, ...]] = ()
    _serve_fault_inject_oneshot: ClassVar[bool] = False
    _fault_inject_fired: ClassVar[Set[str]] = set()

    def setup(self, spec: Any) -> None:
        super().setup(spec)  # type: ignore[misc]
        spec.output("done")

    def _drain_inputs(self, op_input: Any) -> None:
        """Consume all declared ``_serve_input_ports`` on non-write/fault paths.

        Every non-write path must drain its inputs, otherwise Holoscan's
        message condition remains armed on stale messages and fires against
        the next study's ``StudyContext``.
        """
        logger = getattr(self, "_logger", _LOG)
        for port in self._serve_input_ports:
            try:
                op_input.receive(port)
            except Exception:  # noqa: BLE001 - port may hold no message
                logger.warning("%s: drain_inputs: no message on input port %r", type(self).__name__, port)

    def _should_inject_fault(self) -> bool:
        target = os.environ.get("MAP_GRPC_FAULT_INJECT", "")
        if not self._serve_stage or target != self._serve_stage:
            return False
        if self._serve_fault_inject_oneshot:
            if self._serve_stage in self._fault_inject_fired:
                return False
            self._fault_inject_fired.add(self._serve_stage)
        return True

    def compute(self, op_input: Any, op_output: Any, context: Any) -> Any:
        ctx = get_current()
        if ctx is None:
            raise RuntimeError(f"{type(self).__name__}: compute with no study in flight (slot empty)")

        stage_root = stage_dir_for(ctx.output_path, ctx.study_uid)
        self.output_folder = stage_root / self._serve_output_subdir if self._serve_output_subdir else stage_root

        if self._should_inject_fault():
            ctx.record_failure(self._serve_stage, f"MAP_GRPC_FAULT_INJECT: injected {self._serve_stage} failure")
            self._drain_inputs(op_input)
            op_output.emit({"study_uid": ctx.study_uid, "stage": self._serve_stage}, "done")
            return None

        try:
            return super().compute(op_input, op_output, context)  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001 - keep persistent graph alive; surface typed INTERNAL
            ctx.record_failure(self._serve_stage, f"{type(exc).__name__}: {exc}")
            return None
        finally:
            op_output.emit({"study_uid": ctx.study_uid, "stage": self._serve_stage}, "done")
