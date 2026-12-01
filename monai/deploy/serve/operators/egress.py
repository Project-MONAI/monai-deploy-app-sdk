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

"""Serve-mode Egress operator: study completion -> atomic publish -> RPC resolution.

Parameterizes writer completion ports via ``done_ports`` (e.g. 2-port SEG+SR or
3-port SEG+SR+SC) and supports optional advisory ``expected_done_counts`` for
multi-series/fan-out topologies. Completion is gated on the per-study stage set
(``ctx.serve_seen_stages``) rather than one-shot ``CountCondition(1)``, which
latches permanently in long-lived Holoscan graphs.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

from .. import require_serve_dependencies

require_serve_dependencies()

import grpc  # noqa: E402

from ..context import StudyContext
from ..context import clear as study_context_clear  # noqa: E402
from ..context import get_current
from ..proto import map_service_pb2  # noqa: E402
from ..publish import discard_stage, publish_study, stage_dir_for  # noqa: E402
from ..scratch import purge_study_scratch  # noqa: E402
from ..state import STATE  # noqa: E402

try:
    from monai.deploy.core import Operator as _OperatorBase
    from monai.deploy.core import OperatorSpec
except ImportError:  # pragma: no cover - CPU-only unit tests without Holoscan
    _OperatorBase = object  # type: ignore[misc, assignment]
    OperatorSpec = Any  # type: ignore[misc, assignment]

__all__ = ["EgressOperator", "DEFAULT_DONE_PORTS"]

DEFAULT_DONE_PORTS: Dict[str, str] = {
    "seg_done": "write_seg",
    "sr_done": "write_sr",
    "sc_done": "write_sc",
}


class EgressOperator(_OperatorBase):  # type: ignore[valid-type, misc]
    """Match finished writer stages to the in-flight RPC future and finalize.

    Args:
        fragment: Owning Holoscan ``Fragment`` or ``Application``.
        ingress: :class:`GrpcIngressOperator` instance owning the queue, lock,
            ``_entries``, ``_in_flight``, and ``_pending_uids`` bookkeeping.
        done_ports: Mapping of input port name -> logical stage name
            (default: ``{"seg_done": "write_seg", "sr_done": "write_sr", "sc_done": "write_sc"}``).
        expected_done_counts: Optional advisory per-port done message counts
            for post-finalize verification logging (never gates finalization).
        timing_collector_fn: Optional callable ``(fragment) -> list[dict]``
            returning per-stage timing records (each dict with ``"operator"``
            and ``"duration_ms"`` keys).
        name: Operator name in the Holoscan graph.
    """

    def __init__(
        self,
        fragment: Any,
        ingress: Any,
        done_ports: Optional[Mapping[str, str]] = None,
        expected_done_counts: Optional[Mapping[str, int]] = None,
        timing_collector_fn: Optional[Callable[[Any], List[Dict[str, Any]]]] = None,
        name: str = "egress",
    ) -> None:
        ports = dict(done_ports) if done_ports is not None else dict(DEFAULT_DONE_PORTS)
        if not ports:
            raise ValueError("done_ports must contain at least one port -> stage mapping")

        # Initialize all attributes BEFORE super().__init__ because Holoscan's
        # Operator.__init__ invokes self.setup(spec) immediately.
        self._logger = logging.getLogger(f"{__name__}.{type(self).__name__}")
        self._ingress = ingress
        self._done_port_stage: Dict[str, str] = ports
        self._all_stages = frozenset(ports.values())
        self._expected_done_counts: Optional[Dict[str, int]] = (
            dict(expected_done_counts) if expected_done_counts is not None else None
        )
        self._received_counts: Dict[str, int] = {}
        self._timing_collector_fn = timing_collector_fn
        self._counts_lock = threading.Lock()
        self._fragment_ref = fragment

        if _OperatorBase is not object:
            super().__init__(fragment, name=name)

    @property
    def done_ports(self) -> Dict[str, str]:
        """Return a copy of the configured ``port -> stage`` mapping."""
        return dict(self._done_port_stage)

    def setup(self, spec: OperatorSpec) -> None:
        for port in self._done_port_stage:
            spec.input(port)

    def compute(self, op_input: Any, op_output: Any, context: Any) -> None:
        # Drain ALL configured done ports on every fire: an unconsumed done
        # message stays in the receiver queue and causes Holoscan's event
        # scheduler to hot-loop.
        ctx = get_current()
        stages = set()
        for port, default_stage in self._done_port_stage.items():
            while True:
                msg = op_input.receive(port)
                if msg is None:
                    break
                if not isinstance(msg, dict):
                    stages.add(default_stage)
                    with self._counts_lock:
                        self._received_counts[port] = self._received_counts.get(port, 0) + 1
                    continue
                muid = msg.get("study_uid")
                if ctx is not None and muid is not None and muid != ctx.study_uid:
                    continue
                stages.add(msg.get("stage") or default_stage)
                with self._counts_lock:
                    self._received_counts[port] = self._received_counts.get(port, 0) + 1

        if not stages:
            return
        if ctx is None:
            self._logger.error("egress: done message with no study in flight; dropping %s", sorted(stages))
            return

        with self._counts_lock:
            ctx.serve_seen_stages |= stages
            complete = self._all_stages <= ctx.serve_seen_stages
        if complete:
            self._finalize(ctx)

    def _finalize(self, ctx: StudyContext) -> None:
        """Atomically claim the in-flight entry, publish/discard, purge scratch, and unblock."""
        with self._ingress._lock:
            claimed = self._ingress._entries.pop(ctx.study_uid, None)
            entry = getattr(self._ingress, "_in_flight", None) or claimed
            self._ingress._in_flight = None

        if entry is None:
            self._logger.warning("egress: finalize for %s with no entry — already resolved; skipping", ctx.study_uid)
            return

        latency_ms = (time.monotonic() - ctx.t_start) * 1000.0
        records: List[Dict[str, Any]] = []
        if self._timing_collector_fn is not None:
            try:
                records = list(self._timing_collector_fn(getattr(self, "fragment", self._fragment_ref)) or [])
            except Exception as exc:  # noqa: BLE001 - timing must never block finalize
                self._logger.warning("egress: timing collector failed: %s", exc)

        if not entry.timed_out:
            if ctx.failure is not None:
                entry.error = (
                    grpc.StatusCode.INTERNAL,
                    f"stage_at_failure={ctx.failure[0]}; {ctx.failure[1]}",
                )
            else:
                resp = map_service_pb2.StudyResponse(status="OK", latency_ms=latency_ms)
                for rec in records:
                    if not isinstance(rec, dict):
                        continue
                    try:
                        dur = float(rec.get("duration_ms", 0.0))
                    except (TypeError, ValueError):
                        self._logger.warning("egress: skipping invalid timing record: %r", rec)
                        continue
                    resp.stages.add(
                        stage=str(rec.get("operator", rec.get("stage", "unknown"))),
                        duration_ms=dur,
                    )
                entry.response = resp

        stage = stage_dir_for(ctx.output_path, ctx.study_uid)
        try:
            if ctx.failure is not None:
                # Discard only this attempt's staging tree; preserve any previously
                # committed output at ctx.output_path so a failed retry never destroys
                # a prior successful publish.
                discard_stage(stage)
            else:
                publish_study(stage, ctx.output_path)
        except OSError as exc:
            self._logger.error(
                "egress: output publish failed for %s: %s: %s",
                ctx.study_uid,
                type(exc).__name__,
                exc,
            )
            if not entry.timed_out:
                entry.response = None
                entry.error = (
                    grpc.StatusCode.INTERNAL,
                    f"publish_failed: {type(exc).__name__}: {exc}",
                )

        purge_study_scratch(ctx.scratch_path)

        with self._counts_lock:
            received = dict(self._received_counts)
            self._received_counts = {}
        if self._expected_done_counts is not None:
            if self._expected_done_counts == received:
                self._logger.info(
                    "egress: done counts verified uid=%s: received %s (expected %s)",
                    ctx.study_uid,
                    received,
                    self._expected_done_counts,
                )
            else:
                self._logger.warning(
                    "egress: done-count MISMATCH uid=%s: expected %s, received %s (advisory only)",
                    ctx.study_uid,
                    self._expected_done_counts,
                    received,
                )

        study_context_clear()
        STATE.end_study()
        # Release the UID reservation ONLY after all filesystem cleanup completes,
        # so a retry for the same UID cannot race with our scratch/stage purge.
        with self._ingress._lock:
            if self._ingress._entries.get(ctx.study_uid) is entry:
                self._ingress._entries.pop(ctx.study_uid, None)
            self._ingress._pending_uids.discard(ctx.study_uid)
            STATE.set_queue_depth(self._ingress.queue.qsize())
        entry.done_event.set()
        self._logger.info(
            "egress: study %s finalized%s",
            ctx.study_uid,
            "; RPC already timed out" if entry.timed_out else "",
        )
