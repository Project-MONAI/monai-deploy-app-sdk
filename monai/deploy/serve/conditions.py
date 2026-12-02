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

"""Serve-mode Holoscan scheduling conditions.

``ReArmingCountCondition`` solves the one-shot ``CountCondition`` latch in
long-lived serve graphs: a native ``CountCondition(1)`` fires once for the
graph's lifetime and then backpressures upstream, stalling study 2+.

This condition counts DISTINCT input ports with pending messages, returns
``READY`` when the count reaches ``count``, and re-arms automatically once the
operator's ``compute()`` drains the ports (drain-based stateless reset).
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

try:
    from holoscan.core import Condition as _HoloscanCondition
    from holoscan.core import SchedulingStatusType
except ImportError:  # pragma: no cover - CPU-only test environments without Holoscan
    _HoloscanCondition = object  # type: ignore[misc, assignment]

    class SchedulingStatusType:  # type: ignore[no-redef]
        READY = "READY"
        WAIT = "WAIT"


__all__ = ["ReArmingCountCondition"]


class ReArmingCountCondition(_HoloscanCondition):  # type: ignore[valid-type, misc]
    """A re-arming N-input-port condition for multi-task fan-in serve operators.

    Counts distinct input ports that currently have pending messages; returns
    ``READY`` when at least ``count`` distinct ports are pending; re-arms
    automatically after ``compute()`` drains those ports.

    Args:
        fragment: Owning Holoscan ``Fragment`` or ``Application``.
        count: Number of distinct input ports with pending messages required
            to fire (must satisfy ``1 <= count <= len(input_ports)``). When
            ``count < len(input_ports)``, callers must disable Holoscan's
            default per-port ``MessageAvailableCondition`` (e.g., via
            ``spec.input(port).condition(ConditionType.NONE)``) so unpopulated
            ports do not block scheduling.
        input_ports: Distinct input port names matching ``spec.input(...)``.
        name: Optional component name.
    """

    def __init__(
        self,
        fragment: Any,
        count: int,
        input_ports: Sequence[str],
        name: str = "rearm_count_condition",
    ) -> None:
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"count must be a positive int, got {count!r}")
        ports = [str(p) for p in input_ports]
        if len(ports) != len(set(ports)):
            raise ValueError(f"input_ports must be distinct, got {ports!r}")
        if count > len(ports):
            raise ValueError(f"count ({count}) cannot exceed the number of input ports ({len(ports)}: {ports!r})")
        self._count = count
        self._input_ports = ports
        if _HoloscanCondition is not object:
            super().__init__(fragment, name=name)  # pytype: disable=wrong-arg-count

    def _pending(self, port: str) -> int:
        """Return pending message count (front + back buffers) on ``port``."""
        try:
            receiver = self.receiver(port)
            if receiver is None:
                return 0
            front = receiver.size() if callable(receiver.size) else receiver.size
            back = receiver.back_size() if callable(receiver.back_size) else receiver.back_size
            return int(front or 0) + int(back or 0)
        except Exception:  # noqa: BLE001 - never crash scheduler on bookkeeping
            return 0

    def update_state(self, timestamp: Any) -> None:
        """No-op: state is derived from the C++ receivers on every check."""

    def check(self, timestamp: Any) -> Tuple[Any, None]:
        """Return ``READY`` when at least ``count`` distinct input ports are pending."""
        distinct = sum(1 for p in self._input_ports if self._pending(p) > 0)
        if distinct >= self._count:
            return SchedulingStatusType.READY, None
        return SchedulingStatusType.WAIT, None

    def on_execute(self, timestamp: Any) -> None:
        """No-op: re-arm is drain-based when ``compute()`` consumes each port."""
