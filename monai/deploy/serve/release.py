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

"""Serve-mode condition-release discipline.

Every ``event_state`` / ``notify_scheduler`` touch in serve mode goes through
:meth:`ReleaseGuard.release`. Set-once per study entry: a second release for
the same entry is a logged NO-OP (guards against double execution). The wake
transport is an injected callable so this module itself contains no raw
Holoscan condition calls.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional, Set

logger = logging.getLogger(__name__)

__all__ = ["ReleaseGuard", "GUARD"]


class ReleaseGuard:
    """Set-once guard around a condition-wake transport.

    Args:
        transport: Callable ``(condition) -> None`` that transitions the
            condition to ``EVENT_DONE`` and notifies the scheduler.
    """

    def __init__(self, transport: Callable[[Any], None]) -> None:
        self._transport = transport
        self._lock = threading.Lock()
        self._released: Set[int] = set()
        self.releases: int = 0
        self.noops: int = 0

    def release(self, entry: Any, condition: Any) -> bool:
        """Release ``entry``'s condition at most once.

        Returns:
            ``True`` when the transport fired, ``False`` (logged NO-OP) when
            ``entry`` was already released.
        """
        with self._lock:
            key = id(entry)
            if key in self._released:
                self.noops += 1
                logger.warning("release guard: duplicate release for entry %s — NO-OP", key)
                return False
            self._released.add(key)
            self.releases += 1
        self._transport(condition)
        return True

    def forget(self, entry: Any) -> None:
        """Clear ``entry``'s set-once slot after the study finishes."""
        with self._lock:
            self._released.discard(id(entry))


# Module-level singleton populated by GrpcIngressOperator at startup.
GUARD: Optional[ReleaseGuard] = None
