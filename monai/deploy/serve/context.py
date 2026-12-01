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

"""Serve-mode single-slot current-study registry.

Holoscan's ``NetworkContext`` does not expose arbitrary user dict keys, so
per-study state lives in this module's locked single slot.

This is safe because the Ingress admits exactly one study at a time (a serial
admitter blocks on the study's completion event until Egress finalizes it).
Setting a slot that is already occupied raises ``RuntimeError`` rather than
silently overwriting another study's context.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Set, Tuple

__all__ = [
    "StudyContext",
    "set_current",
    "get_current",
    "clear",
    "reset_for_tests",
]


@dataclass
class StudyContext:
    """Per-study state for the serve pipeline (one live instance at a time).

    Attributes:
        study_uid: Validated DICOM StudyID or StudyInstanceUID.
        input_path: Canonicalized input folder containing DICOM instances.
        output_path: Canonicalized output folder where published results land.
        t_start: ``time.monotonic()`` at admission — the ``latency_ms`` origin.
        failure: ``(stage, detail)`` of the first failure seen; ``None`` while
            healthy. First failure wins: later stages may not overwrite it.
        serve_seen_stages: Distinct writer stages Egress has counted for this
            study. Lives on the per-RPC context so reusing the same StudyID
            across studies never leaves stale finalize state behind.
        scratch_path: Per-study scratch directory created at admission and
            purged on every exit path, or ``None`` if rejected before creation.
    """

    study_uid: str
    input_path: Path
    output_path: Path
    t_start: float = field(default_factory=time.monotonic)
    failure: Optional[Tuple[str, str]] = None
    serve_seen_stages: Set[str] = field(default_factory=set)
    scratch_path: Optional[Path] = None

    def record_failure(self, stage: str, detail: str) -> None:
        """Record the first failure only (first-failure-wins)."""
        if self.failure is None:
            self.failure = (stage, detail)


_SLOT_LOCK = threading.Lock()
_CURRENT: Optional[StudyContext] = None


def set_current(ctx: StudyContext) -> None:
    """Install ``ctx`` as the in-flight study.

    Raises:
        RuntimeError: if another study already occupies the slot.
    """
    global _CURRENT
    with _SLOT_LOCK:
        if _CURRENT is not None:
            raise RuntimeError(f"study slot occupied by {_CURRENT.study_uid!r}; refusing {ctx.study_uid!r}")
        _CURRENT = ctx


def get_current() -> Optional[StudyContext]:
    """Return the in-flight study context, or ``None`` when idle."""
    with _SLOT_LOCK:
        return _CURRENT


def clear() -> None:
    """Release the slot (idempotent: clearing an empty slot is a no-op)."""
    global _CURRENT
    with _SLOT_LOCK:
        _CURRENT = None


def reset_for_tests() -> None:
    """Clear the slot. Intended for unit tests only."""
    clear()
