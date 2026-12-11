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

"""Serve-mode admission helpers: DICOM UID matching and optional NVML telemetry.

Pure-Python / stdlib-only at import time (``pynvml`` is imported lazily inside
:func:`nvml_free_vram_bytes` so CPU-only and health-check paths remain ML-free).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, Tuple

__all__ = [
    "uid_matches_on_disk",
    "nvml_device_index",
    "nvml_device_handle",
    "nvml_memory_info",
    "nvml_free_vram_bytes",
]

_LOG = logging.getLogger(__name__)


def uid_matches_on_disk(study_uid: str, ds: Any) -> Tuple[bool, Optional[str]]:
    """Return ``(True, matched_field)`` if ``ds`` matches ``study_uid``.

    Rule (first match wins, ``StudyID`` takes precedence):
    1. Non-empty stripped ``StudyID`` == stripped ``study_uid`` -> ``(True, "StudyID")``.
    2. Non-empty stripped ``StudyInstanceUID`` == stripped ``study_uid`` ->
       ``(True, "StudyInstanceUID")``.
    3. Otherwise ``(False, None)``. Empty fields never match.

    Args:
        study_uid: Caller-requested study identifier.
        ds: A pydicom Dataset (or duck-typed object with ``StudyID`` /
            ``StudyInstanceUID`` attributes). Missing attributes are treated as empty.
    """
    uid = str(study_uid).strip()
    if not uid:
        return (False, None)

    study_id = str(getattr(ds, "StudyID", "") or "").strip()
    if study_id and study_id == uid:
        return (True, "StudyID")

    study_instance_uid = str(getattr(ds, "StudyInstanceUID", "") or "").strip()
    if study_instance_uid and study_instance_uid == uid:
        return (True, "StudyInstanceUID")

    return (False, None)


def nvml_device_index() -> int:
    """Resolve the physical NVML device index respecting ``CUDA_VISIBLE_DEVICES``.

    NVML indices are physical and ignore ``CUDA_VISIBLE_DEVICES``; when the
    env var lists a numeric GPU index first (e.g. ``"1"`` or ``"2,3"``),
    return that index, else ``0``.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        first = raw.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


def nvml_device_handle(pynvml_mod: Any, device_index: Optional[int] = None) -> Any:
    """Resolve the NVML device handle for the active inference GPU.

    When ``device_index`` is explicitly provided, uses that numeric NVML index.
    Otherwise respects ``CUDA_VISIBLE_DEVICES``, resolving ``GPU-...`` / ``MIG-...``
    UUIDs via ``nvmlDeviceGetHandleByUUID`` and numeric ordinals via
    ``nvmlDeviceGetHandleByIndex``.
    """
    if device_index is not None:
        return pynvml_mod.nvmlDeviceGetHandleByIndex(int(device_index))
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    first = raw.split(",")[0].strip() if raw else ""
    if first.startswith(("GPU-", "MIG-")):
        return pynvml_mod.nvmlDeviceGetHandleByUUID(first.encode("utf-8"))
    return pynvml_mod.nvmlDeviceGetHandleByIndex(nvml_device_index())


def nvml_memory_info(device_index: Optional[int] = None) -> Optional[Tuple[int, int, int]]:
    """Return ``(total_bytes, used_bytes, free_bytes)`` via NVML, or ``None`` if unavailable.

    Uses ``pynvml`` without creating a CUDA context, and resolves ``CUDA_VISIBLE_DEVICES``
    UUIDs via :func:`nvml_device_handle` so startup and per-request checks target the same GPU.
    """
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = nvml_device_handle(pynvml, device_index=device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return int(info.total), int(info.used), int(info.free)
    except Exception as exc:  # noqa: BLE001 - graceful degrade when NVML absent
        _LOG.debug("nvml_memory_info unavailable: %s", exc)
        return None


def nvml_free_vram_bytes(device_index: Optional[int] = None) -> Optional[int]:
    """Return free GPU VRAM in bytes via NVML, or ``None`` if unavailable.

    Uses ``pynvml`` without creating a CUDA context, so gRPC handler threads
    remain ML-framework-free. When ``device_index`` is omitted and
    ``CUDA_VISIBLE_DEVICES`` specifies a GPU UUID (``GPU-...`` / ``MIG-...``),
    resolves the handle by UUID so telemetry targets the actual inference GPU.
    """
    mem = nvml_memory_info(device_index=device_index)
    return mem[2] if mem is not None else None
