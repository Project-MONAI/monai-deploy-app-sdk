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

"""Serve-mode per-study scratch directory lifecycle.

Every admitted study receives a private scratch directory
``<MAP_SCRATCH_ROOT>/study_<slug>`` (default root: a private ``0700`` tempdir
under the system temp area), created at admission (after validation, before
enqueue) and purged on every exit path.

Environment overrides (read at call time, not import time):

* ``MAP_SCRATCH_ROOT``: optional stable root path (e.g. a dedicated tmpfs
  directory such as ``/dev/shm/monai-serve``).
* ``MAP_SCRATCH_REQUIRED_MB``: minimum free space in MiB required before
  admission (default ``512``).

Pure stdlib — no ML/GPU-framework or gRPC imports.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

__all__ = [
    "ScratchError",
    "study_slug",
    "scratch_root",
    "scratch_dir_for",
    "check_free_space",
    "create_study_scratch",
    "purge_study_scratch",
    "purge_orphan_scratch_roots",
]

_LOG = logging.getLogger(__name__)

# Sanitize StudyID / StudyInstanceUID into a filesystem-safe token plus a
# 10-hex sha256 digest so two distinct UIDs never collide and the derived
# path can never escape its parent directory.
_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9.+-]+")

# Default-mode root prefix (must match the tempfile prefix in scratch_root).
_DEFAULT_PREFIX = "monai-serve-scratch-"

# Age threshold for reclaiming abandoned per-process tempdirs left by a
# SIGKILL'd daemon. One hour exceeds typical study deadlines while bounding
# crash-residue lifetime.
_ORPHAN_AGE_S = 3600.0

_DEFAULT_ROOT: Optional[tempfile.TemporaryDirectory] = None
_ROOT_LOCK = threading.Lock()


class ScratchError(Exception):
    """Scratch precondition failed (invalid UID, free-space shortfall, or mkdir failure)."""


def study_slug(uid: str) -> str:
    """Return a filesystem-safe, stable per-study path token derived from ``uid``.

    Replaces characters outside ``[A-Za-z0-9.+-]`` with ``-``, caps the base
    at 48 chars, and appends ``-<sha256(uid)[:10]>``.
    """
    base = _SLUG_UNSAFE.sub("-", uid.strip()).strip("-.") or "study"
    digest = hashlib.sha256(uid.encode("utf-8", "replace")).hexdigest()[:10]
    return f"{base[:48]}-{digest}"


def scratch_root() -> Path:
    """Resolve the scratch root, guaranteeing it is a private ``0700`` directory.

    Uses ``MAP_SCRATCH_ROOT`` when set; otherwise creates a unique, private
    mode-``0700`` tempdir once per process via :class:`tempfile.TemporaryDirectory`.
    """
    global _DEFAULT_ROOT
    env = os.environ.get("MAP_SCRATCH_ROOT")
    if env:
        root = Path(env)
        if not root.is_dir():
            root.mkdir(parents=True, mode=0o700)
            os.chmod(root, 0o700)
        return root
    with _ROOT_LOCK:
        if _DEFAULT_ROOT is None:
            _DEFAULT_ROOT = tempfile.TemporaryDirectory(prefix=_DEFAULT_PREFIX)
        return Path(_DEFAULT_ROOT.name)


def _required_mb() -> int:
    return int(os.environ.get("MAP_SCRATCH_REQUIRED_MB", "512"))


def _is_abandoned_orphan_root(
    p: Path, *, self_root_name: Optional[str], me: int, now: float, older_than_s: float
) -> bool:
    if not p.name.startswith(_DEFAULT_PREFIX) or p.name == self_root_name:
        return False
    try:
        st = p.stat()
    except OSError:
        return False
    if st.st_uid != me or p.is_symlink() or not p.is_dir() or (now - st.st_mtime <= older_than_s):
        return False
    try:
        return any(c.is_dir() and c.name.startswith("study_") for c in p.iterdir())
    except OSError:
        return False


def purge_orphan_scratch_roots(base: Optional[Path] = None, older_than_s: float = _ORPHAN_AGE_S) -> int:
    """Remove abandoned default-mode scratch roots left by hard-killed processes.

    Scans ``base`` (default: system temp dir) for same-user
    ``monai-serve-scratch-*`` directories older than ``older_than_s`` that
    still contain a ``study_*`` child, and removes them. The current process's
    own default root is always excluded.

    Returns:
        Number of abandoned scratch roots removed.
    """
    base_dir = Path(base) if base is not None else Path(tempfile.gettempdir())
    try:
        entries = list(base_dir.iterdir())
    except OSError:
        return 0
    now = time.time()
    me = os.getuid()
    self_root_name = Path(_DEFAULT_ROOT.name).name if _DEFAULT_ROOT is not None else None
    purged = 0
    for p in entries:
        if _is_abandoned_orphan_root(p, self_root_name=self_root_name, me=me, now=now, older_than_s=older_than_s):
            shutil.rmtree(p, ignore_errors=True)
            purged += 1
    return purged


def scratch_dir_for(uid: str) -> Path:
    """Return the per-study scratch path ``<root>/study_<slug>``."""
    if not uid or len(uid) > 128:
        raise ScratchError(f"invalid study uid (empty or >128 chars): {uid!r}")
    return scratch_root() / f"study_{study_slug(uid)}"


def check_free_space(root: str | Path, required_mb: int) -> Tuple[bool, str]:
    """Check whether ``root`` has at least ``required_mb`` MiB free."""
    free = shutil.disk_usage(Path(root)).free
    need_bytes = required_mb * 1024**2
    free_mb = round(free / 1024**2)
    if free >= need_bytes:
        return True, f"scratch free space OK: have {free_mb} MB, need {required_mb} MB"
    return False, f"insufficient scratch space: need {required_mb} MB, have {free_mb} MB"


def create_study_scratch(uid: str) -> Tuple[Path, None]:
    """Create the per-study ``0700`` scratch directory and return ``(path, None)``.

    Order of operations:
    1. Free-space check (raises :class:`ScratchError` on shortfall).
    2. Purge any stale ``study_<slug>`` directory left by a prior crash.
    3. ``mkdir(parents=False, exist_ok=False, mode=0o700)`` + ``chmod(0o700)``.
    """
    root = scratch_root()
    required_mb = _required_mb()
    ok, detail = check_free_space(root, required_mb)
    if not ok:
        raise ScratchError(detail)
    d = scratch_dir_for(uid)
    if d.exists():
        _LOG.warning("scratch: purging stale dir %s (prior run crashed) before re-create", d)
        shutil.rmtree(d, ignore_errors=True)
    try:
        d.mkdir(parents=False, exist_ok=False, mode=0o700)
    except OSError as exc:
        raise ScratchError(f"scratch mkdir failed: {d}: {type(exc).__name__}: {exc}") from exc
    os.chmod(d, 0o700)
    return d, None


def purge_study_scratch(path: str | Path | None) -> None:
    """Idempotently remove a study's scratch directory (safe on ``None`` or absent)."""
    if path is None:
        return
    p = Path(path)
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
    _LOG.info("scratch: purged %s", p)
