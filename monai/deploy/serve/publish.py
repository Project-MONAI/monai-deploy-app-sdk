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

"""Serve-mode atomic output publish and stale-state purge.

The final output path is written only by :func:`publish_study`; mid-pipeline
writers emit into a same-filesystem sibling staging directory
``<output_path>.tmp-<slug>``. On success, :func:`publish_study` swaps the whole
tree into place with POSIX-atomic ``os.rename`` (rolling back any moved-aside
previous tree on error and rejecting symlinks).

Pure stdlib — no ML/GPU-framework or gRPC imports.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
from pathlib import Path

from .scratch import purge_orphan_scratch_roots, scratch_root, study_slug

__all__ = [
    "stage_dir_for",
    "sweep_stale_scratch",
    "purge_stale_stage",
    "publish_study",
    "discard_stage",
]

_LOG = logging.getLogger(__name__)
_PUBLISH_LOCK = threading.Lock()

# Matches study_slug's scheme: sanitized base (1..48 chars) + '-' + 10-hex digest.
_STUDY_DIR_RE = re.compile(r"^study_[A-Za-z0-9.+-]{1,48}-[0-9a-f]{10}$")


def stage_dir_for(output_path: Path, study_uid: str) -> Path:
    """Return the per-study staging dir ``<output_path>.tmp-<slug>``.

    Being a sibling of ``output_path`` guarantees same-filesystem placement so
    ``os.rename`` is POSIX-atomic.
    """
    output_path = Path(output_path)
    return output_path.with_name(output_path.name + ".tmp-" + study_slug(study_uid))


def sweep_stale_scratch() -> int:
    """Daemon-startup purge of ``<scratch_root>/study_*`` and abandoned default roots.

    Returns:
        Total number of stale study directories and abandoned roots purged.
    """
    orphaned = purge_orphan_scratch_roots()
    root = scratch_root()
    purged = 0
    if root.exists():
        for p in sorted(root.iterdir()):
            if p.is_dir() and not p.is_symlink() and _STUDY_DIR_RE.match(p.name):
                shutil.rmtree(p, ignore_errors=True)
                purged += 1
    _LOG.info(
        "lifecycle: startup scratch sweep purged=%d orphan_roots=%d (root=%s)",
        purged,
        orphaned,
        root,
    )
    return purged + orphaned


def purge_stale_stage(output_path: Path, study_uid: str) -> bool:
    """Admission-time cleanup of leftover ``.tmp-<slug>`` / ``.prev-<slug>`` dirs.

    * Incomplete ``.tmp-<slug>`` staging trees are always discarded.
    * A leftover ``.prev-<slug>`` backup (created if a previous process died
      mid-swap after moving ``output_path`` aside) is **restored** to
      ``output_path`` when ``output_path`` is missing, preserving the last
      committed output; if ``output_path`` already exists, ``.prev-<slug>`` is
      removed.

    Returns:
        ``True`` if any stale path was restored or removed.
    """
    output_path = Path(output_path)
    slug = study_slug(study_uid)
    changed = False

    with _PUBLISH_LOCK:
        stage = stage_dir_for(output_path, study_uid)
        if stage.is_symlink():
            _LOG.warning("serve_publish: stale stage is a symlink, removing link only: %s", stage)
            stage.unlink()
            changed = True
        elif stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
            _LOG.warning("serve_publish: purged stale stage %s (prior run killed)", stage)
            changed = True

        prev = output_path.with_name(output_path.name + ".prev-" + slug)
        if prev.is_symlink():
            _LOG.warning("serve_publish: stale backup is a symlink, removing link only: %s", prev)
            prev.unlink()
            changed = True
        elif prev.exists():
            if not output_path.exists() and not output_path.is_symlink():
                os.rename(str(prev), str(output_path))
                _LOG.warning("serve_publish: restored committed backup %s -> %s", prev, output_path)
            else:
                shutil.rmtree(prev, ignore_errors=True)
                _LOG.warning("serve_publish: purged stale backup %s (final already exists)", prev)
            changed = True

    return changed


def publish_study(stage: Path, final: Path) -> None:
    """Atomically publish ``stage`` to ``final`` via whole-tree ``os.rename``.

    If ``final`` already exists (idempotent re-submit), it is moved aside to
    ``<final>.prev-<slug>``, ``stage`` is renamed to ``final``, and the old
    tree is removed. On swap error, ``prev`` is restored before re-raising.

    Raises:
        OSError: if ``stage`` is missing, does not match ``<final>.tmp-*``,
            or ``final`` is a symlink / non-directory.
    """
    stage = Path(stage)
    final = Path(final)
    if not stage.is_dir() or stage.is_symlink():
        raise OSError(f"publish_study: stage dir missing or symlink: {stage}")
    prefix = final.name + ".tmp-"
    if not stage.name.startswith(prefix):
        raise OSError(f"publish_study: stage {stage.name!r} does not match final {final.name!r}")
    prev = final.with_name(final.name + ".prev-" + stage.name[len(prefix) :])
    final.parent.mkdir(parents=True, exist_ok=True)
    with _PUBLISH_LOCK:
        if final.is_symlink() or (final.exists() and not final.is_dir()):
            raise OSError(f"publish_study: final path exists and is not a directory: {final}")
        if final.exists():
            os.rename(str(final), str(prev))
        try:
            os.rename(str(stage), str(final))
        except OSError:
            if prev.exists():
                os.rename(str(prev), str(final))
            raise
        if prev.exists():
            shutil.rmtree(prev, ignore_errors=True)
    _LOG.info("serve_publish: published %s -> %s (whole-tree swap)", stage, final)


def discard_stage(stage: Path) -> None:
    """Failure path: remove the staging directory without touching the final path."""
    stage = Path(stage)
    if stage.is_symlink():
        stage.unlink()
        _LOG.warning("serve_publish: unlinked symlink stage %s", stage)
    elif stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
        _LOG.info("serve_publish: discarded stage dir %s (study failed)", stage)
