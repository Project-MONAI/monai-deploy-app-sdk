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

"""Unit tests for ``scratch`` and ``publish`` filesystem safety primitives."""

from __future__ import annotations

import os
import stat
from unittest import mock

import pytest

from monai.deploy.serve.publish import (
    discard_stage,
    publish_study,
    purge_stale_stage,
    stage_dir_for,
    sweep_stale_scratch,
)
from monai.deploy.serve.scratch import (
    _DEFAULT_PREFIX,
    ScratchError,
    check_free_space,
    create_study_scratch,
    purge_orphan_scratch_roots,
    purge_study_scratch,
    scratch_dir_for,
    study_slug,
)


def test_study_slug_sanitizes_traversal_and_disambiguates():
    s1 = study_slug("../../etc/passwd")
    s2 = study_slug(".. .. etc passwd")
    assert "/" not in s1
    assert ".." not in s1
    assert s1 != s2
    assert len(s1) <= 48 + 1 + 10


def test_scratch_create_permissions_and_purge(tmp_path, monkeypatch):
    root = tmp_path / "scratch_root"
    monkeypatch.setenv("MAP_SCRATCH_ROOT", str(root))
    monkeypatch.setenv("MAP_SCRATCH_REQUIRED_MB", "1")

    d, _ = create_study_scratch("CT 001")
    assert d.is_dir()
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE(d.stat().st_mode) == 0o700

    # Re-creating purges stale directory cleanly
    marker = d / "stale.tmp"
    marker.write_text("old")
    d2, _ = create_study_scratch("CT 001")
    assert d2 == d
    assert not marker.exists()

    purge_study_scratch(d2)
    assert not d2.exists()
    purge_study_scratch(None)  # idempotent


def test_scratch_rejects_bad_uid_and_low_space(tmp_path, monkeypatch):
    monkeypatch.setenv("MAP_SCRATCH_ROOT", str(tmp_path))
    with pytest.raises(ScratchError):
        scratch_dir_for("")
    with pytest.raises(ScratchError):
        scratch_dir_for("x" * 129)

    monkeypatch.setenv("MAP_SCRATCH_REQUIRED_MB", "999999999")
    ok, detail = check_free_space(tmp_path, 999999999)
    assert ok is False
    assert "insufficient scratch space" in detail
    with pytest.raises(ScratchError, match="insufficient scratch space"):
        create_study_scratch("S1")


def test_purge_orphan_scratch_roots(tmp_path):
    old_root = tmp_path / f"{_DEFAULT_PREFIX}old123"
    (old_root / "study_abc").mkdir(parents=True)
    # Backdate mtime by 2 hours
    old_ts = os.path.getmtime(old_root) - 7200
    os.utime(old_root, (old_ts, old_ts))

    fresh_root = tmp_path / f"{_DEFAULT_PREFIX}fresh456"
    (fresh_root / "study_def").mkdir(parents=True)

    removed = purge_orphan_scratch_roots(base=tmp_path, older_than_s=3600.0)
    assert removed == 1
    assert not old_root.exists()
    assert fresh_root.exists()


def test_publish_atomic_swap_replace_and_symlink_rejection(tmp_path):
    final = tmp_path / "study_out"
    stage1 = stage_dir_for(final, "S-1")
    (stage1 / "SEG").mkdir(parents=True)
    (stage1 / "SEG" / "seg.dcm").write_bytes(b"v1")

    publish_study(stage1, final)
    assert not stage1.exists()
    assert (final / "SEG" / "seg.dcm").read_bytes() == b"v1"

    # Re-submit replaces atomically without leaving .prev- behind
    stage2 = stage_dir_for(final, "S-1")
    (stage2 / "SEG").mkdir(parents=True)
    (stage2 / "SEG" / "seg.dcm").write_bytes(b"v2")
    publish_study(stage2, final)
    assert (final / "SEG" / "seg.dcm").read_bytes() == b"v2"
    assert not list(tmp_path.glob("study_out.prev-*"))

    # Symlink final path must be rejected
    bad_final = tmp_path / "symlink_out"
    bad_final.symlink_to(final)
    bad_stage = stage_dir_for(bad_final, "S-2")
    bad_stage.mkdir()
    with pytest.raises(OSError, match="not a directory"):
        publish_study(bad_stage, bad_final)


def test_publish_rollback_on_rename_failure(tmp_path):
    final = tmp_path / "study_rb"
    (final / "SEG").mkdir(parents=True)
    (final / "SEG" / "old.dcm").write_bytes(b"keep-me")

    stage = stage_dir_for(final, "S-rb")
    stage.mkdir()

    real_rename = os.rename
    calls = {"n": 0}

    def _fail_second_rename(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated rename failure")
        return real_rename(src, dst)

    with mock.patch("os.rename", side_effect=_fail_second_rename):
        with pytest.raises(OSError, match="simulated rename failure"):
            publish_study(stage, final)

    # Original final tree must be restored
    assert (final / "SEG" / "old.dcm").read_bytes() == b"keep-me"


def test_purge_stale_stage_discard_and_sweep(tmp_path, monkeypatch):
    final = tmp_path / "out"
    stage = stage_dir_for(final, "S-stale")
    stage.mkdir()
    prev = final.with_name(final.name + ".prev-" + study_slug("S-stale"))
    prev.mkdir()
    assert purge_stale_stage(final, "S-stale") is True
    assert not stage.exists()
    assert not prev.exists()
    assert purge_stale_stage(final, "S-stale") is False

    stage.mkdir()
    discard_stage(stage)
    assert not stage.exists()

    # sweep_stale_scratch removes study_<slug> dirs under MAP_SCRATCH_ROOT
    sroot = tmp_path / "sroot"
    sroot.mkdir()
    monkeypatch.setenv("MAP_SCRATCH_ROOT", str(sroot))
    stale_study = sroot / f"study_{study_slug('S-crash')}"
    stale_study.mkdir()
    keep_other = sroot / "unrelated_dir"
    keep_other.mkdir()
    with mock.patch("monai.deploy.serve.publish.purge_orphan_scratch_roots", return_value=0):
        purged = sweep_stale_scratch()
    assert purged == 1
    assert not stale_study.exists()
    assert keep_other.exists()


def test_purge_stale_stage_restores_prev_when_final_missing(tmp_path):
    final = tmp_path / "out_restore"
    prev = final.with_name(final.name + ".prev-" + study_slug("S-restore"))
    (prev / "SEG").mkdir(parents=True)
    (prev / "SEG" / "seg.dcm").write_bytes(b"committed")

    assert purge_stale_stage(final, "S-restore") is True
    assert not prev.exists()
    assert (final / "SEG" / "seg.dcm").read_bytes() == b"committed"
