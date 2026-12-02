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

"""Unit tests for ``state``, ``context``, and ``release`` serve primitives."""

from __future__ import annotations

from pathlib import Path

import pytest

from monai.deploy.serve.context import StudyContext, clear, get_current, reset_for_tests, set_current
from monai.deploy.serve.release import ReleaseGuard
from monai.deploy.serve.state import BUSY, IDLE, INITIALIZING, DaemonState


def test_daemon_state_lifecycle_and_reset():
    st = DaemonState()
    assert st.snapshot() == {
        "status": INITIALIZING,
        "in_flight_study_uid": None,
        "queue_depth": 0,
        "queue_capacity": 4,
    }
    with pytest.raises(RuntimeError):
        st.begin_study("S1")

    st.mark_ready()
    assert st.snapshot()["status"] == IDLE

    with pytest.raises(RuntimeError):
        st.mark_ready()

    st.set_queue_capacity(8)
    st.set_queue_depth(2)
    st.begin_study("S1")
    snap = st.snapshot()
    assert snap["status"] == BUSY
    assert snap["in_flight_study_uid"] == "S1"
    assert snap["queue_depth"] == 2
    assert snap["queue_capacity"] == 8

    with pytest.raises(RuntimeError):
        st.begin_study("S2")

    st.end_study()
    assert st.snapshot()["status"] == IDLE
    assert st.snapshot()["in_flight_study_uid"] is None

    with pytest.raises(RuntimeError):
        st.end_study()

    # Recovery reset returns to INITIALIZING so mark_ready succeeds again
    st.begin_study("S-crash")
    st.reset()
    assert st.snapshot()["status"] == INITIALIZING
    assert st.snapshot()["in_flight_study_uid"] is None
    assert st.snapshot()["queue_depth"] == 0
    st.mark_ready()
    assert st.snapshot()["status"] == IDLE


def test_study_context_single_slot_and_first_failure_wins():
    reset_for_tests()
    try:
        assert get_current() is None
        ctx1 = StudyContext(study_uid="S1", input_path=Path("/in/1"), output_path=Path("/out/1"))
        ctx1.record_failure("preprocess", "oom")
        ctx1.record_failure("write_seg", "downstream")
        assert ctx1.failure == ("preprocess", "oom")

        set_current(ctx1)
        assert get_current() is ctx1

        ctx2 = StudyContext(study_uid="S2", input_path=Path("/in/2"), output_path=Path("/out/2"))
        with pytest.raises(RuntimeError, match="study slot occupied"):
            set_current(ctx2)

        clear()
        clear()  # idempotent
        assert get_current() is None
        set_current(ctx2)
        assert get_current() is ctx2
    finally:
        reset_for_tests()


def test_release_guard_set_once_and_forget():
    woken = []
    guard = ReleaseGuard(transport=lambda cond: woken.append(cond))
    entry = object()

    assert guard.release(entry, "cond-1") is True
    assert guard.release(entry, "cond-1") is False
    assert woken == ["cond-1"]
    assert guard.releases == 1
    assert guard.noops == 1

    guard.forget(entry)
    assert guard.release(entry, "cond-2") is True
    assert woken == ["cond-1", "cond-2"]
    assert guard.releases == 2
