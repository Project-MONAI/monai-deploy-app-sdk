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

"""Unit tests for ``admission`` and ``conditions`` serve modules."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

from monai.deploy.serve.admission import (
    nvml_device_handle,
    nvml_device_index,
    nvml_memory_info,
    uid_matches_on_disk,
)
from monai.deploy.serve.conditions import ReArmingCountCondition, SchedulingStatusType


def test_uid_matches_on_disk_precedence_and_empty_rejection():
    ds_both = SimpleNamespace(StudyID="SID-1", StudyInstanceUID="1.2.3.4")
    assert uid_matches_on_disk("SID-1", ds_both) == (True, "StudyID")
    assert uid_matches_on_disk("1.2.3.4", ds_both) == (True, "StudyInstanceUID")
    assert uid_matches_on_disk("  SID-1 ", ds_both) == (True, "StudyID")
    assert uid_matches_on_disk("OTHER", ds_both) == (False, None)

    ds_only_uid = SimpleNamespace(StudyID="", StudyInstanceUID="1.2.840.1")
    assert uid_matches_on_disk("1.2.840.1", ds_only_uid) == (True, "StudyInstanceUID")
    assert uid_matches_on_disk("", ds_only_uid) == (False, None)

    ds_missing = SimpleNamespace()
    assert uid_matches_on_disk("ANY", ds_missing) == (False, None)


def test_nvml_device_index_respects_cuda_visible_devices(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert nvml_device_index() == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert nvml_device_index() == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-uuid-abc")
    assert nvml_device_index() == 0


def test_nvml_device_handle_and_memory_info_resolve_uuid(monkeypatch):
    calls = []
    fake_pynvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda u: calls.append(("uuid", u)) or "handle-uuid",
        nvmlDeviceGetHandleByIndex=lambda i: calls.append(("index", i)) or f"handle-{i}",
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(total=100, used=40, free=60),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234-5678")
    assert nvml_device_handle(fake_pynvml) == "handle-uuid"
    assert calls == [("uuid", b"GPU-1234-5678")]

    with mock.patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        assert nvml_memory_info() == (100, 40, 60)

    assert nvml_device_handle(fake_pynvml, device_index=3) == "handle-3"


def test_rearming_count_condition_validation_and_rearm():
    with pytest.raises(ValueError):
        ReArmingCountCondition(None, 0, ["a"])
    with pytest.raises(ValueError):
        ReArmingCountCondition(None, True, ["a"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ReArmingCountCondition(None, 2, ["a", "a"])
    with pytest.raises(ValueError):
        ReArmingCountCondition(None, 3, ["a", "b"])

    try:
        from holoscan.core import Fragment

        fragment = Fragment()
    except ImportError:
        fragment = None

    cond = ReArmingCountCondition(fragment, 2, ["p1", "p2"])
    queues = {"p1": (0, 0), "p2": (0, 0)}

    class _FakeReceiver:
        def __init__(self, front, back):
            self._front = front
            self._back = back

        def size(self):
            return self._front

        def back_size(self):
            return self._back

    cond.receiver = lambda port: _FakeReceiver(*queues[port])  # type: ignore[method-assign]

    # Cycle 1: 0/2 -> WAIT, 1/2 (even with 2 messages on p1) -> WAIT, 2/2 -> READY
    assert cond.check(0)[0] == SchedulingStatusType.WAIT
    queues["p1"] = (1, 1)
    assert cond.check(1)[0] == SchedulingStatusType.WAIT
    queues["p2"] = (0, 1)
    assert cond.check(2)[0] == SchedulingStatusType.READY

    # Drain -> re-arms automatically for cycle 2
    queues["p1"] = (0, 0)
    queues["p2"] = (0, 0)
    assert cond.check(3)[0] == SchedulingStatusType.WAIT
    queues["p1"] = (1, 0)
    queues["p2"] = (1, 0)
    assert cond.check(4)[0] == SchedulingStatusType.READY
