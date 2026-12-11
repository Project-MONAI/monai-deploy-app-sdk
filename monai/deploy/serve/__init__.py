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

"""Optional persistent gRPC stream/serve runtime for MONAI Deploy MAPs.

Install the optional dependencies to enable gRPC serving::

    pip install "monai-deploy-app-sdk[serve]"

Pure-Python lifecycle primitives (:mod:`state`, :mod:`context`, :mod:`release`,
:mod:`scratch`, :mod:`publish`) have no third-party dependencies so health/state
checks and unit tests can import them without GPU frameworks or ``grpcio``.
"""

from __future__ import annotations

import importlib.util
from typing import Tuple

from .admission import (
    nvml_device_handle,
    nvml_device_index,
    nvml_free_vram_bytes,
    nvml_memory_info,
    uid_matches_on_disk,
)
from .conditions import ReArmingCountCondition
from .context import StudyContext, clear, get_current, set_current
from .daemon import run_serve_daemon
from .publish import discard_stage, publish_study, purge_stale_stage, stage_dir_for, sweep_stale_scratch
from .release import GUARD, ReleaseGuard
from .scratch import (
    ScratchError,
    check_free_space,
    create_study_scratch,
    purge_orphan_scratch_roots,
    purge_study_scratch,
    scratch_dir_for,
    scratch_root,
    study_slug,
)
from .state import BUSY, IDLE, INITIALIZING, STATE, DaemonState
from .writers import ServeWriterMixin

__all__ = [
    "BUSY",
    "DaemonState",
    "GUARD",
    "IDLE",
    "INITIALIZING",
    "ReArmingCountCondition",
    "ReleaseGuard",
    "STATE",
    "ScratchError",
    "ServeWriterMixin",
    "StudyContext",
    "check_free_space",
    "clear",
    "create_study_scratch",
    "discard_stage",
    "get_current",
    "nvml_device_handle",
    "nvml_device_index",
    "nvml_free_vram_bytes",
    "nvml_memory_info",
    "publish_study",
    "purge_orphan_scratch_roots",
    "purge_stale_stage",
    "purge_study_scratch",
    "require_serve_dependencies",
    "run_serve_daemon",
    "scratch_dir_for",
    "scratch_root",
    "set_current",
    "stage_dir_for",
    "study_slug",
    "sweep_stale_scratch",
    "uid_matches_on_disk",
]

_SERVE_REQUIRED_PACKAGES: Tuple[Tuple[str, str], ...] = (
    ("grpc", "grpcio"),
    ("google.protobuf", "protobuf"),
)


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def require_serve_dependencies() -> None:
    """Verify optional ``[serve]`` runtime dependencies are installed.

    Raises:
        ImportError: if ``grpcio`` or ``protobuf`` is not importable, with
            an actionable ``pip install`` hint.
    """
    missing = [pkg for mod, pkg in _SERVE_REQUIRED_PACKAGES if not _module_available(mod)]
    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            f"monai.deploy.serve requires optional dependencies ({joined}). "
            'Install them with: pip install "monai-deploy-app-sdk[serve]"'
        )
