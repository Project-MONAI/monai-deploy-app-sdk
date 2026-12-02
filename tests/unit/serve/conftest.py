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

"""Pytest fixtures for ``tests/unit/serve`` allowing headless execution without Holoscan."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_serve_importable_without_holoscan() -> None:
    """Stub ``monai`` / ``monai.deploy`` package shells if full SDK deps are absent.

    ``monai/deploy/__init__.py`` eagerly imports ``holoscan`` and ``tritonclient``.
    When running pure-Python serve unit tests in a lightweight environment where
    either is absent, register namespace-like package stubs so
    ``monai.deploy.serve.*`` loads directly from the repository tree.
    """
    if importlib.util.find_spec("holoscan") is not None and importlib.util.find_spec("tritonclient") is not None:
        return
    if "monai" not in sys.modules:
        monai_pkg = types.ModuleType("monai")
        monai_pkg.__path__ = [str(_REPO_ROOT / "monai")]
        sys.modules["monai"] = monai_pkg
    if "monai.deploy" not in sys.modules:
        deploy_pkg = types.ModuleType("monai.deploy")
        deploy_pkg.__path__ = [str(_REPO_ROOT / "monai" / "deploy")]
        sys.modules["monai.deploy"] = deploy_pkg
        sys.modules["monai"].deploy = deploy_pkg  # type: ignore[attr-defined]


_ensure_serve_importable_without_holoscan()
