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

"""Unit tests for ``monai.deploy.serve`` lazy dependency isolation."""

from __future__ import annotations

import importlib.util
from unittest import mock

import pytest


def test_require_serve_dependencies_succeeds_when_present():
    from monai.deploy.serve import require_serve_dependencies

    require_serve_dependencies()


def test_require_serve_dependencies_raises_actionable_error_when_missing():
    from monai.deploy.serve import require_serve_dependencies

    real_find_spec = importlib.util.find_spec

    def _missing_grpc(name, package=None):
        if name == "grpc":
            return None
        return real_find_spec(name, package)

    with mock.patch("importlib.util.find_spec", side_effect=_missing_grpc):
        with pytest.raises(ImportError, match=r"monai-deploy-app-sdk\[serve\]"):
            require_serve_dependencies()


def test_pure_primitives_do_not_pull_ml_frameworks():
    """Pure serve primitive modules must not import torch, cupy, holoscan, or grpc."""
    import ast
    from pathlib import Path

    import monai.deploy.serve as serve_pkg

    serve_dir = Path(serve_pkg.__file__).resolve().parent
    forbidden = {"torch", "cupy", "holoscan", "grpc"}
    for name in ("state.py", "context.py", "release.py", "scratch.py", "publish.py", "admission.py"):
        tree = ast.parse((serve_dir / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{name} imports from {node.module}"
