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

"""Serve-mode runner: ``python -m my_app serve``.

Delegates persistent gRPC daemon lifecycle and bounded crash recovery to
:func:`monai.deploy.serve.run_serve_daemon`.
"""

try:  # package-style (my_app.*)
    from my_app.app import CCHMCNNUnetFastApp
except ImportError:  # flat import (my_app dir on sys.path)
    from app import CCHMCNNUnetFastApp

from monai.deploy.serve import run_serve_daemon


def _build_serve_app() -> CCHMCNNUnetFastApp:
    app = CCHMCNNUnetFastApp()
    app._serve_mode = True
    return app


def run_serve() -> int:
    return run_serve_daemon(_build_serve_app)
