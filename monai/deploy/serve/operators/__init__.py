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

"""Serve-mode Holoscan operators: :class:`GrpcIngressOperator` and :class:`EgressOperator`."""

from __future__ import annotations

from .. import require_serve_dependencies

require_serve_dependencies()

from .egress import EgressOperator  # noqa: E402
from .grpc_ingress import GrpcIngressOperator, StudyEntry, stop_current_grpc_server  # noqa: E402

__all__ = [
    "EgressOperator",
    "GrpcIngressOperator",
    "StudyEntry",
    "stop_current_grpc_server",
]
