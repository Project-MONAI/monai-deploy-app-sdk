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

"""Serve-mode daemon supervisor with bounded in-process crash recovery.

Usage::

    from monai.deploy.serve.daemon import run_serve_daemon

    def build_app():
        app = MyFastApp()
        app._serve_mode = True
        return app

    run_serve_daemon(build_app)

On a mid-study graph crash, the supervisor stops the stale gRPC server, cleans
up the abandoned study's staging/scratch and ``StudyContext`` slot, resets
:data:`monai.deploy.serve.state.STATE` to ``INITIALIZING``, and re-composes a
fresh app up to ``max_recoveries`` times.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Callable, Optional

from .context import clear as study_context_clear
from .context import get_current
from .publish import discard_stage, stage_dir_for, sweep_stale_scratch
from .scratch import purge_study_scratch
from .state import STATE as _DAEMON_STATE

__all__ = ["run_serve_daemon", "_clear_crashed_study_state"]

_LOG = logging.getLogger(__name__)


def _clear_crashed_study_state() -> None:
    """Clear module-singleton study state left behind by a crashed graph.

    A mid-study crash leaves the ``StudyContext`` slot occupied and the
    abandoned study's staging/scratch on disk. Cleanup failures are logged and
    swallowed so they never block re-compose; the slot is always cleared.
    """
    try:
        crashed = get_current()
        if crashed is not None:
            discard_stage(stage_dir_for(crashed.output_path, crashed.study_uid))
            purge_study_scratch(crashed.scratch_path)
    except Exception:  # noqa: BLE001 - cleanup must not block re-compose
        _LOG.exception("serve_daemon: crashed-study cleanup failed (continuing)")
    finally:
        study_context_clear()


def _stop_grpc_server_safe() -> None:
    """Stop any active gRPC server without requiring grpcio at daemon import time."""
    try:
        from .operators.grpc_ingress import stop_current_grpc_server

        stop_current_grpc_server()
    except Exception:  # noqa: BLE001 - best-effort teardown
        pass


def run_serve_daemon(
    app_factory: Callable[[], Any],
    *,
    port: Optional[int] = None,
    max_recoveries: Optional[int] = None,
    exit_process: bool = True,
) -> int:
    """Run a persistent serve-mode MONAI Deploy app with crash recovery.

    Args:
        app_factory: Zero-arg callable returning a fresh ``Application``
            instance configured for serve mode.
        port: Optional gRPC port (for lifecycle logging; defaults to
            ``$MAP_GRPC_PORT`` or ``8765``).
        max_recoveries: Maximum in-process re-composes on graph error
            (defaults to ``$MAP_SERVE_MAX_RECOVERIES`` or ``0``).
        exit_process: When ``True`` (default, container PID-1 mode), calls
            ``os._exit(code)`` so lingering non-daemon gRPC threads cannot
            block container restart. Set ``False`` in unit tests or embedded
            callers to return ``code`` normally.

    Returns:
        Exit code (``0`` clean termination, ``130`` interrupt, ``1`` error).
    """
    sweep_stale_scratch()
    listen_port = int(port if port is not None else os.environ.get("MAP_GRPC_PORT", "8765"))
    recovery_budget = int(
        max_recoveries if max_recoveries is not None else os.environ.get("MAP_SERVE_MAX_RECOVERIES", "0")
    )
    _LOG.info(
        "LIFECYCLE stage=startup mode=serve port=%d pid=%d cuda=%s max_recoveries=%d",
        listen_port,
        os.getpid(),
        os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        recovery_budget,
    )

    code, reason, attempt = 0, "graph_terminated", 0
    while True:
        attempt += 1
        _LOG.info("serve_daemon: starting persistent gRPC daemon attempt=%d port=%d", attempt, listen_port)
        try:
            app = app_factory()
            app.run()
            code, reason = 0, "graph_terminated"
            break
        except KeyboardInterrupt:
            code, reason = 130, "interrupt"
            _stop_grpc_server_safe()
            _clear_crashed_study_state()
            _DAEMON_STATE.reset()
            break
        except BaseException:  # noqa: B036 - supervisor must bound all graph failures
            code, reason = 1, "graph_error"
            _LOG.exception("serve_daemon: graph error on attempt %d (port=%d)", attempt, listen_port)
            _stop_grpc_server_safe()
            _clear_crashed_study_state()
            _DAEMON_STATE.reset()
            if attempt > recovery_budget:
                break
            _LOG.info(
                "serve_daemon: in-process recovery %d/%d — re-composing graph",
                attempt,
                recovery_budget,
            )

    _LOG.info(
        "LIFECYCLE stage=shutdown mode=serve port=%d reason=%s code=%d attempts=%d",
        listen_port,
        reason,
        code,
        attempt,
    )
    if exit_process:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
