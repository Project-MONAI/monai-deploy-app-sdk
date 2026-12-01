#!/usr/bin/env python
"""Live gate for the 33-04 shape-aware admission (plan 33-04, Task 3).

Spawns the venv-mode daemon on GPU 1 (port 8766) with the airway bundle
(exact vram_soak launch recipe), drives it via scripts/serve_client.py and
asserts:

  1. S31322 (payload soak_c, the OOM study, est. ~83 GiB vs ~35.4 GiB
     headroom) is rejected PRE-PIPELINE: typed RESOURCE_EXHAUSTED with the
     shape-aware message, wall time < 30 s, and the daemon VRAM stays within
     ~1 GiB of the startup floor (no pipeline ever ran).
  2. S44238 (payload soak_a, est. ~17 GiB) is admitted and completes OK
     end-to-end.
  3. After the reject, the daemon is back to IDLE with all models resident.

Evidence: /raid/tmp/33-gate/evidence/shape_budget_gate.json
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

APP_DIR = Path("/raid/monai-deploy-app-sdk/examples/apps/cchmc-nnunet-fast")
CLIENT = APP_DIR / "scripts" / "serve_client.py"
PAYLOADS = Path("/raid/tmp/33-gate/payloads")
EVIDENCE = Path("/raid/tmp/33-gate/evidence")
DAEMON_LOG = Path("/raid/tmp/33-gate/daemon-shapegate.log")
PY = "/tmp/monai-env/.venv/bin/python"
PORT = 8766
GPU = "1"
RPC_DEADLINE_S = 40 * 60


def gpu_used_mib(index: str) -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", index],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def gpu47() -> dict:
    return {str(i): gpu_used_mib(str(i)) for i in (4, 5, 6, 7)}


def shm_residue() -> list:
    import glob
    return sorted(glob.glob("/dev/shm/study_*"))


def gpu1_used_mib() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", GPU],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def client(args: list, timeout: float) -> dict:
    t0 = time.time()
    p = subprocess.run([PY, str(CLIENT), *args], capture_output=True, text=True,
                       timeout=timeout + 15)
    wall = time.time() - t0
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    payload = None
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            payload = None
    return {"wall_s": round(wall, 1), "rc": p.returncode, "json": payload,
            "stdout_tail": lines[-3:], "stderr_tail": p.stderr.strip().splitlines()[-3:]}


def health(timeout: float = 10.0) -> dict:
    r = client(["health", "--port", str(PORT), "--deadline", str(timeout)], timeout)
    return r["json"] or {}


def wait_ready(timeout_s: float = 600.0) -> None:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        last = health().get("status", "")
        if last == "IDLE":
            return
        if isinstance(last, str) and last.startswith(("ERROR", "FATAL")):
            raise RuntimeError(f"daemon not ready: {last!r}")
        time.sleep(5.0)
    raise RuntimeError(f"daemon not ready in {timeout_s}s (last={last!r})")


def main() -> int:
    if not PAYLOADS.is_dir():
        print(f"payloads root missing: {PAYLOADS} (re-stage from the protected corpus first)")
        return 2
    for p in ("soak_a", "soak_c"):
        if not (PAYLOADS / p).is_dir():
            print(f"payload missing: {PAYLOADS / p}")
            return 2
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    evidence["gpus_4_7_pre_mib"] = gpu47()

    # --- daemon (exact vram_soak launch recipe) ---
    logf = open(DAEMON_LOG, "wb")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": GPU,
        "MAP_PAYLOADS_ROOT": str(PAYLOADS),
        "MAP_GRPC_PORT": str(PORT),
        "MAP_GRPC_QUEUE_DEPTH": "2",
        "MAP_GRPC_STUDY_TIMEOUT": "2700",
        "HOLOSCAN_MODEL_PATH": str(APP_DIR),
        "PYTHONPATH": str(APP_DIR),
        "BUDGET_SAFETY_FACTOR": "1.15",
        "BUDGET_CEILING_SLACK_MB": "512",
    })
    env.pop("MAP_GRPC_FAULT_INJECT", None)
    env.pop("MAP_SCRATCH_REQUIRED_MB", None)
    proc = subprocess.Popen(
        [PY, "-m", "my_app", "serve"],
        cwd=str(APP_DIR), env=env, stdout=logf, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(f"[gate] daemon pid={proc.pid} log={DAEMON_LOG}")
    evidence: dict = {"probe": "shape_budget_gate (33-04)", "gpu": int(GPU), "pid": proc.pid,
                      "port": PORT, "safety_factor": 1.15}
    try:
        wait_ready()
        h = health()
        evidence["startup"] = {"status": h.get("status"), "models": len(h.get("models") or [])}
        floor = gpu1_used_mib()
        evidence["startup_floor_mib"] = floor
        print(f"[gate] IDLE, {evidence['startup']['models']} models, floor {floor:.0f} MiB")

        # --- 1. oversized study: rejected pre-pipeline ---
        time.sleep(3.0)  # let any readiness transients settle
        r_reject = client(
            ["process", "S31322", str(PAYLOADS / "soak_c"), str(PAYLOADS / "out_soak_c_reject"),
             "--port", str(PORT), "--deadline", str(RPC_DEADLINE_S)],
            RPC_DEADLINE_S,
        )
        post_reject = gpu1_used_mib()
        j_reject = r_reject["json"] or {}
        evidence["reject_s31322"] = {
            "wall_s": r_reject["wall_s"],
            "code": j_reject.get("code"),
            "details": j_reject.get("details", ""),
            "vram_after_mib": post_reject,
            "vram_spike_mib": round(post_reject - floor, 1),
        }
        print(f"[gate] S31322: wall={r_reject['wall_s']}s code={j_reject.get('code')}")
        print(f"[gate] details: {j_reject.get('details', '')[:200]}")
        print(f"[gate] VRAM after reject: {post_reject:.0f} MiB (floor {floor:.0f}, "
              f"spike {post_reject - floor:+.0f})")
        ok_reject = (
            j_reject.get("code") == "RESOURCE_EXHAUSTED"
            and "shape-aware" in (j_reject.get("details") or "").lower()
            and r_reject["wall_s"] < 30.0
            and post_reject - floor < 1024.0
        )

        # --- 2. back to IDLE after the reject ---
        h = health()
        evidence["idle_after_reject"] = {
            "status": h.get("status"), "models": len(h.get("models") or []),
            "in_flight": h.get("in_flight_study_uid"),
        }
        ok_idle = h.get("status") == "IDLE" and len(h.get("models") or []) == 3

        # --- 3. admissible study: completes OK ---
        r_admit = client(
            ["process", "S44238", str(PAYLOADS / "soak_a"), str(PAYLOADS / "out_soak_a"),
             "--port", str(PORT), "--deadline", str(RPC_DEADLINE_S)],
            RPC_DEADLINE_S,
        )
        j_admit = r_admit["json"] or {}
        evidence["admit_s44238"] = {
            "wall_s": r_admit["wall_s"], "ok": j_admit.get("ok"),
            "status": j_admit.get("status"), "latency_ms": j_admit.get("latency_ms"),
        }
        print(f"[gate] S44238: {evidence['admit_s44238']}")
        ok_admit = bool(j_admit.get("ok")) and j_admit.get("status") == "OK"

        h = health()
        evidence["final_health"] = {"status": h.get("status"), "models": len(h.get("models") or [])}

        evidence["gpus_4_7_post_mib"] = gpu47()
        residue = shm_residue()
        evidence["residue"] = residue
        evidence["gpu_4_7_invariant"] = evidence["gpus_4_7_post_mib"] == evidence["gpus_4_7_pre_mib"]
        print(f"[gate] residue={residue} gpus4-7 invariant={evidence['gpu_4_7_invariant']}")

        evidence["checks"] = {
            "reject_typed_pre_pipeline": ok_reject,
            "idle_after_reject": ok_idle,
            "admitted_study_ok": ok_admit,
        }
        verdict = all(evidence["checks"].values())
        evidence["verdict"] = "PASS" if verdict else "FAIL"
        out = EVIDENCE / "shape_budget_gate.json"
        out.write_text(json.dumps(evidence, indent=2))
        print(f"[gate] VERDICT: {evidence['verdict']} -> {out}")
        return 0 if verdict else 1
    finally:
        try:
            proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=30)
        except Exception:
            pass
        logf.close()
    print(f"[gate] daemon killed; GPU1 now {gpu1_used_mib():.0f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
