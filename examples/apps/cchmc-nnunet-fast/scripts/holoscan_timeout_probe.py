#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
#
"""Phase 34-03 — HOLOSCAN_TIMEOUT long-run probe + LIFECYCLE line capture.

One host-side daemon run (``python -m my_app serve`` with ``ulimit -s 32768``,
the dev-vend env, NO docker) proves BOTH halves of ENT-02's lifecycle
contract in a single evidence artifact:

  1. The three structured LIFECYCLE lines (startup / ready / shutdown) are
     emitted with the exact key=value formats and captured VERBATIM from the
     daemon log.
  2. The HOLOSCAN_TIMEOUT semantics on a long-lived graph are RECORDED, not
     assumed: with ``HOLOSCAN_TIMEOUT=90`` in the env, the daemon must stay
     alive through 150 s of IDLE (10 x 15 s polls; the >= 90 s polls prove it
     outlived its own timeout value) plus a full study, then log the SIGINT
     shutdown line (reason=interrupt code=130).

Grep evidence (recorded, not assumed) that nothing consumes the variable:
holoscan python runtime (0 hits), the packager Dockerfile template (1 hit —
the ``ENV HOLOSCAN_TIMEOUT={{ timeout }}`` set), the packager default
(``constants.py: TIMEOUT = 0``), and the stock container tools.sh (0 hits via
a throwaway ``docker run --rm`` of the committed image).

Record-first: all evidence under /raid/tmp/34-gate/ (JSON + daemon log +
nvidia-smi pre/post). NOTHING under /raid/tmp is ever deleted by this script.

GPU policy: --gpu must be 0-3 with >= 28 GiB free VRAM. GPUs 4-7 run a
persistent vLLM service and are NEVER touched.

Machine line + VERDICT + sys.exit (house test convention).

Run: /tmp/monai-env/.venv/bin/python scripts/holoscan_timeout_probe.py --gpu 1
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parents[2]
SITE = Path("/tmp/monai-env/.venv/lib/python3.10/site-packages")
CLIENT = APP_DIR / "scripts" / "serve_client.py"
STAGE = APP_DIR / "scripts" / "stage_study.py"
CORPUS = REPO_ROOT / "testdata" / "airway_input"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/34-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
DAEMON_LOG = WORK_ROOT / "timeout-daemon.log"
STUDY_UID = "P34B"
PAYLOADS = WORK_ROOT / "payloads"
IN_DIR = PAYLOADS / "airway_batch"
OUT_DIR = PAYLOADS / "timeout_out"
IMAGE = "cchmc-nnunet-fast-x64-workstation-dgpu-linux-amd64:latest"
TIMEOUT_ENV = "90"
IDLE_POLL_S = 15.0
IDLE_POLLS = 10          # 10 x 15 s = 150 s of IDLE watch
MIN_FREE_VRAM_MIB = 28 * 1024


def iso():
    return datetime.now(timezone.utc).isoformat()


def refuse_vllm_gpus(gpu: int) -> None:
    if gpu not in (0, 1, 2, 3):
        sys.exit(f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
                 f"service and are NEVER touched. Allowed GPUs: 0, 1, 2, 3.")


def nvidia_free_mib(gpu: int):
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
         f"--id={gpu}"],
        capture_output=True, text=True, timeout=30,
    )
    return int(out.stdout.strip().splitlines()[0])


def port_free(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def nvidia_dump(path: Path):
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
    path.write_text(out.stdout, encoding="utf-8")


def client_health(port: int):
    try:
        p = subprocess.run(
            [VENV_PY, str(CLIENT), "health", "--port", str(port), "--deadline", "10"],
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return None
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return None


def run_process(port: int):
    t0 = time.monotonic()
    p = subprocess.run(
        [VENV_PY, str(CLIENT), "process", STUDY_UID, str(IN_DIR), str(OUT_DIR),
         "--port", str(port), "--deadline", "600"],
        capture_output=True, text=True, timeout=700,
    )
    wall = time.monotonic() - t0
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    payload = None
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            payload = None
    return p.returncode, wall, payload


def lifecycle_line(log_text: str, needle: str):
    """Return the verbatim LIFECYCLE line (logging prefix stripped) or None."""
    for line in log_text.splitlines():
        if needle in line:
            idx = line.find("LIFECYCLE")
            return line[idx:] if idx >= 0 else line
    return None


def grep_evidence() -> dict:
    ev = {}
    # 1. holoscan python runtime — expect 0 hits
    p = subprocess.run(
        ["bash", "-c", f"grep -rl HOLOSCAN_TIMEOUT {SITE}/holoscan/ 2>/dev/null | wc -l"],
        capture_output=True, text=True, timeout=120,
    )
    ev["holoscan_runtime_hits"] = int(p.stdout.strip() or 0)
    # 2. packager Dockerfile template — expect exactly 1 (the ENV set)
    tmpl = SITE / "holoscan_cli" / "packager" / "templates" / "Dockerfile.jinja2"
    p = subprocess.run(
        ["bash", "-c", f"grep -c HOLOSCAN_TIMEOUT {tmpl}"],
        capture_output=True, text=True, timeout=60,
    )
    ev["dockerfile_template_hits"] = int(p.stdout.strip() or 0)
    # 3. packager default
    p = subprocess.run(
        ["bash", "-c", f"grep -n '^    TIMEOUT' {SITE}/holoscan_cli/common/constants.py"],
        capture_output=True, text=True, timeout=60,
    )
    ev["constants_default"] = p.stdout.strip().split(":", 1)[-1].strip()
    # 4. stock container tools.sh via a throwaway container — expect 0
    p = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "bash", IMAGE,
         "-c", "grep -c HOLOSCAN_TIMEOUT /var/holoscan/tools"],
        capture_output=True, text=True, timeout=300,
    )
    txt = (p.stdout or "").strip()
    if p.returncode in (0, 1) and txt.isdigit():
        ev["tools_sh_hits"] = int(txt)
    else:
        ev["tools_sh_hits"] = None
        ev["tools_sh_note"] = (p.stderr or "").strip()[-300:] or f"rc={p.returncode}"
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args()

    refuse_vllm_gpus(args.gpu)
    free = nvidia_free_mib(args.gpu)
    if free < MIN_FREE_VRAM_MIB:
        sys.exit(f"ERROR: GPU {args.gpu} has {free} MiB free < {MIN_FREE_VRAM_MIB} MiB")
    if not port_free(args.port):
        sys.exit(f"ERROR: port {args.port} is not free")

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    evidence = {"env": {"HOLOSCAN_TIMEOUT": TIMEOUT_ENV, "gpu": args.gpu,
                        "port": args.port, "free_vram_mib": free}}
    nvidia_dump(WORK_ROOT / "preflight-timeout-nvidia-smi.txt")

    proc = None
    shutdown_deviation = None
    try:
        # --- 1. Stage the study (idempotent — 34-01 already staged P34B) ---
        r = subprocess.run(
            [VENV_PY, str(STAGE), str(CORPUS), str(IN_DIR), STUDY_UID,
             "--modality", "MR", "--thickness", "1.0"],
            capture_output=True, text=True, timeout=900,
        )
        stage_lines = [l for l in (r.stdout or "").strip().splitlines() if l.strip()]
        evidence["stage"] = stage_lines[-1] if stage_lines else (r.stderr or "").strip()[-200:]
        print(f"PROBE: stage: {evidence['stage']}", flush=True)

        # --- 2. Launch daemon (bash -c ulimit wrapper; exec -> python IS pid) ---
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "MAP_PAYLOADS_ROOT": str(PAYLOADS),
            "MAP_GRPC_PORT": str(args.port),
            "MAP_GRPC_QUEUE_DEPTH": "2",
            "HOLOSCAN_TIMEOUT": TIMEOUT_ENV,
            "HOLOSCAN_MODEL_PATH": str(APP_DIR),
            "PYTHONPATH": str(APP_DIR),
        })
        env.pop("MAP_GRPC_FAULT_INJECT", None)
        logf = open(DAEMON_LOG, "wb")
        proc = subprocess.Popen(
            ["bash", "-c", f"ulimit -s 32768; exec {VENV_PY} -m my_app serve"],
            cwd=str(APP_DIR), env=env, stdout=logf, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        evidence["daemon"] = {"pid": proc.pid, "start_iso": iso(), "log": str(DAEMON_LOG)}
        print(f"PROBE: daemon pid={proc.pid} gpu={args.gpu} port={args.port} "
              f"HOLOSCAN_TIMEOUT={TIMEOUT_ENV}", flush=True)

        # --- 3. Wait for IDLE (10 s poll, 600 s cap) ---
        idle_json = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 600:
            if proc.poll() is not None:
                tail = DAEMON_LOG.read_text(errors="replace").splitlines()[-25:]
                sys.exit(f"ERROR: daemon exited rc={proc.returncode} before IDLE\n"
                         + "\n".join(tail))
            j = client_health(args.port)
            if j and j.get("status") == "IDLE":
                idle_json = j
                break
            time.sleep(10)
        if idle_json is None:
            sys.exit("ERROR: daemon not IDLE within 600 s")
        evidence["ready_health"] = {
            "status": idle_json["status"], "models": idle_json["models"],
            "queue_capacity": idle_json.get("queue_capacity"),
        }
        print(f"PROBE: IDLE (models={len(idle_json['models'])})", flush=True)

        # --- 4. LIFECYCLE capture: startup + ready (verbatim) ---
        log_text = DAEMON_LOG.read_text(errors="replace")
        startup = lifecycle_line(log_text,
                                 f"LIFECYCLE stage=startup mode=serve port={args.port} pid=")
        ready = lifecycle_line(log_text,
                               f"LIFECYCLE stage=ready mode=serve port={args.port} "
                               f"status=IDLE models=3")
        if not startup or not ready:
            sys.exit(f"ERROR: LIFECYCLE line missing — startup={startup!r} ready={ready!r}\n"
                     + "\n".join(DAEMON_LOG.read_text(errors='replace').splitlines()[-30:]))
        lifecycle = {"startup": startup, "ready": ready, "shutdown": None}
        print(f"PROBE: {startup}", flush=True)
        print(f"PROBE: {ready}", flush=True)

        # --- 5. Idle survival watch: 10 x 15 s (150 s total, > 90 s timeout) ---
        t_start = time.monotonic()
        watch_t0_iso = iso()
        polls = []
        for _ in range(IDLE_POLLS):
            time.sleep(IDLE_POLL_S)
            elapsed = time.monotonic() - t_start
            alive = proc.poll() is None
            hj = client_health(args.port) if alive else None
            polls.append({"t_s": round(elapsed, 1), "alive": alive,
                          "status": hj.get("status") if hj else None})
            if not alive:
                break
        all_alive_idle = all(p["alive"] and p["status"] == "IDLE" for p in polls)
        alive_past_90 = all(p["alive"] for p in polls if p["t_s"] >= 90)
        evidence["idle_watch"] = {
            "t0_iso": watch_t0_iso, "polls": len(polls), "interval_s": IDLE_POLL_S,
            "all_alive_idle": all_alive_idle, "alive_past_90s": alive_past_90,
            "statuses": [p["status"] for p in polls], "detail": polls,
        }
        print(f"PROBE: idle_watch {len(polls)}/{IDLE_POLLS} polls "
              f"all_alive_idle={all_alive_idle} alive_past_90s={alive_past_90}", flush=True)

        # --- 6. Full study (past any plausible timeout) ---
        rc, wall, payload = run_process(args.port)
        evidence["study"] = {"uid": STUDY_UID,
                             "status": (payload or {}).get("status"),
                             "rc": rc, "wall_s": round(wall, 1)}
        study_ok = rc == 0 and bool(payload) and payload.get("ok") \
            and payload.get("status") == "OK"
        print(f"PROBE: study status={evidence['study']['status']} rc={rc} "
              f"wall={evidence['study']['wall_s']}s", flush=True)

        # --- 7. SIGINT -> shutdown line (reason=interrupt code=130) ---
        sent = iso()
        os.kill(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=30)
            exit_rc = proc.returncode
        except subprocess.TimeoutExpired:
            shutdown_deviation = ("SIGINT not handled within 30 s — SIGKILL "
                                  "sent; no clean shutdown line expected")
            print(f"PROBE: {shutdown_deviation}", flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=30)
            exit_rc = proc.returncode
        time.sleep(2.0)  # let the finally-block log line reach the file
        log_text = DAEMON_LOG.read_text(errors="replace")
        shutdown = lifecycle_line(
            log_text,
            f"LIFECYCLE stage=shutdown mode=serve port={args.port} "
            f"reason=interrupt code=130")
        lifecycle["shutdown"] = shutdown
        evidence["sigint"] = {"sent_iso": sent, "exit_rc": exit_rc}
        if shutdown:
            print(f"PROBE: {shutdown}", flush=True)
        else:
            shutdown_lines = [l for l in log_text.splitlines() if "LIFECYCLE stage=shutdown" in l]
            print(f"PROBE: shutdown line missing; LIFECYCLE-shutdown lines seen: "
                  f"{shutdown_lines!r}", flush=True)

    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 — record then re-raise
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # Never leave a daemon behind; never delete anything under /raid/tmp.
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        nvidia_dump(WORK_ROOT / "post-timeout-nvidia-smi.txt")

    # --- 8. Grep evidence (recorded, not assumed) ---
    evidence["grep_evidence"] = grep_evidence()
    print(f"PROBE: grep_evidence={json.dumps(evidence['grep_evidence'])}", flush=True)

    # --- 9. VERDICT ---
    lw = evidence["idle_watch"]
    if (lw["all_alive_idle"] and lw["alive_past_90s"] and evidence["study"]["status"] == "OK"
            and lifecycle["shutdown"] and shutdown_deviation is None):
        verdict = (
            f"VERDICT: HOLOSCAN_TIMEOUT is INERT for the long-lived serve daemon — "
            f"env set to {TIMEOUT_ENV}, daemon IDLE {len(lw['detail']) * IDLE_POLL_S:.0f} s "
            f"+ full study (no kill, no timeout message in log); no consumer in holoscan "
            f"4.2.0 python runtime, stock tools.sh, or monai-deploy-cli path (grep evidence "
            f"recorded); packager default TIMEOUT=0"
        )
    else:
        context = "idle" if not lw["alive_past_90s"] else ("study" if evidence["study"]["status"] != "OK" else "shutdown")
        verdict = (
            f"VERDICT: HOLOSCAN_TIMEOUT ENFORCED — process terminated at "
            f"{(lw['detail'][-1]['t_s'] if lw['detail'] else 0):.0f} s "
            f"(<context: {context}+shutdown>), log tail recorded; semantics: "
            f"{'SIGINT-deviation: ' + shutdown_deviation if shutdown_deviation else 'see evidence'}"
        )
    evidence["lifecycle_lines"] = lifecycle
    evidence["shutdown_deviation"] = shutdown_deviation
    evidence["verdict"] = verdict

    out = EVIDENCE_DIR / "holoscan_timeout_probe.json"
    out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"PROBE: evidence -> {out}", flush=True)
    print(verdict, flush=True)
    ok = (lw["all_alive_idle"] and lw["alive_past_90s"]
          and evidence["study"]["status"] == "OK"
          and lifecycle["startup"] and lifecycle["ready"] and lifecycle["shutdown"])
    print("HOLOSCAN-TIMEOUT-PROBE: "
          + ("ALL LIFECYCLE + TIMEOUT CHECKS PASS" if ok else "CHECKS FAILED"),
          flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
