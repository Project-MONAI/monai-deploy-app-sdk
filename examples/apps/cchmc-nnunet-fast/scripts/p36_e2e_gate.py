#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""36-02 VAL-02 — in-container persistent-daemon E2E gate for the v3.5 MAP image.

Runs the packaged cchmc-nnunet-fast MAP image (36-01 build, NO dev mounts) and
proves, inside the container, every VAL-02 capability:

  A. CheckHealth lifecycle INITIALIZING -> IDLE -> BUSY -> IDLE over a run
  B. 2 back-to-back ProcessStudy calls, D-01 residency:
       (a) exactly 3 `model loaded ONCE in setup` lines total (one per config),
           none added by study 2  =>  no second model load
       (b) study-2 client wall <= study-1 client wall  =>  no cold start
  C. Duplicate in-flight study_uid rejected ALREADY_EXISTS
  D. docker stop -t 10 mid-inference -> exit 137, 0 files at final path,
     UNAVAILABLE client, clean restart re-serves IDLE and re-accepts (K1),
     plus the Phase-34 mid-write kill vector re-proven in-container: stale
     stage dir survives the kill and is purged at admission on resubmit (K2)
  E. df -h /dev/shm == 4.0G and zero study_* residue after runs
  F. >1 h liveness soak (30 s CheckHealth polls -> CSV+JSON, D-03 background)

GPU policy: containers A and C run on GPUs 1-3 ONLY (0 reserved for the
36-03 batch gate); GPUs 4-7 run a persistent vLLM service and are NEVER
touched. Two distinct free GPUs -> parallel mode (soak overlaps the kill
probe); one free GPU -> sequential mode (kill probe first, then studies,
then soak last). Record-first: everything lands under /raid/tmp/36-gate/
(evidence/, logs/, payloads/) and is NEVER deleted by this script.

Run (wall ~70 min, dominated by the 65 min soak):
    cd /raid/monai-deploy-app-sdk
    /tmp/monai-env/.venv/bin/python examples/apps/cchmc-nnunet-fast/scripts/p36_e2e_gate.py \
        --image-id <sha256:from-36-01> 2>&1 | tee /raid/tmp/36-gate/evidence/e2e-console.log

Self-test (no docker):
    /tmp/monai-env/.venv/bin/python examples/apps/cchmc-nnunet-fast/scripts/p36_e2e_gate.py --dry-run

Soak-only child mode (launched by the main run; usable standalone):
    ... p36_e2e_gate.py --soak-only --host 127.0.0.1 --port 18765 --container p36-e2e \
        --duration 3900 --interval 30 --out-json ... --out-csv ...

Exit 0 iff EVERY check passes. Prints `P36-E2E: VERDICT: PASS (GATE_RC=0)`
or `P36-E2E: VERDICT: FAIL (GATE_RC=1)` as the final line.
"""

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parents[2]
SRC_STUDY = REPO_ROOT / "testdata" / "airway_input"
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
STAGE_STUDY = Path(__file__).resolve().parent / "stage_study.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/36-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
LOG_DIR = WORK_ROOT / "logs"
PAYLOADS = WORK_ROOT / "payloads"

IMAGE_TAG = "cchmc-nnunet-fast-x64-workstation-dgpu-linux-amd64:latest"
STUDY_UID = "A36P"          # D-04: the single in-repo airway study, uid P36P->A36P
KILL_UID = "A36K"
PORT_A = 18765
PORT_C = 18766
SOAK_DURATION_S = 3900      # 65 min: clears the >1 h bar with margin (D-03)
SOAK_INTERVAL_S = 30
FREE_VRAM_USED_MAX_MB = 1000
ALLOWED_GPUS = (1, 2, 3)    # GPU 0 reserved for 36-03 batch; 4-7 vLLM, never

LOAD_MARKER = "model loaded ONCE in setup"
EXPECTED_CONFIGS = {"3d_fullres", "3d_lowres", "3d_cascade_fullres"}

RESULTS = []


def log(msg: str) -> None:
    print(f"P36-E2E: {msg}", flush=True)


def check(name: str, cond: bool, detail: str = "") -> bool:
    RESULTS.append({"name": name, "pass": bool(cond), "detail": str(detail)})
    log(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def sh(args, timeout=900):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def docker(*args, timeout=900):
    return sh(["docker", *args], timeout=timeout)


def docker_logs(name: str) -> str:
    """docker logs with stdout+stderr MERGED (the app logs to both; a plain
    docker-logs capture of stdout only misses the stderr-logged LIFECYCLE /
    sweep / purge lines)."""
    return sh(["bash", "-c", f"docker logs {name} 2>&1"], timeout=120).stdout


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def refuse_forbidden_gpus(gpu: int) -> None:
    if gpu >= 4:
        sys.exit(f"ERROR: GPU {gpu} refused — GPUs 4-7 run a persistent vLLM "
                 "service and are NEVER touched. Allowed: 1-3.")


def free_gpus():
    r = sh(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"])
    out = []
    for line in r.stdout.strip().splitlines():
        idx_s, used_s = [p.strip() for p in line.split(",")]
        if int(idx_s) in ALLOWED_GPUS and int(used_s) < FREE_VRAM_USED_MAX_MB:
            out.append(int(idx_s))
    return out


def host_port_free(port: int) -> bool:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def container_status(name: str) -> str:
    return docker("inspect", "--format", "{{.State.Status}}", name).stdout.strip()


def container_exit_code(name: str) -> str:
    return docker("inspect", "--format", "{{.State.ExitCode}}", name).stdout.strip()


def container_id(name: str) -> str:
    return docker("inspect", "--format", "{{.Id}}", name).stdout.strip()


def client_health(port: int):
    p = subprocess.run([VENV_PY, str(CLIENT), "health",
                        "--host", "127.0.0.1", "--port", str(port), "--deadline", "10"],
                       capture_output=True, text=True, timeout=30)
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return None


def client_process(port: int, uid: str, in_path: str, out_path: str, deadline: float,
                   timeout: int = 700):
    """Blocking ProcessStudy; returns (wall_ms, parsed_json_or_None)."""
    t0 = time.monotonic()
    p = subprocess.run([VENV_PY, str(CLIENT), "process", uid, in_path, out_path,
                        "--host", "127.0.0.1", "--port", str(port),
                        "--deadline", str(deadline)],
                       capture_output=True, text=True, timeout=timeout)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    parsed = None
    for l in reversed(p.stdout.strip().splitlines()):
        try:
            parsed = json.loads(l)
            break
        except json.JSONDecodeError:
            continue
    return p.returncode, wall_ms, parsed


def launch_container(name: str, gpu: int, port: int) -> None:
    """Packaged-image serve launch (NO dev mounts — the image IS the code)."""
    docker("rm", "-f", name)
    argv = ["docker", "run", "-d", "--name", name,
            f"--gpus={json.dumps('device=%d' % gpu)}",
            "--shm-size", "4g",
            "--ulimit", "stack=33554432",
            "-e", "MAP_PAYLOADS_ROOT=/payloads",
            "-e", "MAP_GRPC_PORT=8765",
            "-e", "CUDA_VISIBLE_DEVICES=0",
            "-p", f"127.0.0.1:{port}:8765",
            "-v", f"{PAYLOADS}:/payloads",
            IMAGE_TAG, "serve"]
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"docker run failed: {r.stderr}")
    log(f"launched {name} (gpu={gpu} host_port={port})")


def wait_idle(port: int, timeout: float = 900, interval: float = 2.0,
              poll_history: list | None = None, fast: bool = False):
    """Poll health until IDLE. With fast=True polls every 1 s and records the
    full history (to catch the initial INITIALIZING). Returns (reply, history)."""
    if fast:
        interval = 1.0
        poll_history = poll_history if poll_history is not None else []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client_health(port)
        rec = {"t": round(time.monotonic() - t0, 1),
               "status": (j or {}).get("status"),
               "models": len((j or {}).get("models") or []),
               "reachable": j is not None}
        if fast:
            poll_history.append(rec)
        if j and j.get("status") == "IDLE":
            return j, poll_history
        time.sleep(interval)
    raise TimeoutError(f"daemon not IDLE after {timeout:.0f}s; last={rec}")


def load_lines(name: str):
    return [l for l in docker_logs(name).splitlines() if LOAD_MARKER in l]


def shm_probe(name: str) -> dict:
    df = docker("exec", name, "df", "-h", "/dev/shm").stdout
    size = df.splitlines()[-1].split()[1] if len(df.splitlines()) > 1 else ""
    cmd = ["python3", "-c",
           "import json,os; print(json.dumps([e.name for e in os.scandir('/dev/shm') "
           "if e.name.startswith('study_')]))"]
    residue, res = None, None
    for _ in range(3):  # retry: a transient empty docker-exec output must not silently FAIL the residue check
        res = docker("exec", name, *cmd)
        out = res.stdout.strip().splitlines()
        try:
            residue = json.loads(out[-1]) if out else None
            break
        except (json.JSONDecodeError, IndexError):
            time.sleep(2)
    if residue is None:
        residue = (f"PROBE_ERROR rc={res.returncode} "
                   f"stderr={res.stderr.strip()[:200]}")
    return {"df_size": size, "study_residue": residue}


def file_count(p: Path) -> int:
    return sum(1 for _ in p.rglob("*") if _.is_file()) if p.is_dir() else 0


def dcm_count(d: Path) -> int:
    return len(list(d.glob("*.dcm"))) if d.is_dir() else 0


def docker_rm_tree(image: str, payloads: Path, names: list) -> None:
    """Remove payload trees via a uid-1000 throwaway container (host user
    cannot delete files inside uid-1000-owned 0755 subdirs)."""
    r = subprocess.run(
        ["docker", "run", "--quiet", "-v", f"{payloads}:/payloads",
         "--entrypoint", "python3", image, "-c",
         f"import shutil; [shutil.rmtree('/payloads/'+n, ignore_errors=True) for n in {names!r}]",
         ],
        capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"docker cleanup failed: {r.stderr}")


def nvidia_snapshot(path: Path) -> None:
    with open(path, "w") as f:
        subprocess.run(["nvidia-smi"], stdout=f, check=True)


def stage(uid: str, dest_name: str) -> None:
    dest = PAYLOADS / dest_name
    r = subprocess.run([VENV_PY, str(STAGE_STUDY), str(SRC_STUDY), str(dest),
                        uid, "--modality", "MR", "--thickness", "1.0"],
                       capture_output=True, text=True, timeout=300)
    (LOG_DIR / f"stage_{uid}.out").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or ("STAGED" not in r.stdout and "SKIPPED (idempotent)" not in r.stdout):
        sys.exit(f"preflight FAIL: stage_study {uid}:\n{r.stdout}{r.stderr}")
    log(f"staged {uid}: {r.stdout.strip().splitlines()[-1]}")


# ---------------------------------------------------------------------------
# A/B/C/E: container A — lifecycle, residency, duplicate, shm
# ---------------------------------------------------------------------------

def run_container_a(evidence: dict, gpu_a: int, launch: bool = True) -> None:
    ev = {"launch_gpu": gpu_a, "host_port": PORT_A}
    if launch:
        launch_container("p36-e2e", gpu_a, PORT_A)

    # A. lifecycle: 1 s polls from t=0; INITIALIZING required before IDLE
    history = []
    idle_reply, history = wait_idle(PORT_A, timeout=900, fast=True, poll_history=history)
    ok_polls = [p for p in history if p["reachable"] and p["status"]]
    first_status = ok_polls[0]["status"] if ok_polls else None
    ev["lifecycle_polls_n"] = len(history)
    ev["lifecycle_polls_head"] = ok_polls[:6]
    ev["initializing_observed"] = any(p["status"] == "INITIALIZING" for p in ok_polls)
    check("A1_health_initializing_observed", ev["initializing_observed"],
          f"first_status={first_status}")
    check("A2_health_idle_with_3_models",
          idle_reply.get("status") == "IDLE" and len(idle_reply.get("models") or []) == 3,
          f"status={idle_reply.get('status')} models={len(idle_reply.get('models') or [])}")

    # B1. study 1
    busy_seen = False
    busy_at = None
    busy_health_latency_ms = None
    rc1, wall1, j1 = client_process(PORT_A, STUDY_UID, "/payloads/p36",
                                    "/payloads/p36_out1", 600)
    # note: study was run synchronously above; the BUSY capture below uses the
    # health polling done DURING a process call — re-run pattern below instead.
    # (study 1 above is the real one; BUSY capture happens via a watcher thread)
    ev["study1"] = {"wall_ms": wall1, "client": j1}
    check("B1_study1_ok", rc1 == 0 and (j1 or {}).get("ok") is True
          and (j1 or {}).get("status") == "OK",
          f"rc={rc1} status={(j1 or {}).get('status')} wall_ms={wall1}")
    check("B1_study1_stages", bool((j1 or {}).get("stages")),
          f"stages={[(s['stage']) for s in (j1 or {}).get('stages', [])]}")

    loads_after_1 = load_lines("p36-e2e")
    ev["load_lines_after_study1"] = len(loads_after_1)
    check("B2_load_lines_after_study1_eq_3", len(loads_after_1) == 3,
          f"count={len(loads_after_1)}")

    # B2/C. study 2 in background; watcher thread catches BUSY + fires duplicate
    import threading

    study2 = {"rc": None, "wall_ms": None, "json": None}
    busy = {"seen": False, "at_s": None, "latency_ms": None}
    dup = {"code": None, "rc": None}

    def study2_worker():
        rc, wall, j = client_process(PORT_A, STUDY_UID, "/payloads/p36",
                                     "/payloads/p36_out2", 600)
        study2.update(rc=rc, wall_ms=wall, json=j)

    def watcher():
        t0 = time.monotonic()
        dup_fired = False
        while time.monotonic() - t0 < 120:
            t_start = time.monotonic()
            h = client_health(PORT_A)
            lat = round((time.monotonic() - t_start) * 1000.0, 1)
            if h and h.get("status") == "BUSY" and h.get("in_flight_study_uid") == STUDY_UID:
                busy["seen"] = True
                busy["at_s"] = round(time.monotonic() - t0, 1)
                busy["latency_ms"] = lat
                if not dup_fired:
                    dup_fired = True
                    # C. duplicate in-flight uid -> ALREADY_EXISTS
                    rc, _w, j = client_process(PORT_A, STUDY_UID, "/payloads/p36",
                                               "/payloads/p36_dup", 30, timeout=60)
                    dup.update(rc=rc, code=(j or {}).get("code"),
                               detail=(j or {}).get("details", ""))
                return
            time.sleep(0.2)

    th2 = threading.Thread(target=study2_worker)
    thw = threading.Thread(target=watcher)
    thw.start()
    th2.start()
    th2.join(timeout=700)
    thw.join(timeout=150)

    ev["study2"] = {"wall_ms": study2["wall_ms"], "client": study2["json"]}
    ev["busy"] = busy
    check("B3_study2_ok", study2["rc"] == 0 and (study2["json"] or {}).get("ok") is True
          and (study2["json"] or {}).get("status") == "OK",
          f"rc={study2['rc']} status={(study2['json'] or {}).get('status')} "
          f"wall_ms={study2['wall_ms']}")
    check("A3_health_busy_observed_with_uid", busy["seen"],
          f"at_s={busy['at_s']} health_latency_ms={busy['latency_ms']}")
    check("C1_duplicate_already_exists",
          dup["code"] == "ALREADY_EXISTS" and dup["rc"] == 1,
          f"code={dup['code']} rc={dup['rc']} detail={str(dup.get('detail'))[:120]}")
    ev["duplicate"] = {"code": dup["code"], "detail": str(dup.get("detail"))[:300]}

    loads_after_2 = load_lines("p36-e2e")
    configs_seen = set()
    for l in loads_after_2:
        for c in EXPECTED_CONFIGS:
            if c in l:
                configs_seen.add(c)
    ev["residency"] = {
        "load_lines_total": len(loads_after_2),
        "per_config": sorted(configs_seen),
        "study1_wall_ms": wall1,
        "study2_wall_ms": study2["wall_ms"],
        "d01a_no_second_load": len(loads_after_2) == 3 and len(loads_after_1) == 3
        and configs_seen == EXPECTED_CONFIGS,
        "d01b_wall2_le_wall1": (study2["wall_ms"] or 1e18) <= (wall1 or 0),
    }
    check("B4_residency_no_second_load", ev["residency"]["d01a_no_second_load"],
          f"total={len(loads_after_2)} configs={sorted(configs_seen)}")
    check("B5_residency_wall2_le_wall1", ev["residency"]["d01b_wall2_le_wall1"],
          f"wall1={wall1}ms wall2={study2['wall_ms']}ms")

    # A4. back to IDLE; E. shm
    h = client_health(PORT_A)
    ev["health_after_study2"] = h
    check("A4_health_idle_after_study2", (h or {}).get("status") == "IDLE",
          f"status={(h or {}).get('status')}")
    shm = shm_probe("p36-e2e")
    ev["shm_df"] = shm["df_size"]
    ev["shm_residue_zero"] = shm["study_residue"] in ([], None)
    check("E1_shm_4g", shm["df_size"] in ("4.0G", "4G", "4.0Gi"),
          f"df -h /dev/shm Size={shm['df_size']}")
    check("E2_shm_zero_study_residue", shm["study_residue"] in ([], None),
          f"study_* residue={shm['study_residue']}")

    (LOG_DIR / "container-p36-e2e.log").write_text(docker_logs("p36-e2e"))
    evidence["container_a"] = ev


# ---------------------------------------------------------------------------
# D. kill probe on container C — K1 (stop -t 10 mid-inference, VAL-02 literal)
#    + K2 (immediate KILL in the write window, Phase-34 vector, in-container)
# ---------------------------------------------------------------------------

def run_kill_probe(evidence: dict, gpu_c: int) -> None:
    ev = {"launch_gpu": gpu_c, "host_port": PORT_C}
    launch_container("p36-kill", gpu_c, PORT_C)
    wait_idle(PORT_C, timeout=900)

    # ---- K1: docker stop -t 10 mid-inference (VAL-02 literal vector) ----
    k1 = {}
    client = subprocess.Popen([VENV_PY, str(CLIENT), "process", KILL_UID,
                               "/payloads/p36kill", "/payloads/p36_kill_out",
                               "--host", "127.0.0.1", "--port", str(PORT_C),
                               "--deadline", "600"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # wait for BUSY (inference in flight) before firing stop
    t0 = time.monotonic()
    busy_at = None
    while time.monotonic() - t0 < 60:
        h = client_health(PORT_C)
        if h and h.get("status") == "BUSY" and h.get("in_flight_study_uid") == KILL_UID:
            busy_at = round(time.monotonic() - t0, 1)
            break
        time.sleep(1)
    k1["busy_at_s"] = busy_at
    check("D1_k1_busy_before_stop", busy_at is not None, f"busy_at_s={busy_at}")

    t_stop = time.monotonic()
    docker("stop", "-t", "10", "p36-kill", timeout=120)
    stop_wall = round(time.monotonic() - t_stop, 1)
    exit_code = container_exit_code("p36-kill")
    try:
        cout, _cerr = client.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        client.kill()
        cout, _cerr = client.communicate(timeout=10)
    client_json = None
    for l in (cout or "").strip().splitlines():
        try:
            client_json = json.loads(l)
            break
        except json.JSONDecodeError:
            continue

    final_files = file_count(PAYLOADS / "p36_kill_out")
    stage_exists = (PAYLOADS / "p36_kill_out.tmp-A36K").exists()
    host_shm = sh(["bash", "-c", "ls /dev/shm | grep -c '^study_'"]).stdout.strip()
    k1.update({"stop_wall_s": stop_wall, "exit_code": exit_code,
               "final_out_files_after_kill": final_files,
               "stage_dir_existed_at_kill": stage_exists,
               "host_shm_study_residue": int(host_shm or 0),
               "client_rc": client.returncode, "client_json": client_json})
    check("D2_k1_stop_wall_10s", 9.0 <= stop_wall <= 16.0,
          f"stop_wall_s={stop_wall} (grace 10s; PID-1 TERM-immune)")
    check("D3_k1_exit_137", exit_code == "137", f"exit_code={exit_code}")
    check("D4_k1_final_path_zero_files", final_files == 0,
          f"files at final output path={final_files} (kill mid-inference, pre-publish)")
    check("D5_k1_host_shm_residue_zero", k1["host_shm_study_residue"] == 0,
          f"residue={k1['host_shm_study_residue']}")
    check("D6_k1_client_unavailable",
          (client_json or {}).get("code") == "UNAVAILABLE" and client.returncode == 1,
          f"code={(client_json or {}).get('code')} rc={client.returncode}")
    ev["k1"] = k1

    # ---- restart C, re-accept the SAME uid (VAL-02 literal: re-serve, re-accept)
    docker("rm", "-f", "p36-kill")
    launch_container("p36-kill", gpu_c, PORT_C)
    wait_idle(PORT_C, timeout=900)
    logs_after_restart = docker_logs("p36-kill")
    sweep_line = next((l for l in logs_after_restart.splitlines()
                       if "lifecycle: startup scratch sweep purged=" in l), None)
    ev["restart_sweep_line"] = sweep_line
    check("D7_k1_restart_idle", True, "re-launched p36-kill, IDLE reached")

    rc_r, wall_r, j_r = client_process(PORT_C, KILL_UID, "/payloads/p36kill",
                                       "/payloads/p36_kill_out", 600)
    ev["k1_resubmit"] = {"status": (j_r or {}).get("status"), "wall_ms": wall_r,
                         "seg": dcm_count(PAYLOADS / "p36_kill_out" / "SEG"),
                         "sr": dcm_count(PAYLOADS / "p36_kill_out" / "SR"),
                         "sc": dcm_count(PAYLOADS / "p36_kill_out" / "SC")}
    check("D8_k1_resubmit_ok_same_uid",
          rc_r == 0 and (j_r or {}).get("status") == "OK"
          and ev["k1_resubmit"]["seg"] >= 1 and ev["k1_resubmit"]["sr"] >= 1
          and ev["k1_resubmit"]["sc"] >= 1,
          f"status={(j_r or {}).get('status')} {ev['k1_resubmit']}")
    check("D9_startup_sweep_line", sweep_line is not None,
          f"line={sweep_line!r}")

    # ---- K2: Phase-34 mid-write vector re-proven IN-CONTAINER (stale stage
    #      dir must survive the kill so admission purge is exercised) ----
    k2 = {"attempts": []}
    for attempt in range(1, 4):
        out2 = PAYLOADS / "p36_kill_out2"
        stage2 = PAYLOADS / "p36_kill_out2.tmp-A36K"
        # ensure clean slate for this attempt (uid-1000 cleanup)
        names = [n.name for n in PAYLOADS.iterdir()
                 if n.name in ("p36_kill_out2", "p36_kill_out2.tmp-A36K") and n.is_dir()]
        if names:
            docker_rm_tree(IMAGE_TAG, PAYLOADS, names)
        client = subprocess.Popen([VENV_PY, str(CLIENT), "process", KILL_UID,
                                   "/payloads/p36kill", "/payloads/p36_kill_out2",
                                   "--host", "127.0.0.1", "--port", str(PORT_C),
                                   "--deadline", "600"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        # poll stage dir at 10 Hz; on first appearance, immediate KILL
        # (Phase-34 proven window: publish lands ~700 ms after dir creation)
        t0 = time.monotonic()
        killed = False
        while time.monotonic() - t0 < 300:
            if stage2.is_dir():
                docker("kill", "-s", "KILL", "p36-kill", timeout=60)
                killed = True
                break
            time.sleep(0.1)
        try:
            client.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            client.kill()
            client.communicate(timeout=10)
        attempt_rec = {
            "attempt": attempt,
            "stage_appeared_s": round(time.monotonic() - t0, 1) if killed else None,
            "final_out_files": file_count(out2),
            "stale_stage_present": stage2.exists(),
            "stale_stage_files": file_count(stage2) if stage2.exists() else 0,
        }
        k2["attempts"].append(attempt_rec)
        if killed and stage2.exists():
            break
        log(f"K2 attempt {attempt}: kill missed the write window "
            f"(stage present={stage2.exists()}); retrying")
        docker("rm", "-f", "p36-kill")
        launch_container("p36-kill", gpu_c, PORT_C)
        wait_idle(PORT_C, timeout=900)

    # restart + resubmit to exercise purge-at-admission
    docker("rm", "-f", "p36-kill")
    launch_container("p36-kill", gpu_c, PORT_C)
    wait_idle(PORT_C, timeout=900)
    rc_r2, wall_r2, j_r2 = client_process(PORT_C, KILL_UID, "/payloads/p36kill",
                                          "/payloads/p36_kill_out2", 600)
    logs_k2 = docker_logs("p36-kill")
    purge_line = next((l for l in logs_k2.splitlines()
                       if "serve_publish: purged stale stage dir" in l), None)
    sweep_line2 = next((l for l in logs_k2.splitlines()
                        if "lifecycle: startup scratch sweep purged=" in l), None)
    out2 = PAYLOADS / "p36_kill_out2"
    k2.update({"resubmit_status": (j_r2 or {}).get("status"),
               "resubmit_wall_ms": wall_r2,
               "seg": dcm_count(out2 / "SEG"), "sr": dcm_count(out2 / "SR"),
               "sc": dcm_count(out2 / "SC"),
               "purge_line": purge_line, "sweep_line": sweep_line2,
               "stage_gone": not (PAYLOADS / "p36_kill_out2.tmp-A36K").exists()})
    check("D10_k2_stale_stage_survived_kill",
          any(a["stale_stage_present"] for a in k2["attempts"]),
          f"attempts={k2['attempts']}")
    check("D11_k2_purged_stale_stage_at_admission", purge_line is not None,
          f"line={purge_line!r}")
    check("D12_k2_resubmit_ok_complete_tree",
          (j_r2 or {}).get("status") == "OK" and k2["seg"] >= 1 and k2["sr"] >= 1
          and k2["sc"] >= 1 and k2["stage_gone"],
          f"status={(j_r2 or {}).get('status')} seg/sr/sc={k2['seg']}/{k2['sr']}/{k2['sc']} "
          f"stage_gone={k2['stage_gone']}")
    ev["k2"] = k2
    docker("rm", "-f", "p36-kill")
    evidence["kill_probe"] = ev


# ---------------------------------------------------------------------------
# F. soak (child mode)
# ---------------------------------------------------------------------------

def run_soak(args) -> int:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    container_id_start = container_id(args.container)
    if not container_id_start:
        sys.exit(f"soak FAIL: container {args.container} not found")
    rows = []
    healthy = 0
    startup = 0
    statuses = set()
    t0 = time.monotonic()
    start_iso = now_iso()
    with open(out_csv, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["t_iso", "t_rel_s", "phase", "status", "queue_depth"])
        while time.monotonic() - t0 < args.duration:
            t_start = time.monotonic()
            j = client_health(args.port)
            cstat = container_status(args.container)
            first_ok = any(r["status"] == "ok" for r in rows)
            if j and cstat == "running":
                status = "ok"
                phase = j.get("status")
                qd = j.get("queue_depth", "")
                healthy += 1
            elif (not first_ok) and cstat == "running":
                # Pre-ready startup artifact: the gate launches the soak child
                # right after `docker run`, before gRPC starts listening.
                # Connection errors BEFORE the first successful poll are a
                # harness start-up artifact, not daemon instability; they are
                # excluded from the stability aggregation (but still recorded).
                status = "startup"
                phase = "STARTUP"
                qd = ""
                startup += 1
            else:
                status = "error"
                phase = j.get("status") if j else cstat or "unreachable"
                qd = ""
            statuses.add(phase)
            rel = round(time.monotonic() - t0, 1)
            w.writerow([now_iso(), rel, phase, status, qd])
            rows.append({"t": rel, "phase": phase, "status": status})
            f.flush()
            elapsed = time.monotonic() - t_start
            time.sleep(max(0.0, args.interval - elapsed))
    container_id_end = container_id(args.container)
    cstat_end = container_status(args.container)
    logs = docker_logs(args.container)
    shutdown_lines = [l for l in logs.splitlines() if "LIFECYCLE stage=shutdown" in l]
    max_rel = max((r["t"] for r in rows), default=0.0)
    # Stability aggregation: zero ERROR polls AFTER the first successful poll,
    # >= 100 healthy polls covering >1 h, container id unchanged, no shutdown line.
    post_ready_errors = sum(1 for r in rows if r["status"] == "error")
    all_healthy = (post_ready_errors == 0) and (healthy >= 100)
    id_unchanged = container_id_start == container_id_end
    no_shutdown = len(shutdown_lines) == 0
    stable = (max_rel > 3600) and all_healthy and id_unchanged and no_shutdown
    end_iso = now_iso()
    ev = {
        "soak": "p36_liveness (36-02, D-03)",
        "container": args.container,
        "container_id_start": container_id_start,
        "container_id_end": container_id_end,
        "gpu": args.gpu,
        "host_port": args.port,
        "start_iso": start_iso,
        "end_iso": end_iso,
        "polls": len(rows),
        "startup_polls": startup,
        "healthy_polls": healthy,
        "post_ready_errors": post_ready_errors,
        "statuses_seen": sorted(statuses),
        "max_t_rel_s": max_rel,
        "container_status_end": cstat_end,
        "shutdown_lines": shutdown_lines[:5],
        "container_id_unchanged": id_unchanged,
        "all_polls_healthy": all_healthy,
        "stable_1h_plus": stable,
        "verdict": "PASS" if stable else "FAIL",
    }
    out_json.write_text(json.dumps(ev, indent=2))
    log(f"soak: polls={len(rows)} healthy={healthy} max_t={max_rel:.0f}s "
        f"stable_1h_plus={stable}")
    log(f"P36-E2E: SOAK VERDICT: {'PASS' if stable else 'FAIL'}")
    return 0 if stable else 1


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def print_dry_run() -> None:
    log("DRY-RUN: planned step sequence (no docker touched)")
    steps = [
        "0. preflight: docker available; docker images id for "
        f"{IMAGE_TAG} == --image-id; nvidia-smi free GPUs among {list(ALLOWED_GPUS)} "
        f"(used_mib < {FREE_VRAM_USED_MAX_MB}); ports {PORT_A}/{PORT_C} free; "
        "clean payloads residue (uid-1000 container rmtree); nvidia-smi snapshot pre",
        f"0b. stage studies (D-04): {SRC_STUDY} -> payloads/p36 uid={STUDY_UID} and "
        f"-> payloads/p36kill uid={KILL_UID} (--modality MR --thickness 1.0); chmod 777 payloads",
        f"1. launch p36-e2e (container A) on free GPU, host port {PORT_A}, "
        "--shm-size 4g, MAP_PAYLOADS_ROOT=/payloads, MAP_GRPC_PORT=8765, <image> serve",
        "2. poll CheckHealth 1 s from t=0 -> require INITIALIZING observed, then IDLE models=3",
        f"3. launch soak child: p36_e2e_gate.py --soak-only --duration {SOAK_DURATION_S} "
        f"--interval {SOAK_INTERVAL_S} (30 s polls -> CSV t_iso,t_rel_s,phase,status,queue_depth "
        "+ JSON verdict stable_1h_plus)",
        f"4. study 1: process {STUDY_UID} /payloads/p36 /payloads/p36_out1 --deadline 600 "
        "-> ok/OK + stages; load-line snapshot (expect 3)",
        f"5. study 2: process {STUDY_UID} /payloads/p36 /payloads/p36_out2 (background) + "
        "watcher: BUSY with in_flight uid + health latency; duplicate "
        f"process {STUDY_UID} /payloads/p36 /payloads/p36_dup --deadline 30 -> ALREADY_EXISTS; "
        "study2 ok; load lines still 3 (configs " + ",".join(sorted(EXPECTED_CONFIGS)) + "); "
        "wall2 <= wall1 (D-01); health IDLE",
        "6. container C (p36-kill) on a second free GPU, host port 18766 (sequential mode: "
        f"C first on the single free GPU, then A; then soak last): "
        f"K1 = process {KILL_UID} /payloads/p36kill /payloads/p36_kill_out, wait BUSY, "
        "docker stop -t 10 -> stop wall ~10 s, exit 137, final path 0 files, host shm 0, "
        "client UNAVAILABLE; restart C -> IDLE + startup sweep line; resubmit same uid -> OK "
        "+ SEG/SR/SC .dcm; K2 = resubmit to /payloads/p36_kill_out2, 10 Hz stage-dir poll, "
        "immediate docker kill -s KILL on appearance (3 attempts max) -> stale stage survives; "
        "restart C; resubmit -> purged stale stage dir line + OK + stage gone",
        "7. container A: df -h /dev/shm Size 4.0G; /dev/shm study_* residue []",
        "8. wait soak child -> soak-evidence.json stable_1h_plus true (HARD gate, D-03)",
        "9. cleanup: docker rm -f p36-e2e p36-kill; nvidia-smi snapshot post; write "
        "e2e-evidence.json; final VERDICT line; exit 0 iff all checks PASS",
    ]
    for s in steps:
        log("  " + s)
    log("DRY-RUN: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-id", default=None,
                        help="expected docker image id for the 36-01 image (preflight assert)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the planned step sequence and exit 0; touches nothing")
    parser.add_argument("--soak-only", action="store_true",
                        help="run only the background liveness soak (child mode)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT_A)
    parser.add_argument("--container", default="p36-e2e")
    parser.add_argument("--duration", type=float, default=SOAK_DURATION_S)
    parser.add_argument("--interval", type=float, default=SOAK_INTERVAL_S)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--gpu", type=int, default=None, help="soak: record GPU")
    args = parser.parse_args()

    if args.dry_run:
        print_dry_run()
        return 0
    if args.soak_only:
        if not args.out_json or not args.out_csv:
            sys.exit("--soak-only requires --out-json and --out-csv")
        return run_soak(args)

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PAYLOADS.mkdir(parents=True, exist_ok=True)
    os.chmod(PAYLOADS, 0o777)  # uid-1000 container must write (Phase-34 deviation 4)

    evidence = {"image": {"tag": IMAGE_TAG, "id": args.image_id}, "gpu": {},
                "deviation_kill_probe_design": (
                    "Plan step-7 text (stage-dir-appears trigger + stop -t 10) is "
                    "unsatisfiable: the stage dir appears only in the ~700 ms post-inference "
                    "publish window, but stop -t 10 SIGKILLs 10 s after SIGTERM (PID-1 "
                    "TERM-immune), so publish always completes first — final path would be "
                    "complete and no stale stage could exist. Restructured per VAL-02 "
                    "literal + must_haves: K1 = stop -t 10 fired while BUSY mid-inference "
                    "(exit 137, 0 final files, UNAVAILABLE, restart + re-accept same uid); "
                    "K2 = Phase-34 immediate-KILL-in-write-window vector re-proven "
                    "IN-CONTAINER (stale stage survives -> purged stale stage dir at "
                    "admission on resubmit). All plan D-check expectations are covered "
                    "across K1+K2. Rule-1 harness design fix, recorded not assumed."),
    }
    try:
        # ---------- preflight ----------
        rd = sh(["docker", "version"])
        if rd.returncode != 0:
            sys.exit("preflight FAIL: docker unavailable")
        ri = docker("inspect", "--format", "{{.Id}}", IMAGE_TAG)
        if ri.returncode != 0:
            sys.exit(f"preflight FAIL: image {IMAGE_TAG} not found")
        actual_id = ri.stdout.strip()
        if args.image_id:
            actual_bare = actual_id.removeprefix("sha256:")
            expected_bare = args.image_id.removeprefix("sha256:")
            if not (actual_bare == expected_bare or actual_bare.startswith(expected_bare)):
                sys.exit(f"preflight FAIL: image id {actual_id} != expected {args.image_id} "
                         "(wrong image — hard stop)")
        evidence["image"]["id"] = actual_id
        log(f"preflight: image {actual_id[:19]} matches")

        gpus = free_gpus()
        if not gpus:
            sys.exit(f"preflight FAIL: no free GPUs among {list(ALLOWED_GPUS)} "
                     f"(used_mib < {FREE_VRAM_USED_MAX_MB})")
        parallel = len(gpus) >= 2
        gpu_a = gpus[0]
        gpu_c = gpus[1] if parallel else gpus[0]
        refuse_forbidden_gpus(gpu_a)
        refuse_forbidden_gpus(gpu_c)
        mode = "parallel" if parallel else "sequential"
        evidence["gpu"] = {"A": gpu_a, "C": gpu_c, "mode": mode}
        log(f"preflight: GPUs free={gpus} mode={mode} A={gpu_a} C={gpu_c}")

        for port in (PORT_A, PORT_C):
            if not host_port_free(port) and not (port == PORT_C and not parallel):
                sys.exit(f"preflight FAIL: host port {port} already in use")

        # residue preflight (prior aborted gate runs)
        residue = [n.name for n in PAYLOADS.iterdir() if n.name.startswith(("p36_",))]
        if residue:
            log(f"preflight: removing prior residue via uid-1000 container: {residue}")
            docker_rm_tree(IMAGE_TAG, PAYLOADS, residue)
        leftover = [n.name for n in PAYLOADS.iterdir() if n.name.startswith(("p36_",))]
        if leftover:
            sys.exit(f"preflight FAIL: could not remove residue {leftover}")

        nvidia_snapshot(WORK_ROOT / "preflight-nvidia-smi.txt")
        stage(STUDY_UID, "p36")
        stage(KILL_UID, "p36kill")

        # ---------- sequential: kill probe first, then A + soak ----------
        if mode == "sequential":
            log("sequential mode: kill probe (C) first")
            run_kill_probe(evidence, gpu_c)
            run_container_a(evidence, gpu_a)
            # soak last, foreground-wait
            soak_json = EVIDENCE_DIR / "soak-evidence.json"
            soak_csv = EVIDENCE_DIR / "soak-samples.csv"
            log("sequential mode: starting soak (foreground wait)")
            sr = subprocess.run([VENV_PY, str(Path(__file__)), "--soak-only",
                                 "--host", "127.0.0.1", "--port", str(PORT_A),
                                 "--container", "p36-e2e",
                                 "--duration", str(SOAK_DURATION_S),
                                 "--interval", str(SOAK_INTERVAL_S),
                                 "--gpu", str(gpu_a),
                                 "--out-json", str(soak_json), "--out-csv", str(soak_csv)],
                                capture_output=True, text=True, timeout=SOAK_DURATION_S + 600)
            (EVIDENCE_DIR / "soak-child.out").write_text(sr.stdout + sr.stderr)
            log(f"soak child rc={sr.returncode}")
        else:
            # ---------- parallel: A up -> soak child -> A studies -> C probe ----------
            log("parallel mode: launching A, then soak child, then kill probe on C")
            launch_container("p36-e2e", gpu_a, PORT_A)
            soak_json = EVIDENCE_DIR / "soak-evidence.json"
            soak_csv = EVIDENCE_DIR / "soak-samples.csv"
            soak_child = subprocess.Popen(
                [VENV_PY, str(Path(__file__)), "--soak-only",
                 "--host", "127.0.0.1", "--port", str(PORT_A),
                 "--container", "p36-e2e",
                 "--duration", str(SOAK_DURATION_S),
                 "--interval", str(SOAK_INTERVAL_S),
                 "--gpu", str(gpu_a),
                 "--out-json", str(soak_json), "--out-csv", str(soak_csv)],
                stdout=open(EVIDENCE_DIR / "soak-child.out", "wb"),
                stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(5)
            if soak_child.poll() is not None:
                sys.exit("preflight FAIL: soak child died at start")
            log("soak child launched (PID %d)" % soak_child.pid)

            # A lifecycle + studies (A already up with stable container id;
            # do NOT re-launch — the soak child is polling the id)
            run_container_a(evidence, gpu_a, launch=False)
            run_kill_probe(evidence, gpu_c)

            # F. wait soak (D-03 HARD gate)
            log(f"waiting for soak child (up to {SOAK_DURATION_S + 600}s)")
            try:
                soak_child.wait(timeout=SOAK_DURATION_S + 600)
                soak_rc = soak_child.returncode
            except subprocess.TimeoutExpired:
                soak_child.kill()
                soak_rc = -1
            evidence["soak"] = {"file": str(soak_json), "child_rc": soak_rc,
                                "stable_1h_plus": None}
            if soak_json.exists():
                sjev = json.loads(soak_json.read_text())
                evidence["soak"]["stable_1h_plus"] = sjev.get("stable_1h_plus")
            check("F1_soak_stable_1h_plus",
                  evidence["soak"]["stable_1h_plus"] is True,
                  f"stable_1h_plus={evidence['soak']['stable_1h_plus']} child_rc={soak_rc} "
                  "(D-03: verdict REQUIRES >1 h stable — no downgrade)")
        # sequential mode: evaluate soak too
        if mode == "sequential":
            sjev = json.loads((EVIDENCE_DIR / "soak-evidence.json").read_text())
            evidence["soak"] = {"file": str(EVIDENCE_DIR / "soak-evidence.json"),
                                "stable_1h_plus": sjev.get("stable_1h_plus")}
            check("F1_soak_stable_1h_plus",
                  sjev.get("stable_1h_plus") is True,
                  f"stable_1h_plus={sjev.get('stable_1h_plus')} (D-03 HARD gate)")

        # ---------- cleanup + snapshots ----------
        for c in ("p36-e2e", "p36-kill", "p36-kill2"):
            docker("rm", "-f", c)
        nvidia_snapshot(WORK_ROOT / "post-nvidia-smi.txt")
        evidence["nvidia_smi"] = {
            "preflight": str(WORK_ROOT / "preflight-nvidia-smi.txt"),
            "post": str(WORK_ROOT / "post-nvidia-smi.txt"),
        }

        n_fail = sum(1 for r in RESULTS if not r["pass"])
        evidence["checks_total"] = len(RESULTS)
        evidence["checks"] = RESULTS
        evidence["GATE_RC"] = 0 if n_fail == 0 else 1
        evidence["VERDICT"] = (f"P36-E2E: VERDICT: {'PASS' if n_fail == 0 else 'FAIL'} "
                               f"(GATE_RC={evidence['GATE_RC']})")
        (EVIDENCE_DIR / "e2e-evidence.json").write_text(json.dumps(evidence, indent=2))
        print(evidence["VERDICT"], flush=True)
        return evidence["GATE_RC"]
    except SystemExit:
        raise
    except Exception:
        evidence["error"] = traceback.format_exc()
        evidence["GATE_RC"] = 1
        evidence["VERDICT"] = "P36-E2E: VERDICT: FAIL (GATE_RC=1)"
        try:
            (EVIDENCE_DIR / "e2e-evidence.json").write_text(json.dumps(evidence, indent=2))
        except Exception:
            pass
        print(evidence["VERDICT"], flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
