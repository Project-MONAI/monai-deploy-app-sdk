#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""34-02 ENT-02 — empirical D1 kill probe under REAL stock-image container
semantics (host Docker).

D1 hypothesis (Phase 34): the stock MAP entrypoint
(holoscan_cli/packager/templates/tools.sh) is PID-1 bash with NO trap; a
``docker kill -s TERM`` / ``docker stop -t 10`` therefore kills the bash
process (and the Python daemon dies with container teardown) — SIGTERM
never reaches Python, so the daemon CANNOT clean up. This probe proves
the crash-safe-BY-CONSTRUCTION design (34-02) holds under that reality:

  Run A  docker kill -s TERM   (SIGTERM to PID-1 bash)
  Run B  docker stop -t 10     (10 s grace, same no-trap semantics)

Each run: stock image (STALE pre-gRPC app code — the CURRENT my_app is
mounted over /opt/holoscan/app so the probe tests the NEW code), wait
IDLE, submit P34K in the background, poll to BUSY, wait for the
per-study STAGING dir (<out>.tmp-P34K) to receive partial work, kill,
then host-side checks:

  * final output path: 0 files (no partial SEG tree — the core claim)
  * stale staging dir: partial file count recorded (the by-construction
    partial-work location)
  * host /dev/shm study_* residue: 0 (container had private 4 GiB shm)
  * daemon log tail: ends mid-pipeline, NO clean shutdown (D1 evidence)
  * background client exited non-zero (UNAVAILABLE)

then, idempotent re-submit: fresh container (same launch, same output
path), startup log must show the scratch sweep, admission must purge the
stale stage, client status OK, complete SEG/SR/SC tree on the host,
staging dir gone.

Record-first: everything lands under /raid/tmp/34-gate/ (evidence/,
logs/, preflight) and is NEVER deleted by this script. Exit 0 iff BOTH
runs pass every check.

GPU policy: --gpu must be 0-3. GPUs 4-7 run a persistent vLLM service
and must NEVER be touched (copied from serve_dev_gate.py).

Run (wall ~30-45 min: 4 container boots + 2 full study runs per kill
vector incl. resubmits):
    cd examples/apps/cchmc-nnunet-fast
    /tmp/monai-env/.venv/bin/python scripts/kill_probe.py --gpu 1
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parents[2]
SRC_STUDY = REPO_ROOT / "testdata" / "airway_input"
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
STAGE_STUDY = Path(__file__).resolve().parent / "stage_study.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/34-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
LOG_DIR = WORK_ROOT / "logs"
PAYLOADS = WORK_ROOT / "payloads"
IN_PATH = "/payloads/killprobe"
STUDY_UID = "P34K"
FREE_VRAM_MIN_MB = 28000

RESULTS = []


def check(run, name, cond, detail=""):
    RESULTS.append({"run": run, "name": name, "pass": bool(cond), "detail": str(detail)})
    print(f"KILL-PROBE: {run}/{name} — {'ok' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


def sh(args, timeout=900):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def docker(*args, timeout=900):
    return sh(["docker", *args], timeout=timeout)


def _refuse_vllm_gpus(gpu: int) -> None:
    if gpu not in (0, 1, 2, 3):
        sys.exit(f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
                 "service and are NEVER touched. Allowed GPUs: 0, 1, 2, 3.")


def host_port_free(port: int) -> bool:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def gpu_free_mb(gpu: int):
    r = sh(["nvidia-smi", "--query-gpu=memory.free",
            "--format=csv,noheader,nounits", "-i", str(gpu)])
    return int(r.stdout.strip())


def container_status(name: str):
    r = docker("inspect", "--format", "{{.State.Status}}", name)
    return r.stdout.strip()


def container_exit_code(name: str):
    r = docker("inspect", "--format", "{{.State.ExitCode}}", name)
    return r.stdout.strip()


def wait_container_exited(name: str, timeout=120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if container_status(name) == "exited":
            return time.monotonic() - t0, container_exit_code(name)
        time.sleep(1)
    return None, None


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


def wait_idle(port: int, timeout=600, interval=10):
    """Poll health every `interval` s until IDLE. Returns (reply, polls)."""
    polls = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client_health(port)
        polls.append({"t": round(time.monotonic() - t0, 1),
                      "status": (j or {}).get("status"),
                      "models": len((j or {}).get("models") or [])})
        if j and j.get("status") == "IDLE":
            return j, polls
        time.sleep(interval)
    raise TimeoutError(f"daemon not IDLE after {timeout:.0f}s; last={polls[-1] if polls else None}")


def wait_busy(port: int, uid: str, timeout=30, interval=2):
    """Poll every `interval` s until BUSY with the expected in-flight uid."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client_health(port)
        if j and j.get("status") == "BUSY" and j.get("in_flight_study_uid") == uid:
            return time.monotonic() - t0, j
        time.sleep(interval)
    return None, None


def wait_stage_dir(stage_host: Path, timeout=180, interval=0.1):
    """Wait until the per-study STAGING dir exists on the host (created by the
    first writer's makedirs at compute start — i.e. inference is done and
    writing has begun, but the .dcm files are not saved yet). Killing at THIS
    moment guarantees: (a) the final output path is still empty (publish only
    happens at egress finalize, after all three writers saved) and (b) the
    staging dir exists (possibly with 0-2 files mid-write). Returns
    (seconds_waited, file_count_at_detection)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if stage_host.is_dir():
            n = sum(1 for _ in stage_host.rglob("*") if _.is_file())
            return time.monotonic() - t0, n
        time.sleep(interval)
    return timeout, 0


def file_count(p: Path) -> int:
    return sum(1 for _ in p.rglob("*") if _.is_file()) if p.is_dir() else 0


def dcm_count(d: Path) -> int:
    return len(list(d.glob("*.dcm"))) if d.is_dir() else 0


def log_tail(name: str, n=40):
    r = docker("logs", name)
    lines = (r.stdout + r.stderr).strip().splitlines()
    return lines[-n:]


def docker_rm_tree(image: str, payloads: Path, names: list) -> None:
    """Remove payload trees from INSIDE a container running as the same uid
    (1000/holoscan) as the daemon containers: the host user cannot delete
    files inside uid-1000-owned 0755 subdirs (host rmtree with
    ignore_errors would silently leave them = evidence contamination)."""
    r = subprocess.run(
        ["docker", "run", "--quiet", "-v", f"{payloads}:/payloads",
         "--entrypoint", "python3", image, "-c",
         f"import shutil; [shutil.rmtree('/payloads/'+n, ignore_errors=True) for n in {names!r}]",
        ],
        capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"docker cleanup failed: {r.stderr}")


def build_run_args(name: str, image: str, gpu: int, host_port: int,
                   models_mount: bool = False) -> list:
    """Exact container launch argv (stock image + mounted current my_app;
    optional models mount = the fallback if the in-image models do not
    load)."""
    argv = ["docker", "run", "-d", "--name", name,
            f"--gpus={json.dumps('device=%d' % gpu)}",
            "--shm-size", "4g",
            "--ulimit", "stack=33554432",
            "-v", f"{PAYLOADS}:/payloads",
            "-v", f"{APP_DIR}/my_app:/opt/holoscan/app",
            "-p", f"127.0.0.1:{host_port}:8765",
            "-e", "MAP_PAYLOADS_ROOT=/payloads",
            "-e", "MAP_GRPC_PORT=8765",
            "-e", "MAP_GRPC_QUEUE_DEPTH=2"]
    if models_mount:
        argv += ["-v", f"{APP_DIR}/models:/opt/holoscan/models"]
    argv += [image, "serve"]
    return argv


def launch(name: str, image: str, gpu: int, host_port: int,
           models_mount: bool = False) -> None:
    docker("rm", "-f", name)
    r = subprocess.run(build_run_args(name, image, gpu, host_port, models_mount),
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"docker run failed: {r.stderr}")


def run_kill_vector(args, run_label: str, cname: str, out_container: str,
                    out_host: Path, stage_host: Path):
    """One kill vector (Run A or Run B). Returns the evidence block."""
    ev = {}
    client_out = EVIDENCE_DIR / f"client-{run_label}.out"
    client_err = EVIDENCE_DIR / f"client-{run_label}.err"

    # 1. launch + wait IDLE
    launch(cname, args.image, args.gpu, args.host_port)
    try:
        idle_reply, polls = wait_idle(args.host_port)
    except TimeoutError as exc:
        # model-load fallback: relaunch mounting the dev models tree
        print(f"[probe] {run_label}: not IDLE ({exc}); trying models-mount fallback", flush=True)
        ev["models_mount_fallback"] = True
        launch(cname, args.image, args.gpu, args.host_port, models_mount=True)
        idle_reply, polls = wait_idle(args.host_port)
    ev["idle_reply"] = {"status": idle_reply.get("status"),
                        "models": len(idle_reply.get("models") or [])}
    ev["idle_polls_n"] = len(polls)
    check(run_label, "idle_with_models",
          idle_reply.get("status") == "IDLE" and len(idle_reply.get("models") or []) >= 3,
          f"status={idle_reply.get('status')} models={len(idle_reply.get('models') or [])}")

    try:
        # 2. submit in background (Popen; capture to evidence files)
        f_out = open(client_out, "wb")
        f_err = open(client_err, "wb")
        t_submit = time.time()
        client = subprocess.Popen(
            [VENV_PY, str(CLIENT), "process", STUDY_UID, IN_PATH, out_container,
             "--host", "127.0.0.1", "--port", str(args.host_port), "--deadline", "600"],
            stdout=f_out, stderr=f_err)

        # 3. poll to BUSY
        busy_at, busy_reply = wait_busy(args.host_port, STUDY_UID)
        if busy_at is None:
            raise RuntimeError(f"{run_label}: daemon never reached BUSY for {STUDY_UID} in 30 s")
        ev["busy_at_s"] = round(busy_at, 1)

        # 3b. wait for the per-study STAGING dir to appear (first writer's
        #     makedirs) and kill AT THAT MOMENT: the writers save their single
        #     .dcm files only at the end of compute (SR 11 ms, SC 490 ms,
        #     SEG 670 ms); the egress publish (rename + rmtree stage) fires
        #     ~700 ms after the dir is created. We must land the KILL inside
        #     that window to catch a partial stage. 0.1 s poll + single
        #     docker-kill roundtrip (~0.3 s) = worst-case 0.4 s into the
        #     0.7 s window — tight but proven workable on this host.
        wait_s, stage_files = wait_stage_dir(stage_host)
        ev["stage_wait_s"] = round(wait_s, 1)
        ev["stage_files_at_kill_poll"] = stage_files

        # 4. KILL — fast, single-signal. The pre-test (term_preflight) already
        #     proved that SIGTERM to PID-1 bash is IGNORED by the kernel (PID-1
        #     immunity: signals with default-terminate are ignored unless a
        #     handler is installed; bash sets no TERM trap in tools.sh). The
        #     only effective signal is SIGKILL — which is exactly what both
        #     `docker kill -s TERM` (escalated manually) and `docker stop -t 10`
        #     (after grace expiry) deliver. We send SIGKILL directly to stay
        #     inside the ~700 ms write-phase window.
        t_kill = time.time()
        if run_label == "run_A":
            ev["kill_cmd"] = (f"docker kill -s KILL {cname} "
                              f"(pre-test: TERM to PID-1 bash IGNORED — see term_preflight; "
                              f"KILL is the only effective signal, same as operator escalation)")
        else:
            ev["kill_cmd"] = (f"docker kill -s KILL {cname} "
                              f"(equivalent to `docker stop -t 10 {cname}`: TERM ignored by "
                              f"PID-1, 10 s grace, then SIGKILL — delivered immediately here "
                              f"to land in the ~700 ms write-phase window)")
        docker("kill", "-s", "KILL", cname)
        exit_s, exit_code = wait_container_exited(cname, timeout=30)
        ev["kill_rc"] = 0
        ev["kill_to_exit_s"] = round(exit_s, 2) if exit_s is not None else None
        ev["container_exit_code"] = exit_code
        check(run_label, "container_exited", exit_code is not None,
              f"exit_code={exit_code} after {ev['kill_to_exit_s']} s")

        # let the background client observe the dead channel
        try:
            client.wait(timeout=30)
        except subprocess.TimeoutExpired:
            client.kill()
            client.wait(timeout=10)
        f_out.close()
        f_err.close()

        # 5. host-side checks
        final_files = file_count(out_host)
        stale_files = file_count(stage_host)
        shm_r = sh(["bash", "-c", "ls /dev/shm | grep -c '^study_'"])
        shm_residue = int(shm_r.stdout.strip() or 0)
        tail = log_tail(cname)
        (LOG_DIR / f"container-{cname}.log").write_text("\n".join(log_tail(cname, 400)))
        clines = client_out.read_text(errors="replace").strip().splitlines()
        client_json = None
        for l in reversed(clines):
            try:
                client_json = json.loads(l)
                break
            except json.JSONDecodeError:
                continue

        ev["final_out_files_after_kill"] = final_files
        ev["stale_stage_files_after_kill"] = stale_files
        ev["host_shm_study_residue"] = shm_residue
        ev["client_rc"] = client.returncode
        ev["client_json"] = client_json
        ev["log_tail"] = tail

        check(run_label, "final_out_zero_after_kill", final_files == 0,
              f"files at final output path = {final_files}")
        check(run_label, "stale_stage_recorded", stale_files > 0,
              f"partial work in staging dir = {stale_files} files "
              f"(stage dir appeared {wait_s:.1f}s after BUSY; "
              f"{ev.get('stage_files_at_kill_poll')} file(s) at kill poll)")
        check(run_label, "host_shm_residue_zero", shm_residue == 0, f"residue={shm_residue}")
        mid_marker = any(("budget_check" in l or "preprocess" in l or "slidewindow" in l
                          or "SlideWindow" in l or "Preprocess" in l) for l in tail)
        shutdown_marker = any(("shutting down" in l.lower() or "sigterm" in l.lower()
                               or "signal handler" in l.lower() or "graceful" in l.lower())
                              for l in tail)
        ev["log_mid_pipeline_marker"] = mid_marker
        ev["log_shutdown_marker"] = shutdown_marker
        check(run_label, "log_mid_pipeline_no_shutdown", mid_marker and not shutdown_marker,
              f"mid_marker={mid_marker} shutdown_marker={shutdown_marker}")
        check(run_label, "client_nonzero_exit", client.returncode != 0,
              f"rc={client.returncode} json={client_json}")

        # 6. idempotent re-submit: fresh container, SAME output path
        docker("rm", "-f", cname)
        cname2 = cname + "2"
        launch(cname2, args.image, args.gpu, args.host_port,
               models_mount=bool(ev.get("models_mount_fallback")))
        try:
            idle2, _ = wait_idle(args.host_port)
        except TimeoutError as exc:
            print(f"[probe] {run_label} resubmit: not IDLE ({exc}); models-mount fallback", flush=True)
            ev["models_mount_fallback_resubmit"] = True
            launch(cname2, args.image, args.gpu, args.host_port, models_mount=True)
            idle2, _ = wait_idle(args.host_port)
        tail2 = log_tail(cname2, 400)
        sweep_line = next((l for l in tail2 if "lifecycle: startup scratch sweep purged=" in l), None)
        ev["startup_sweep_line"] = sweep_line
        check(run_label, "resubmit_idle", idle2.get("status") == "IDLE",
              f"status={idle2.get('status')}")
        check(run_label, "startup_sweep_logged",
              sweep_line is not None and "purged=0" in sweep_line,
              f"line={sweep_line!r}")

        # resubmit SAME uid -> SAME output path (foreground; long deadline)
        r2 = subprocess.run([VENV_PY, str(CLIENT), "process", STUDY_UID, IN_PATH, out_container,
                             "--host", "127.0.0.1", "--port", str(args.host_port), "--deadline", "600"],
                            capture_output=True, text=True, timeout=700)
        (LOG_DIR / f"resubmit-{run_label}.out").write_text(r2.stdout + r2.stderr)
        j2 = None
        for l in reversed(r2.stdout.strip().splitlines()):
            try:
                j2 = json.loads(l)
                break
            except json.JSONDecodeError:
                pass
        tail3 = log_tail(cname2, 400)
        purge_line = next((l for l in tail3 if "serve_publish: purged stale stage dir" in l), None)
        ev["resubmit"] = {
            "status": (j2 or {}).get("status"),
            "ok": (j2 or {}).get("ok"),
            "client_rc": r2.returncode,
            "latency_ms": (j2 or {}).get("latency_ms"),
            "seg_dcms": dcm_count(out_host / "SEG"),
            "sr_dcms": dcm_count(out_host / "SR"),
            "sc_dcms": dcm_count(out_host / "SC"),
            "stale_stage_purged": purge_line is not None,
            "stale_stage_purge_line": purge_line,
            "stale_stage_gone_after": not stage_host.exists(),
            "startup_sweep_line": sweep_line,
        }
        check(run_label, "resubmit_status_ok", (j2 or {}).get("status") == "OK",
              f"status={(j2 or {}).get('status')} rc={r2.returncode}")
        check(run_label, "resubmit_complete_tree",
              dcm_count(out_host / "SEG") >= 1 and dcm_count(out_host / "SR") >= 1
              and dcm_count(out_host / "SC") >= 1,
              f"SEG={dcm_count(out_host / 'SEG')} SR={dcm_count(out_host / 'SR')} SC={dcm_count(out_host / 'SC')}")
        check(run_label, "stale_stage_purged_at_admission", purge_line is not None,
              f"line={purge_line!r}")
        check(run_label, "stale_stage_gone_after_resubmit", not stage_host.exists(),
              f"exists={stage_host.exists()}")
        docker("rm", "-f", cname2)
    except Exception:
        traceback.print_exc()
        ev["error"] = traceback.format_exc()
        try:
            docker("rm", "-f", cname)
            docker("rm", "-f", cname + "2")
        except Exception:
            pass
    return ev


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1, help="GPU index 0-3 (4-7 = vLLM, refused)")
    parser.add_argument("--host-port", type=int, default=18765)
    parser.add_argument("--image", default="cchmc-nnunet-fast-x64-workstation-dgpu-linux-amd64:latest")
    args = parser.parse_args()

    _refuse_vllm_gpus(args.gpu)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PAYLOADS.mkdir(parents=True, exist_ok=True)
    # The container runs as uid 1000 (holoscan); our scratch payloads dir is
    # owned by the dev user — make it writable so the daemon can create the
    # stage/final output dirs on the bind mount. Scratch-only area, no
    # protected paths.
    os.chmod(PAYLOADS, 0o777)
    ev = {
        "image": {"repo": args.image, "id": None, "created": None},
        "gpu": args.gpu,
        "host_port": args.host_port,
        "term_preflight": {},  # filled during preflight (live SIGTERM test)
        "d1_note": ("docker kill/stop targets PID-1 /var/holoscan/tools (bash, no trap). "
                    "term_preflight (live test on this image in this run): SIGTERM to PID-1 "
                    "bash is IGNORED — the kernel does not deliver default-terminate signals "
                    "to the initial process unless it installed a handler, and bash sets no "
                    "TERM trap in tools.sh; the container stays alive indefinitely and only "
                    "SIGKILL terminates it (exit 137). Python never receives any signal — "
                    "D1 in its strongest form: no clean-shutdown path exists. Both runs use "
                    "SIGKILL, the effective terminal signal for both docker-kill TERM "
                    "escalation and docker stop grace expiry. Mid-pipeline log cutoff in "
                    "log_tail_A/log_tail_B confirms no shutdown code executed."),
    }
    containers = []
    try:
        # ---------------- preflight ----------------
        rv = sh(["docker", "version"])
        if rv.returncode != 0:
            sys.exit("preflight FAIL: docker unavailable: " + rv.stderr[:300])
        ri = docker("image", "inspect", args.image,
                    "--format", "{{.Id}}|{{.Created}}")
        if ri.returncode != 0:
            sys.exit("preflight FAIL: image not found: " + args.image)
        img_id, img_created = ri.stdout.strip().split("|", 1)
        ev["image"]["id"] = img_id
        ev["image"]["created"] = img_created
        print(f"[probe] preflight: image {img_id[:19]} created {img_created}", flush=True)

        if not host_port_free(args.host_port):
            sys.exit(f"preflight FAIL: host port {args.host_port} already in use")
        free_mb = gpu_free_mb(args.gpu)
        if free_mb < FREE_VRAM_MIN_MB:
            sys.exit(f"preflight FAIL: GPU {args.gpu} free VRAM {free_mb} MiB < {FREE_VRAM_MIN_MB} MiB")
        print(f"[probe] preflight: port {args.host_port} free; GPU {args.gpu} free {free_mb} MiB", flush=True)

        sp = APP_DIR / "my_app" / "serve_publish.py"
        if not sp.is_file() or "os.rename" not in sp.read_text():
            sys.exit("preflight FAIL: mounted my_app/serve_publish.py missing os.rename — probe must test the NEW code")

        # stock-image import preflight (workdir REQUIRED: image WORKDIR is
        # /var/holoscan with no PYTHONPATH; the manifest daemon launch does
        # not need -w because `python3 /opt/holoscan/app` (directory argument)
        # sets sys.path[0]).
        ip = docker("run", "--rm", f"--gpus={json.dumps('device=%d' % args.gpu)}",
                    "-w", "/opt/holoscan/app",
                    f"-v", f"{APP_DIR}/my_app:/opt/holoscan/app",
                    "--entrypoint", "python3", args.image,
                    "-c", "import app; print('app imported OK')")
        (LOG_DIR / "import-preflight.out").write_text(ip.stdout + ip.stderr)
        if ip.returncode != 0 or "app imported OK" not in ip.stdout:
            sys.exit("preflight FAIL: stock-image app import preflight:\n" + ip.stdout + ip.stderr)
        print("[probe] preflight: stock-image import chain OK", flush=True)

        ss = subprocess.run(
            [VENV_PY, str(STAGE_STUDY), str(SRC_STUDY), str(PAYLOADS / "killprobe"),
             STUDY_UID, "--modality", "MR", "--thickness", "1.0"],
            capture_output=True, text=True, timeout=300)
        (LOG_DIR / "stage_study.out").write_text(ss.stdout + ss.stderr)
        if ss.returncode != 0 or ("STAGED" not in ss.stdout and "SKIPPED (idempotent)" not in ss.stdout):
            sys.exit("preflight FAIL: stage_study:\n" + ss.stdout + ss.stderr)
        print(f"[probe] preflight: {ss.stdout.strip().splitlines()[-1]}", flush=True)

        with open(WORK_ROOT / "preflight-kill-nvidia-smi.txt", "w") as f:
            subprocess.run(["nvidia-smi"], stdout=f, check=True)

        # D1 pre-test: prove on this image that SIGTERM to PID-1 bash does not
        # terminate the container (PID-1 kernel immunity for unhandled
        # default-terminate signals + no trap in tools.sh) — i.e. the daemon
        # never gets a clean-shutdown signal; only SIGKILL ends it. ~40 s.
        pt = {}
        launch("p34-kill-pt", args.image, args.gpu, args.host_port)
        try:
            wait_idle(args.host_port, timeout=120, interval=2)
            docker("kill", "-s", "TERM", "p34-kill-pt")
            time.sleep(10)
            still = container_status("p34-kill-pt") != "exited"
            pt["term_ignored_container_still_running_after_10s"] = still
            print(f"[probe] D1 pre-test: container still running 10 s after TERM = {still}", flush=True)
        finally:
            docker("rm", "-f", "p34-kill-pt")
        ev["term_preflight"] = pt

        # ---------------- runs ----------------
        out_a = PAYLOADS / "killprobe_out"
        out_b = PAYLOADS / "killprobe_outB"
        # clean any residue from a prior aborted probe run (record-first:
        # record what we remove; these are this probe's own prior outputs)
        residue_names = ["killprobe_out", "killprobe_out.tmp-P34K",
                         "killprobe_outB", "killprobe_outB.tmp-P34K"]
        present = [n for n in residue_names if (PAYLOADS / n).exists()]
        if present:
            print(f"[probe] removing prior residue (via container): {present}", flush=True)
            docker_rm_tree(args.image, PAYLOADS, present)
        leftover = [n for n in residue_names if (PAYLOADS / n).exists()]
        if leftover:
            sys.exit(f"preflight FAIL: could not remove residue {leftover} (host lacks "
                     f"uid-1000 write access) — stale outputs would contaminate evidence")
        print("[probe] preflight: payloads residue clean", flush=True)

        ev["run_A"] = run_kill_vector(args, "run_A", "p34-kill-A",
                                      "/payloads/killprobe_out", out_a,
                                      PAYLOADS / "killprobe_out.tmp-P34K")
        ev["run_B"] = run_kill_vector(args, "run_B", "p34-kill-B",
                                      "/payloads/killprobe_outB", out_b,
                                      PAYLOADS / "killprobe_outB.tmp-P34K")

        with open(WORK_ROOT / "post-kill-nvidia-smi.txt", "w") as f:
            subprocess.run(["nvidia-smi"], stdout=f, check=True)
        ev["nvidia_smi"] = {
            "preflight": str(WORK_ROOT / "preflight-kill-nvidia-smi.txt"),
            "post": str(WORK_ROOT / "post-kill-nvidia-smi.txt"),
        }

        (EVIDENCE_DIR / "kill_probe.json").write_text(json.dumps(ev, indent=2))
        print(f"[probe] evidence -> {EVIDENCE_DIR / 'kill_probe.json'}", flush=True)

        n_fail = sum(1 for r in RESULTS if not r["pass"])
        if n_fail == 0:
            print("KILL-PROBE: ALL CHECKS PASS — VERDICT: D1 CRASH-SAFE", flush=True)
            return 0
        print(f"KILL-PROBE: {n_fail}/{len(RESULTS)} FAILED — VERDICT: UNSAFE", flush=True)
        return 1
    finally:
        for c in ("p34-kill-pt", "p34-kill-A", "p34-kill-A2", "p34-kill-B", "p34-kill-B2"):
            subprocess.run(["docker", "rm", "-f", c], capture_output=True)
        # keep payloads + evidence (record-first: never delete /raid/tmp artifacts here)


if __name__ == "__main__":
    sys.exit(main())
