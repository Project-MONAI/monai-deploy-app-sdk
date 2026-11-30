#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""Phase 59-07 — D1 kill probe in DEV form (SCR-03 + SRV-05), restructured per
the cchmc 34-02 design and the Pitfall-4 timing analysis:

  K1  SIGKILL MID-INFERENCE  — kill the daemon while inference is in flight
      (the per-study staging dir `<out>.tmp-<uid>` has NOT been created yet —
      it is first makedirs'd by the SEG writer at write time, ~tens of
      seconds after inference starts on this corpus). Assert:
        (a) 0 files at the FINAL output path (staging sibling may not even
            exist — that is even stronger than the cchmc contract);
        (b) killed daemon's log has LIFECYCLE stage=startup AND stage=ready
            but NO stage=shutdown (contracted D1 — a SIGKILL'd daemon can
            never reach the shutdown line);
        (c) GPU 1 freed (no zombie python holding the accelerator).
      Then: clean RESTART -> IDLE, and the IDEMPOTENT RE-SUBMIT of the SAME
      uid must publish the complete SEG+SR set (SEG frame count == 4,914 for
      tcia 44238 — batch-verified contract) with the stale staging sibling
      purged at admission (none left after success).

  K2  SIGKILL MID-WRITE — poll for the staging dir to APPEAR (the ~700 ms
      write window around publish), SIGKILL immediately. Assert: the stale
      staging dir SURVIVES the kill (it is the by-construction partial-work
      location); restart -> re-submit the SAME uid -> success with complete
      SEG+SR and NO stale sibling afterwards (admission purge at work).

  K3  SIGINT GRACEFUL — in dev the daemon IS the python process (no
      container PID-1 caveat): SIGINT must exit 130 WITH a
      `LIFECYCLE stage=shutdown` line (serve_daemon maps KeyboardInterrupt
      -> code 130 -> shutdown line -> os._exit(130)).

Record-first: everything lands under /raid/tmp/v60-p59-crash/ (evidence/,
logs/, preflight) and is never deleted by this script.

GPU policy: --gpu must be 1 (GPU 0 carries a ~20,303 MiB resident user
process — never co-locate; GPUs 4-7 run a persistent vLLM service and are
NEVER touched). Preflight asserts GPU 1 free (<= 512 MiB).

Run (~6-10 min: 4 daemon boots, models resident from any earlier same-day
run, 4 full 44238 studies):
    cd examples/apps/totalsegmentator-fast
    /tmp/monai-env/.venv/bin/python scripts/kill_probe.py --port 8765
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pydicom

APP_DIR = Path(__file__).resolve().parents[1]
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/v60-p59-crash")
EVIDENCE_DIR = WORK_ROOT / "evidence"
LOG_DIR = WORK_ROOT / "logs"
PAYLOADS = WORK_ROOT / "payloads"

# PROTECTED source tree (READ-ONLY — staged copies out, never written).
SRC_ROOT = Path("/raid/map_outputs/ct_ts_validation/tcia-dcm/gpu")
MODELS_ROOT = APP_DIR.parents[2] / "ct-totalsegmentator-map" / "models"
STUDY_DIRNAME = "06-20-2009-NA-CT-44238"

EXPECTED_SEG_FRAMES = 4914  # batch-verified SEG frame count for tcia 44238

DAEMON_IDLE_TIMEOUT_S = 1500.0
POST_STUDY_IDLE_TIMEOUT_S = 300.0
PROCESS_DEADLINE_S = 900.0
GPU_FREE_LIMIT_MB = 512
VLLM_GPUS = (4, 5, 6, 7)
TASK = "total"


def _log(msg):
    print(f"[kill] {msg}", flush=True)


def sh(args, timeout=120):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def nvidia_smi():
    p = sh(["nvidia-smi", "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits"])
    out = {}
    for line in p.stdout.strip().splitlines():
        idx_s, mem_s = line.split(",")
        out[int(idx_s.strip())] = int(mem_s.strip())
    return out


def host_port_free(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def preflight(gpu, port):
    for d in (EVIDENCE_DIR, LOG_DIR, PAYLOADS):
        d.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "preflight-nvidia-smi.txt").write_text(
        sh(["nvidia-smi"]).stdout)
    (LOG_DIR / "preflight-shm.txt").write_text(
        sh(["df", "-h", "/dev/shm"]).stdout)
    pre = nvidia_smi()
    used = pre.get(gpu)
    if used is None:
        sys.exit(f"ERROR: GPU {gpu} not visible to nvidia-smi.")
    if used > GPU_FREE_LIMIT_MB:
        sys.exit(f"ERROR: preflight — GPU {gpu} has {used} MiB used "
                 f"(limit {GPU_FREE_LIMIT_MB}). Another job is resident.")
    if not host_port_free(port):
        sys.exit(f"ERROR: preflight — 127.0.0.1:{port} is busy.")
    _log(f"preflight OK: GPU {gpu} free ({used} MiB), port {port} open")
    return pre


# ----------------------------------------------------------------- staging --

def stage_study(payloads_dir):
    """copy2 the ONE tcia study out of the PROTECTED tree; uid = on-disk
    StudyInstanceUID (tcia StudyID is empty -> ingress matches via the
    StudyInstanceUID fallback). Idempotent."""
    src = SRC_ROOT / STUDY_DIRNAME
    if not src.is_dir():
        sys.exit(f"ERROR: source study missing: {src}")
    first = sorted(src.rglob("*.dcm"))[0]
    ds = pydicom.dcmread(str(first), stop_before_pixels=True)
    siu = str(getattr(ds, "StudyInstanceUID", "") or "").strip()
    if not siu:
        sys.exit(f"ERROR: no StudyInstanceUID in {first}")
    dst = payloads_dir / siu
    if not str(dst.resolve()).startswith(str(payloads_dir.resolve()) + os.sep):
        sys.exit(f"ERROR: staging target outside payloads root: {dst}")
    if dst.exists() and any(dst.rglob("*.dcm")):
        _log(f"staging: {STUDY_DIRNAME} already staged (skip, idempotent)")
    else:
        _log(f"staging: {STUDY_DIRNAME} -> {dst.name} (copy2, read-only source)")
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(src.rglob("*.dcm")):
            rel = f.relative_to(src)
            out_f = dst / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(f), str(out_f))
            n += 1
        _log(f"  staged {n} dcm files")
    return siu


# ------------------------------------------------------------------ gRPC ---

def run_client(args, timeout):
    t0 = time.monotonic()
    p = subprocess.run([VENV_PY, str(CLIENT), *args], capture_output=True,
                       text=True, timeout=timeout)
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    payload = None
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            payload = None
    return {"rc": p.returncode, "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "json": payload, "stderr_tail": p.stderr.strip().splitlines()[-3:]}


def client_health(port):
    r = run_client(["health", "--port", str(port), "--deadline", "10"], 30)
    return r["json"] or {}


def client_process(uid, in_path, out_path, port, deadline=PROCESS_DEADLINE_S):
    return run_client(
        ["process", uid, str(in_path), str(out_path),
         "--port", str(port), "--deadline", str(int(deadline))],
        timeout=deadline + 120)


def wait_for_idle(port, timeout, label, interval=2.0):
    polls = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client_health(port)
        polls.append({"t": round(time.monotonic() - t0, 1),
                      "status": j.get("status"),
                      "in_flight": j.get("in_flight_study_uid")})
        if j.get("status") == "IDLE":
            return polls, None
        time.sleep(interval)
    return polls, f"{label}: not IDLE after {timeout:.0f}s"


# ----------------------------------------------------------------- daemon ---

def daemon_env(gpu, port, payloads_dir):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HOLOSCAN_TASK": TASK,
        "HOLOSCAN_MODEL_PATH": str(MODELS_ROOT / TASK),
        "MAP_GRPC_PORT": str(port),
        "MAP_PAYLOADS_ROOT": str(payloads_dir),
        "MAP_GRPC_QUEUE_DEPTH": "4",
        "MAP_GRPC_STUDY_TIMEOUT": "1800",
        # dev-npy -> per-study scratch (D-57-1): the write window carries
        # extra npy bytes; everything still lands under study_<uid>.
        "HOLOSCAN_EMIT_NPY": "1",
        "PYTHONPATH": str(APP_DIR),
    })
    return env


class Daemon:
    def __init__(self, gpu, port, payloads_dir, label):
        self.label = label
        self.log_path = LOG_DIR / f"daemon-{label}.log"
        self.proc = subprocess.Popen(
            [VENV_PY, "-m", "my_app", "serve"],
            cwd=str(APP_DIR),
            env=daemon_env(gpu, port, payloads_dir),
            stdout=open(self.log_path, "wb"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def tail(self, n=30):
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "<no log>"

    def log_text(self):
        try:
            return self.log_path.read_text(errors="replace")
        except OSError:
            return ""

    def wait_idle(self, port, timeout=DAEMON_IDLE_TIMEOUT_S, interval=2.0):
        polls = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            rc = self.proc.poll()
            if rc is not None:
                raise RuntimeError(
                    f"daemon {self.label} exited early rc={rc}\n{self.tail()}")
            j = client_health(port)
            polls.append({"t": round(time.monotonic() - t0, 1),
                          "status": j.get("status")})
            if j.get("status") == "IDLE":
                return polls
            time.sleep(interval)
        raise TimeoutError(f"daemon {self.label} not IDLE after {timeout:.0f}s")

    def kill_process_group(self, sig):
        try:
            os.killpg(os.getpgid(self.proc.pid), sig)
        except ProcessLookupError:
            pass

    def shutdown(self, term_first=True):
        if term_first:
            self.kill_process_group(signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
                return
            except subprocess.TimeoutExpired:
                pass
        self.kill_process_group(signal.SIGKILL)
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def wait_log_marker(log_path, marker, timeout=600, tail_n=3):
    """Poll the daemon log until `marker` appears; return elapsed s."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        text = log_path.read_text(errors="replace")
        if marker in text:
            return round(time.monotonic() - t0, 1)
        time.sleep(0.5)
    raise TimeoutError(f"log marker {marker!r} not seen in {timeout:.0f}s\n"
                       + "\n".join(text.splitlines()[-tail_n]))


def wait_stage_dir(stage, timeout=120, interval=0.05):
    """Poll for the staging dir to APPEAR (SEG writer's first makedirs —
    the start of the write window). Returns (elapsed s, file count)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if stage.is_dir():
            n = sum(1 for _ in stage.rglob("*") if _.is_file())
            return round(time.monotonic() - t0, 2), n
        time.sleep(interval)
    return None, 0


def count_files(p):
    return sum(1 for _ in Path(p).rglob("*") if _.is_file()) if Path(p).is_dir() else 0


def count_dcm(p):
    return len(list(Path(p).glob("*.dcm"))) if Path(p).is_dir() else 0


def seg_frame_count(seg_dir):
    """Total DICOM frames across every SEG .dcm under seg_dir. The ts-fast
    SEG output is ONE multi-frame DICOM file (4,914 frames for 44238 — the
    batch-verified contract), so frames, not files, is the completeness
    measure."""
    total = 0
    for f in sorted(Path(seg_dir).glob("*.dcm")):
        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        total += int(getattr(ds, "NumberOfFrames", 1))
    return total


def lifecycle_state(log_path):
    text = log_path.read_text(errors="replace")
    return {
        "startup": "LIFECYCLE stage=startup" in text,
        "ready": "LIFECYCLE stage=ready" in text,
        "shutdown": "LIFECYCLE stage=shutdown" in text,
        "startup_lines": [l for l in text.splitlines() if "LIFECYCLE stage=startup" in l],
        "ready_lines": [l for l in text.splitlines() if "LIFECYCLE stage=ready" in l],
        "shutdown_lines": [l for l in text.splitlines() if "LIFECYCLE stage=shutdown" in l],
    }


# ------------------------------------------------------------- K1/K2/K3 ----

def k1_mid_inference_kill(args, siu, ctx, asserts):
    """SIGKILL while inference is in flight (stage dir does not exist yet)."""
    _log("--- K1: SIGKILL mid-inference ---")
    out_dir = PAYLOADS / "out-kill-k1"
    stage = out_dir.parent / (out_dir.name + f".tmp-{siu}")
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)

    d = Daemon(args.gpu, args.port, PAYLOADS, "k1")
    d.wait_idle(args.port)
    t0 = time.monotonic()
    client = subprocess.Popen(
        [VENV_PY, str(CLIENT), "process", siu, str(PAYLOADS / siu), str(out_dir),
         "--port", str(args.port), "--deadline", "900"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        # The organs-part inference TIMING line is emitted at the END of the
        # first of five inference stages -> inference is provably in flight.
        wait_s = wait_log_marker(
            d.log_path, '"operator": "inference_3d_fullres_organs"', timeout=900)
        kill_at = round(time.monotonic() - t0, 1)
        # Pitfall 4: the staging dir appears only at write time (~tens of
        # seconds later). At the kill moment it must be ABSENT.
        stage_present = stage.is_dir()
        d.kill_process_group(signal.SIGKILL)
        try:
            client.wait(timeout=60)
        except subprocess.TimeoutExpired:
            client.kill()
        d.proc.wait(timeout=30)
        time.sleep(5)  # driver/GPU teardown settle before the GPU snapshot
    finally:
        d.shutdown(term_first=False)

    gpu_post = nvidia_smi()
    final_files = count_files(out_dir)
    stage_files = count_files(stage)
    lc = lifecycle_state(d.log_path)
    # NOTE: the plan's K1 contract allows the staging sibling to exist at
    # kill time (it is the by-construction partial-work location) — its
    # absence here is a timing detail of the 0.5 s log-poll granularity, so
    # it is RECORDED, not asserted.
    a = {
        "k1_zero_files_at_final_output_path": final_files == 0,
        "k1_lifecycle_startup_present": lc["startup"],
        "k1_lifecycle_ready_present": lc["ready"],
        "k1_lifecycle_no_shutdown": not lc["shutdown"],
        "k1_gpu1_freed": gpu_post.get(args.gpu, 1 << 30) <= GPU_FREE_LIMIT_MB,
    }
    for k, v in a.items():
        asserts[k] = v
    _log(f"K1 kill at t+{kill_at}s (marker at +{wait_s}s); final_files={final_files} "
         f"stage_present={stage_present} gpu1={gpu_post.get(args.gpu)} MiB")

    # ---- clean restart + idempotent re-submit of the SAME uid ----
    d2 = Daemon(args.gpu, args.port, PAYLOADS, "k1-resub")
    d2.wait_idle(args.port)
    res = client_process(siu, PAYLOADS / siu, out_dir, args.port)
    rj = res["json"] or {}
    _, err = wait_for_idle(args.port, POST_STUDY_IDLE_TIMEOUT_S, "K1 re-submit")
    n_seg, n_sr = count_dcm(out_dir / "SEG"), count_dcm(out_dir / "SR")
    n_seg_frames = seg_frame_count(out_dir / "SEG")
    stage_left = stage.is_dir()
    a2 = {
        "k1_restart_idle": err is None,
        "k1_resubmit_ok": rj.get("ok") is True and rj.get("status") == "OK",
        "k1_resubmit_complete_seg": n_seg >= 1,
        "k1_resubmit_complete_sr": n_sr >= 1,
        "k1_resubmit_seg_frames_4914": n_seg_frames == EXPECTED_SEG_FRAMES,
        "k1_no_stale_stage_after_success": not stage_left,
    }
    for k, v in a2.items():
        asserts[k] = v
    _log(f"K1 re-submit: rc={res['rc']} ok={rj.get('ok')} SEG={n_seg} SR={n_sr} "
         f"stage_left={stage_left} idle_err={err!r}")
    d2.shutdown()
    return {
        "kill_at_s": kill_at, "log_marker_wait_s": wait_s,
        "final_files_at_kill": final_files, "stage_present_at_kill": stage_present,
        "stage_files_at_kill": stage_files,
        "gpu1_post_kill_mib": gpu_post.get(args.gpu),
        "lifecycle": {k: lc[k] for k in ("startup", "ready", "shutdown")},
        "resubmit": {"rc": res["rc"], "json": rj, "n_seg": n_seg, "n_sr": n_sr,
                     "n_seg_frames": n_seg_frames,
                     "stage_left": stage_left, "idle_err": err},
        "log_k1": str(d.log_path), "log_k1_resub": str(d2.log_path),
    }


def k2_mid_write_kill(args, siu, ctx, asserts):
    """SIGKILL the instant the staging dir appears (the write window)."""
    _log("--- K2: SIGKILL mid-write window ---")
    out_dir = PAYLOADS / "out-kill-k2"
    stage = out_dir.parent / (out_dir.name + f".tmp-{siu}")
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)

    d = Daemon(args.gpu, args.port, PAYLOADS, "k2")
    d.wait_idle(args.port)
    client = subprocess.Popen(
        [VENV_PY, str(CLIENT), "process", siu, str(PAYLOADS / siu), str(out_dir),
         "--port", str(args.port), "--deadline", "900"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        stage_wait_s, stage_files = wait_stage_dir(stage, timeout=900, interval=0.05)
        if stage_wait_s is None:
            raise RuntimeError("K2: staging dir never appeared in 900 s")
        d.kill_process_group(signal.SIGKILL)
        try:
            client.wait(timeout=60)
        except subprocess.TimeoutExpired:
            client.kill()
        d.proc.wait(timeout=30)
        time.sleep(5)
    finally:
        d.shutdown(term_first=False)

    gpu_post = nvidia_smi()
    final_files = count_files(out_dir)
    stage_alive = stage.is_dir()
    stage_files_now = count_files(stage)
    lc = lifecycle_state(d.log_path)
    a = {
        "k2_zero_files_at_final_output_path": final_files == 0,
        "k2_stale_stage_survives_kill": stage_alive,
        "k2_lifecycle_no_shutdown": not lc["shutdown"],
        "k2_gpu1_freed": gpu_post.get(args.gpu, 1 << 30) <= GPU_FREE_LIMIT_MB,
    }
    for k, v in a.items():
        asserts[k] = v
    _log(f"K2: stage appeared at +{stage_wait_s}s (files={stage_files}); after kill "
         f"final_files={final_files} stage_alive={stage_alive} ({stage_files_now} files)")

    # ---- restart -> admission purges the stale stage -> complete re-publish
    d2 = Daemon(args.gpu, args.port, PAYLOADS, "k2-resub")
    d2.wait_idle(args.port)
    res = client_process(siu, PAYLOADS / siu, out_dir, args.port)
    rj = res["json"] or {}
    _, err = wait_for_idle(args.port, POST_STUDY_IDLE_TIMEOUT_S, "K2 re-submit")
    n_seg, n_sr = count_dcm(out_dir / "SEG"), count_dcm(out_dir / "SR")
    n_seg_frames = seg_frame_count(out_dir / "SEG")
    stage_left = stage.is_dir()
    purge_logged = "purged stale stage" in d2.log_text()
    a2 = {
        "k2_restart_idle": err is None,
        "k2_resubmit_ok": rj.get("ok") is True and rj.get("status") == "OK",
        "k2_resubmit_complete_seg": n_seg >= 1,
        "k2_resubmit_complete_sr": n_sr >= 1,
        "k2_resubmit_seg_frames_4914": n_seg_frames == EXPECTED_SEG_FRAMES,
        "k2_stale_stage_purged_at_admission": not stage_left,
        "k2_purge_logged": purge_logged,
    }
    for k, v in a2.items():
        asserts[k] = v
    _log(f"K2 re-submit: rc={res['rc']} ok={rj.get('ok')} SEG={n_seg} SR={n_sr} "
         f"stage_left={stage_left} purge_logged={purge_logged} idle_err={err!r}")
    d2.shutdown()
    return {
        "stage_wait_s": stage_wait_s, "stage_files_at_detection": stage_files,
        "final_files_at_kill": final_files, "stage_alive_after_kill": stage_alive,
        "stage_files_after_kill": stage_files_now,
        "gpu1_post_kill_mib": gpu_post.get(args.gpu),
        "lifecycle": {k: lc[k] for k in ("startup", "ready", "shutdown")},
        "resubmit": {"rc": res["rc"], "json": rj, "n_seg": n_seg, "n_sr": n_sr,
                     "n_seg_frames": n_seg_frames,
                     "stage_left": stage_left, "purge_logged": purge_logged,
                     "idle_err": err},
        "log_k2": str(d.log_path), "log_k2_resub": str(d2.log_path),
    }


def k3_sigint_graceful(args, ctx, asserts):
    """SIGINT the dev daemon: must exit 130 WITH the shutdown line."""
    _log("--- K3: SIGINT graceful shutdown ---")
    d = Daemon(args.gpu, args.port, PAYLOADS, "k3")
    d.wait_idle(args.port)
    d.kill_process_group(signal.SIGINT)
    try:
        rc = d.proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        rc = None
        d.shutdown()
    time.sleep(2)
    gpu_post = nvidia_smi()
    lc = lifecycle_state(d.log_path)
    a = {
        "k3_exit_code_130": rc == 130,
        "k3_shutdown_line_present": lc["shutdown"],
        "k3_shutdown_reason_interrupt": any("reason=interrupt" in l for l in lc["shutdown_lines"]),
        "k3_gpu1_freed": gpu_post.get(args.gpu, 1 << 30) <= GPU_FREE_LIMIT_MB,
    }
    for k, v in a.items():
        asserts[k] = v
    _log(f"K3: rc={rc} shutdown_lines={lc['shutdown_lines']} "
         f"gpu1={gpu_post.get(args.gpu)} MiB")
    return {"exit_code": rc, "lifecycle": lc, "gpu1_post_sigint_mib": gpu_post.get(args.gpu),
            "log_k3": str(d.log_path)}


# -------------------------------------------------------------------- main --

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1,
                        help="GPU index (must be 1; GPU 0 busy, 4-7 = vLLM)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.gpu in VLLM_GPUS:
        sys.exit(f"ERROR: --gpu {args.gpu} refused — GPUs 4-7 run a persistent "
                 "vLLM service and are NEVER touched.")
    if args.gpu != 1:
        _log(f"WARNING: --gpu {args.gpu} is not the designated GPU 1 "
             "(GPU 0 has a ~20,303 MiB resident user process).")
    if WORK_ROOT != Path("/raid/tmp/v60-p59-crash"):
        sys.exit("ERROR: work root changed — staging refused outside /raid/tmp/v60-p59-crash/")

    gpu_pre = preflight(args.gpu, args.port)
    siu = stage_study(PAYLOADS)
    _log(f"study uid={siu}")

    ctx = {"gpu": args.gpu, "port": args.port, "uid": siu}
    asserts = {}
    item_results = {}

    daemons = []
    try:
        item_results["k1"] = k1_mid_inference_kill(args, siu, ctx, asserts)
        item_results["k2"] = k2_mid_write_kill(args, siu, ctx, asserts)
        item_results["k3"] = k3_sigint_graceful(args, ctx, asserts)
    except Exception:
        traceback.print_exc()
        asserts.setdefault("harness_unexpected_error", False)

    # item verdicts
    item_pass = {}
    item_pass["K1"] = all(v for k, v in asserts.items() if k.startswith("k1_"))
    item_pass["K2"] = all(v for k, v in asserts.items() if k.startswith("k2_"))
    item_pass["K3"] = all(v for k, v in asserts.items() if k.startswith("k3_"))

    n_pass = sum(1 for v in item_pass.values() if v)
    verdict = f"KILL-PROBE: {n_pass}/3 PASS"

    gpu_post = nvidia_smi()
    (LOG_DIR / "post-nvidia-smi.txt").write_text(sh(["nvidia-smi"]).stdout)
    evidence = {
        "verdict": verdict, "gpu": args.gpu, "port": args.port, "uid": siu,
        "gpu_pre": gpu_pre, "gpu_post": gpu_post,
        "gpus47_unchanged": all(gpu_post.get(g) == gpu_pre.get(g) for g in VLLM_GPUS),
        "items": item_pass, "asserts": asserts,
        "k1": item_results.get("k1"), "k2": item_results.get("k2"), "k3": item_results.get("k3"),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ev_path = EVIDENCE_DIR / "kill_probe.json"
    ev_path.write_text(json.dumps(evidence, indent=2))

    for name in ("K1", "K2", "K3"):
        _log(f"{name}: {'PASS' if item_pass[name] else 'FAIL'}")
    _log("=" * 72)
    _log(verdict)
    _log("=" * 72)
    _log(f"evidence: {ev_path}")
    return 0 if n_pass == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
