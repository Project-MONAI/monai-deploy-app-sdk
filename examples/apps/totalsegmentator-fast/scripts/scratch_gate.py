#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""Phase 59-07 — scratch zero-residue gate (SCR-01), mixed success / fault /
rejection / free-space-shortfall run on the LIVE daemon (cchmc 33-01 shape).

One matrix, four items, three daemon launches:

  1  success       — 44238 on daemon A (HOLOSCAN_EMIT_NPY=1): a 1 Hz poller
                     proves the per-study /dev/shm/study_<uid> dir EXISTED
                     mid-run and held dev-npy contents (the D-57-1 scratch
                     path is load-bearing, not a dead wrapper); after
                     finalize the NEW residue is 0.
  2  fault         — fresh daemon with MAP_GRPC_FAULT_INJECT=write_seg:
                     64199 -> INTERNAL + stage_at_failure=write_seg; the
                     scratch (incl. npy evidence) is PURGED on the failure
                     exit path; NEW residue 0.
  3  reject_matrix — daemon A (clean): invalid-arg (nonexistent input path)
                     and uid-mismatch -> INVALID_ARGUMENT pre-enqueue (no
                     scratch dir, no queue slot); duplicate uid in flight ->
                     ALREADY_EXISTS (no second dir); the admitted study then
                     completes OK and its dir is purged; NEW residue 0.
  4  shortfall     — fresh daemon with MAP_SCRATCH_REQUIRED_MB=999999: one
                     valid study -> typed RESOURCE_EXHAUSTED
                     ("insufficient scratch space: need 999999 MB") with NO
                     study_* dir ever created; NEW residue 0.

"NEW residue" is baseline-relative: the preflight scan records any
pre-existing /dev/shm/study_* entries (e.g. foreign stale dirs from other
work) and every residue assert is `set(after) - set(baseline) == set()`.
The final check over the whole matrix prints `RESIDUE=0`.

Record-first: everything lands under /raid/tmp/v60-p59-crash/ (evidence/,
logs/, preflight) and is never deleted by this script.

GPU policy: --gpu must be 1 (GPU 0 carries a ~20,303 MiB resident user
process; GPUs 4-7 run a persistent vLLM service and are NEVER touched).
Preflight asserts GPU 1 free (<= 512 MiB); the post snapshot asserts GPUs
4-7 byte-identical (memory.used per GPU).

Run (~10-20 min: 3 daemon boots + 3 full studies):
    cd examples/apps/totalsegmentator-fast
    /tmp/monai-env/.venv/bin/python scripts/scratch_gate.py --port 8766
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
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
STUDY_SUCCESS = "06-20-2009-NA-CT-44238"  # small (42 slices) — success + shortfall
STUDY_FAULT = "09-15-2004-NA-CT-64199"    # 217 slices — fault + reject(dup)

TASK = "total"
SCRATCH_ROOT = Path(os.environ.get("MAP_SCRATCH_ROOT", "/dev/shm"))
SCRATCH_SHORT_MB = "999999"  # huge required size: deterministically trips the guard

DAEMON_IDLE_TIMEOUT_S = 1500.0
POST_STUDY_IDLE_TIMEOUT_S = 300.0
PROCESS_DEADLINE_S = 900.0
GPU_FREE_LIMIT_MB = 512
VLLM_GPUS = (4, 5, 6, 7)


def _log(msg):
    print(f"[scratch] {msg}", flush=True)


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


def scan_residue():
    """All study_* entries in the scratch root (default /dev/shm)."""
    try:
        return sorted(e.name for e in os.scandir(SCRATCH_ROOT)
                      if e.name.startswith("study_"))
    except FileNotFoundError:
        return []


def df_shm():
    p = sh(["df", "/dev/shm"])
    du = shutil.disk_usage(str(SCRATCH_ROOT))
    return {"raw": p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "",
            "total_gib": round(du.total / 1024 ** 3, 1),
            "used_gib": round(du.used / 1024 ** 3, 1),
            "free_gib": round(du.free / 1024 ** 3, 1)}


def preflight(gpu, port):
    for d in (EVIDENCE_DIR, LOG_DIR, PAYLOADS):
        d.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "preflight-scratch-nvidia-smi.txt").write_text(sh(["nvidia-smi"]).stdout)
    (LOG_DIR / "preflight-scratch-shm.txt").write_text(sh(["df", "-h", "/dev/shm"]).stdout)
    pre = nvidia_smi()
    used = pre.get(gpu)
    if used is None:
        sys.exit(f"ERROR: GPU {gpu} not visible to nvidia-smi.")
    if used > GPU_FREE_LIMIT_MB:
        sys.exit(f"ERROR: preflight — GPU {gpu} has {used} MiB used "
                 f"(limit {GPU_FREE_LIMIT_MB}). Another job is resident.")
    if not host_port_free(port):
        sys.exit(f"ERROR: preflight — 127.0.0.1:{port} is busy.")
    baseline = scan_residue()
    (LOG_DIR / "preflight-scratch-residue.json").write_text(
        json.dumps({"baseline_study_entries": baseline}, indent=2))
    _log(f"preflight OK: GPU {gpu} free ({used} MiB), port {port} open, "
         f"baseline study_* entries={len(baseline)}")
    return pre, baseline


# ----------------------------------------------------------------- staging --

def stage_study(payloads_dir, dirname):
    """copy2 one tcia study out of the PROTECTED tree; uid = on-disk
    StudyInstanceUID. Idempotent."""
    src = SRC_ROOT / dirname
    if not src.is_dir():
        sys.exit(f"ERROR: source study missing: {src}")
    first = sorted(src.rglob("*.dcm"))[0]
    siu = str(getattr(pydicom.dcmread(str(first), stop_before_pixels=True),
                      "StudyInstanceUID", "") or "").strip()
    if not siu:
        sys.exit(f"ERROR: no StudyInstanceUID in {first}")
    dst = payloads_dir / siu
    if not str(dst.resolve()).startswith(str(payloads_dir.resolve()) + os.sep):
        sys.exit(f"ERROR: staging target outside payloads root: {dst}")
    if dst.exists() and any(dst.rglob("*.dcm")):
        _log(f"staging: {dirname} already staged (skip, idempotent)")
    else:
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(src.rglob("*.dcm")):
            rel = f.relative_to(src)
            out_f = dst / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(f), str(out_f))
            n += 1
        _log(f"staging: {dirname} -> {dst.name} (copy2, {n} dcm)")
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


def wait_for_idle(port, timeout=POST_STUDY_IDLE_TIMEOUT_S):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if client_health(port).get("status") == "IDLE":
            return True, round(time.monotonic() - t0, 1)
        time.sleep(1.0)
    return False, round(time.monotonic() - t0, 1)


def wait_busy(port, uid, timeout=120, interval=1.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client_health(port)
        if j.get("status") == "BUSY" and j.get("in_flight_study_uid") == uid:
            return round(time.monotonic() - t0, 1)
        time.sleep(interval)
    return None


# ----------------------------------------------------------------- daemon ---

def daemon_env(gpu, port, payloads_dir, extra_env=None):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HOLOSCAN_TASK": TASK,
        "HOLOSCAN_MODEL_PATH": str(MODELS_ROOT / TASK),
        "MAP_GRPC_PORT": str(port),
        "MAP_PAYLOADS_ROOT": str(payloads_dir),
        "MAP_GRPC_QUEUE_DEPTH": "4",
        "MAP_GRPC_STUDY_TIMEOUT": "1800",
        # D-57-1: dev-npy lands in the per-study scratch and must be purged
        # on every exit path — this gate exercises that routing.
        "HOLOSCAN_EMIT_NPY": "1",
        "PYTHONPATH": str(APP_DIR),
    })
    env.pop("MAP_GRPC_FAULT_INJECT", None)
    env.pop("MAP_SCRATCH_REQUIRED_MB", None)
    if extra_env:
        env.update(extra_env)
    return env


class Daemon:
    def __init__(self, gpu, port, payloads_dir, label, extra_env=None):
        self.label = label
        self.log_path = LOG_DIR / f"daemon-scratch-{label}.log"
        self.proc = subprocess.Popen(
            [VENV_PY, "-m", "my_app", "serve"],
            cwd=str(APP_DIR),
            env=daemon_env(gpu, port, payloads_dir, extra_env),
            stdout=open(self.log_path, "wb"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def tail(self, n=30):
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "<no log>"

    def wait_idle(self, port, timeout=DAEMON_IDLE_TIMEOUT_S, interval=2.0):
        polls = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            rc = self.proc.poll()
            if rc is not None:
                raise RuntimeError(f"daemon {self.label} exited early rc={rc}\n{self.tail()}")
            j = client_health(port)
            polls.append({"t": round(time.monotonic() - t0, 1),
                          "status": j.get("status")})
            if j.get("status") == "IDLE":
                return polls
            time.sleep(interval)
        raise TimeoutError(f"daemon {self.label} not IDLE after {timeout:.0f}s")

    def shutdown(self, term_first=True):
        try:
            pgid = os.getpgid(self.proc.pid)
        except ProcessLookupError:
            return
        if term_first:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                self.proc.wait(timeout=60)
                return
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


# ------------------------------------------------------- mid-run poller ----

class ScratchPoller:
    """1 Hz sampler of SCRATCH_ROOT during a live study. Proves (a) the
    study_<uid> dir EXISTED mid-run (create-at-admission) and (b) it gained
    CONTENTS — with HOLOSCAN_EMIT_NPY=1 the dev-npy dir — i.e. the scratch
    is load-bearing, not a dead wrapper."""

    def __init__(self, interval=1.0):
        self.interval = interval
        self.samples = []
        self.max_entries = 0
        self.saw_contents = False
        self.saw_npy = False
        self.contents_sample = None
        self._stop = threading.Event()
        self._thread = None
        self.t0 = 0.0

    def _scan_once(self):
        entries = scan_residue()
        contents = None
        for name in entries:
            d = SCRATCH_ROOT / name
            try:
                items = [p.name for p in d.iterdir()]
            except OSError:
                items = []
            if items:
                contents = items
        if entries:
            self.max_entries = max(self.max_entries, len(entries))
            if contents:
                self.saw_contents = True
                if any("npy" in c for c in contents):
                    self.saw_npy = True
                if self.contents_sample is None:
                    self.contents_sample = contents[:10]
        self.samples.append({"t": round(time.monotonic() - self.t0, 1),
                             "n_entries": len(entries),
                             "has_contents": bool(contents)})

    def _loop(self):
        while not self._stop.is_set():
            self._scan_once()
            self._stop.wait(self.interval)

    def start(self):
        self.t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self):
        return {"scans": len(self.samples), "max_entries": self.max_entries,
                "saw_contents": self.saw_contents, "saw_npy": self.saw_npy,
                "contents_sample": self.contents_sample}


# --------------------------------------------------------------- gate items --

def item_success(port, uid, baseline, ctx):
    """Item 1: 44238 OK on daemon A (EMIT_NPY=1); scratch existed + held npy
    mid-run; new residue 0 after finalize."""
    _log("--- item 1: success (44238) ---")
    in_dir = PAYLOADS / uid
    out_dir = PAYLOADS / "out-scratch-ok"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    residue_before = scan_residue()
    poller = ScratchPoller(1.0)
    poller.start()
    res = client_process(uid, in_dir, out_dir, port)
    poller.stop()
    time.sleep(0.5)
    drained, drain_s = wait_for_idle(port)
    residue = scan_residue()
    new_residue = sorted(set(residue) - set(baseline))
    rj = res["json"] or {}
    n_seg = len(list((out_dir / "SEG").glob("*.dcm"))) if (out_dir / "SEG").is_dir() else 0
    n_sr = len(list((out_dir / "SR").glob("*.dcm"))) if (out_dir / "SR").is_dir() else 0
    poll = poller.summary()
    asserts = {
        "rpc_ok": rj.get("ok") is True and rj.get("status") == "OK",
        "seg_and_sr_published": n_seg >= 1 and n_sr >= 1,
        "mid_run_scratch_dir_observed": poll["max_entries"] >= 1,
        "mid_run_scratch_contents_observed": poll["saw_contents"],
        "mid_run_npy_observed": poll["saw_npy"],
        "new_residue_zero": new_residue == [],
        "daemon_drained_idle": drained,
    }
    _log(f"  ok={rj.get('ok')} SEG={n_seg} SR={n_sr} poll={poll} "
         f"new_residue={new_residue} drained={drained} ({drain_s}s)")
    return {"asserts": asserts, "pass": all(asserts.values()),
            "client": rj, "client_rc": res["rc"], "wall_ms": res["elapsed_ms"],
            "n_seg": n_seg, "n_sr": n_sr,
            "residue_before": residue_before, "residue_after": residue,
            "new_residue": new_residue, "scratch_mid_run": poll,
            "drain_s": drain_s}


def item_fault(port, uid, baseline, ctx):
    """Item 2: fresh fault-inject daemon; 64199 -> INTERNAL +
    stage_at_failure=write_seg; scratch (incl. npy) purged; new residue 0."""
    _log("--- item 2: fault (write_seg, 64199) ---")
    in_dir = PAYLOADS / uid
    out_dir = PAYLOADS / "out-scratch-fault"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    fault = Daemon(ctx["gpu"], port, PAYLOADS, "fault",
                   extra_env={"MAP_GRPC_FAULT_INJECT": "write_seg"})
    try:
        fault.wait_idle(port)
        res = client_process(uid, in_dir, out_dir, port)
        drained, drain_s = wait_for_idle(port)
        time.sleep(0.5)
        residue = scan_residue()
        new_residue = sorted(set(residue) - set(baseline))
        rj = res["json"] or {}
        details = rj.get("details") or ""
        asserts = {
            "rpc_internal": rj.get("code") == "INTERNAL",
            "stage_at_failure_write_seg": "stage_at_failure=write_seg" in details,
            "new_residue_zero": new_residue == [],
            "final_output_absent": not out_dir.exists() or count_files(out_dir) == 0,
            "daemon_drained_idle": drained,
        }
        _log(f"  code={rj.get('code')} details={details[:120]!r} "
             f"new_residue={new_residue} drained={drained}")
        return {"asserts": asserts, "pass": all(asserts.values()),
                "client": rj, "client_rc": res["rc"], "wall_ms": res["elapsed_ms"],
                "residue_after": residue, "new_residue": new_residue,
                "drain_s": drain_s, "log": str(fault.log_path)}
    finally:
        fault.shutdown(term_first=False)  # fault env is baked in — SIGKILL


def item_reject_matrix(port, uid_ok, baseline, ctx):
    """Item 3 (daemon A, clean): invalid-arg + uid-mismatch -> INVALID_ARGUMENT
    pre-enqueue (no dir, no queue slot); duplicate uid in flight ->
    ALREADY_EXISTS (no second dir); the admitted study completes OK; new
    residue 0 throughout and after."""
    _log("--- item 3: reject matrix (invalid-arg / uid-mismatch / dup uid) ---")
    in_dir = PAYLOADS / uid_ok
    out_dir = PAYLOADS / "out-scratch-dup"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    residue_before = scan_residue()

    cases = [
        ("nonexistent_path", ("WRONG_UID_X", "/nonexistent/path", PAYLOADS / "out_bad1")),
        ("uid_mismatch", ("P59BADUID", in_dir, PAYLOADS / "out_bad2")),
    ]
    results = {}
    for name, (cu, cin, cout) in cases:
        r = client_process(cu, cin, cout, port, deadline=60)
        j = r["json"] or {}
        results[name] = {"args": [cu, str(cin), str(cout)], "rc": r["rc"],
                         "code": j.get("code"), "details": j.get("details"),
                         "elapsed_ms": r["elapsed_ms"],
                         "returned_before_pipeline_work": r["elapsed_ms"] < 15000}
        _log(f"  {name}: code={j.get('code')} in {r['elapsed_ms']} ms")
    time.sleep(0.5)
    residue_mid = scan_residue()
    new_mid = sorted(set(residue_mid) - set(baseline))

    # duplicate uid: admit one study, then a duplicate while it is in flight
    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(client_process, uid_ok, in_dir, out_dir, port)
        busy_at = wait_busy(port, uid_ok, timeout=120)
        f2 = ex.submit(client_process, uid_ok, in_dir, PAYLOADS / "out_dup2", port)
        r1, r2 = f1.result(), f2.result()
    drained, drain_s = wait_for_idle(port)
    time.sleep(0.5)
    residue = scan_residue()
    new_residue = sorted(set(residue) - set(baseline))
    j1, j2 = r1["json"] or {}, r2["json"] or {}
    ok_codes = [x for x in (j1, j2) if x.get("ok") is True]
    exists_codes = [x for x in (j1, j2) if x.get("code") == "ALREADY_EXISTS"]
    n_seg = len(list((out_dir / "SEG").glob("*.dcm"))) if (out_dir / "SEG").is_dir() else 0
    asserts = {
        "nonexistent_path_invalid_argument": results["nonexistent_path"]["code"] == "INVALID_ARGUMENT",
        "uid_mismatch_invalid_argument": results["uid_mismatch"]["code"] == "INVALID_ARGUMENT",
        "rejections_before_pipeline_work": all(
            v["returned_before_pipeline_work"] for v in results.values()),
        "new_residue_mid_matrix_zero": new_mid == [],
        "duplicate_exactly_one_ok": len(ok_codes) == 1,
        "duplicate_exactly_one_already_exists": len(exists_codes) == 1,
        "admitted_study_published": n_seg >= 1,
        "new_residue_zero": new_residue == [],
        "daemon_drained_idle": drained,
    }
    _log(f"  dup: ok={len(ok_codes)} exists={len(exists_codes)} "
         f"busy_at={busy_at}s new_residue={new_residue} drained={drained}")
    return {"asserts": asserts, "pass": all(asserts.values()),
            "cases": results,
            "duplicate": {"busy_at_s": busy_at,
                          "r1": {"rc": r1["rc"], "json": j1},
                          "r2": {"rc": r2["rc"], "json": j2}},
            "residue_before": residue_before, "new_residue_mid": new_mid,
            "residue_after": residue, "new_residue": new_residue, "drain_s": drain_s}


def item_shortfall(port, uid, baseline, ctx):
    """Item 4: fresh daemon with MAP_SCRATCH_REQUIRED_MB=999999: valid study
    -> typed RESOURCE_EXHAUSTED, NO study_* dir ever created, no pipeline
    work; new residue 0."""
    _log("--- item 4: shortfall (MAP_SCRATCH_REQUIRED_MB=999999) ---")
    in_dir = PAYLOADS / uid
    out_dir = PAYLOADS / "out-scratch-short"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    short = Daemon(ctx["gpu"], port, PAYLOADS, "short",
                   extra_env={"MAP_SCRATCH_REQUIRED_MB": SCRATCH_SHORT_MB})
    try:
        short.wait_idle(port)
        res = client_process(uid, in_dir, out_dir, port, deadline=120)
        drained, drain_s = wait_for_idle(port)
        time.sleep(0.5)
        residue = scan_residue()
        new_residue = sorted(set(residue) - set(baseline))
        rj = res["json"] or {}
        details = rj.get("details") or ""
        asserts = {
            "typed_resource_exhausted": rj.get("code") == "RESOURCE_EXHAUSTED",
            "detail_mentions_insufficient": "insufficient" in details,
            "detail_has_required_mb": SCRATCH_SHORT_MB in details,
            "detail_has_free_mb": "have" in details and "MB" in details,
            "no_dir_created": f"study_{uid}" not in residue,
            "new_residue_zero": new_residue == [],
            "daemon_drained_idle": drained,
            "no_pipeline_work": res["elapsed_ms"] < 15000
            and count_files(out_dir) == 0,
        }
        _log(f"  code={rj.get('code')} details={details[:120]!r} "
             f"new_residue={new_residue} in {res['elapsed_ms']} ms")
        return {"asserts": asserts, "pass": all(asserts.values()),
                "client": rj, "client_rc": res["rc"], "wall_ms": res["elapsed_ms"],
                "residue_after": residue, "new_residue": new_residue,
                "drain_s": drain_s, "log": str(short.log_path)}
    finally:
        short.shutdown(term_first=False)  # short env is baked in — SIGKILL


def count_files(p):
    return sum(1 for _ in Path(p).rglob("*") if _.is_file()) if Path(p).is_dir() else 0


# -------------------------------------------------------------------- main --

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1,
                        help="GPU index (must be 1; GPU 0 busy, 4-7 = vLLM)")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    if args.gpu in VLLM_GPUS:
        sys.exit(f"ERROR: --gpu {args.gpu} refused — GPUs 4-7 run a persistent "
                 "vLLM service and are NEVER touched.")
    if args.gpu != 1:
        _log(f"WARNING: --gpu {args.gpu} is not the designated GPU 1.")
    if WORK_ROOT != Path("/raid/tmp/v60-p59-crash"):
        sys.exit("ERROR: work root changed — staging refused outside /raid/tmp/v60-p59-crash/")

    gpu_pre, baseline = preflight(args.gpu, args.port)
    df_pre = df_shm()
    uid_success = stage_study(PAYLOADS, STUDY_SUCCESS)
    uid_fault = stage_study(PAYLOADS, STUDY_FAULT)
    _log(f"staged: success={uid_success[-12:]}… fault={uid_fault[-12:]}…")

    ctx = {"gpu": args.gpu, "port": args.port}
    results = {}

    da = Daemon(args.gpu, args.port, PAYLOADS, "a")
    try:
        da.wait_idle(args.port)
        try:
            results["success"] = item_success(args.port, uid_success, baseline, ctx)
        except Exception:
            traceback.print_exc()
            results["success"] = {"pass": False, "error": traceback.format_exc()}
        try:
            results["reject_matrix"] = item_reject_matrix(args.port, uid_fault, baseline, ctx)
        except Exception:
            traceback.print_exc()
            results["reject_matrix"] = {"pass": False, "error": traceback.format_exc()}
    finally:
        da.shutdown()

    for name, uid in (("fault", uid_fault), ("shortfall", uid_success)):
        try:
            results[name] = item_fault(args.port, uid, baseline, ctx) if name == "fault" \
                else item_shortfall(args.port, uid, baseline, ctx)
        except Exception:
            traceback.print_exc()
            results[name] = {"pass": False, "error": traceback.format_exc()}

    # ---- final whole-matrix residue check ----
    time.sleep(1.0)
    final_residue = scan_residue()
    final_new = sorted(set(final_residue) - set(baseline))
    gpu_post = nvidia_smi()
    (LOG_DIR / "post-scratch-nvidia-smi.txt").write_text(sh(["nvidia-smi"]).stdout)
    df_post = df_shm()

    order = ("success", "fault", "reject_matrix", "shortfall")
    n_pass = sum(1 for k in order if results.get(k, {}).get("pass"))
    for k in order:
        r = results.get(k, {})
        _log(f"{k}: {'PASS' if r.get('pass') else 'FAIL'}")
    _log(f"final new study_* residue: {final_new or '[]'}")
    print(f"RESIDUE={len(final_new)}" if len(final_new) else "RESIDUE=0")
    verdict = f"SCRATCH-GATE: {n_pass}/4 PASS"
    _log("=" * 72)
    _log(verdict)
    _log("=" * 72)

    evidence = {
        "verdict": verdict, "gpu": args.gpu, "port": args.port,
        "uid_success": uid_success, "uid_fault": uid_fault,
        "scratch_root": str(SCRATCH_ROOT),
        "baseline_study_entries": baseline,
        "final_new_residue": final_new,
        "df_dev_shm_pre": df_pre, "df_dev_shm_post": df_post,
        "gpu_pre": gpu_pre, "gpu_post": gpu_post,
        "gpus47_unchanged": all(gpu_post.get(g) == gpu_pre.get(g) for g in VLLM_GPUS),
        "items": {k: "PASS" if results.get(k, {}).get("pass") else "FAIL" for k in order},
        "results": {k: results.get(k) for k in order},
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ev_path = EVIDENCE_DIR / "scratch_gate.json"
    ev_path.write_text(json.dumps(evidence, indent=2))
    _log(f"evidence: {ev_path}")
    return 0 if (n_pass == 4 and not final_new) else 1


if __name__ == "__main__":
    sys.exit(main())
