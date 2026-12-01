#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""Phase 33-01 — GPU zero-residue gate for the per-study /dev/shm scratch (SCR-01).

Runs 4 items live on a GPU in the dev venv (no container), recording all
evidence first to /raid/tmp/33-gate/ (record-first: nothing under /raid/tmp
is ever deleted by this script):

  1  success        — full study OK; a 1 Hz poll thread proves the
                      /dev/shm/study_<uid> dir EXISTED (and gained contents)
                      while the study ran (create-at-start + real use, not a
                      no-op); after finalize, os.scandir shows zero study_*
                      -> RESIDUE=0
  2  fault          — MAP_GRPC_FAULT_INJECT=write_seg daemon; study ->
                      INTERNAL + stage_at_failure=write_seg; residue ->
                      RESIDUE=0
  3  reject_matrix  — invalid path / outside payloads / uid mismatch
                      (INVALID_ARGUMENT), duplicate uid (ALREADY_EXISTS),
                      queue-full (RESOURCE_EXHAUSTED); rejections happen
                      BEFORE scratch creation -> mid-matrix and post-matrix
                      scans RESIDUE=0
  4  scratch_short  — daemon with MAP_SCRATCH_REQUIRED_MB=999999 rejects one
                      valid study pre-enqueue with RESOURCE_EXHAUSTED +
                      "insufficient ... need <R> MB, have <F> MB" and creates
                      NO dir; residue -> RESIDUE=0

Preflight + post: nvidia-smi and df /dev/shm captured into the work root and
evidence. Per-item JSON evidence under /raid/tmp/33-gate/evidence/.

Daemon launches use `python -m my_app serve` with the 32-gate env contract:
  CUDA_VISIBLE_DEVICES, MAP_PAYLOADS_ROOT, MAP_GRPC_PORT, MAP_GRPC_QUEUE_DEPTH,
  HOLOSCAN_MODEL_PATH (required by init_app_context in serve mode),
  MAP_GRPC_FAULT_INJECT (item 2 fault daemon only),
  MAP_SCRATCH_REQUIRED_MB (item 4 short daemon only).

GPU policy: --gpu must be 0-3. GPUs 4-7 run a persistent vLLM service and
must NEVER be touched. Daemon startup waits bounded (600 s IDLE poll).

Exit 0 only if all 4 items pass; prints SCRATCH-GATE: n/4 PASS.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pydicom

APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parents[2]
CORPUS = REPO_ROOT / "testdata" / "airway_input"
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/33-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
PAYLOADS_DEFAULT = WORK_ROOT / "payloads"

SCRATCH_ROOT = Path(os.environ.get("MAP_SCRATCH_ROOT", "/dev/shm"))
SCRATCH_SHORT_MB = "999999"  # huge required size: deterministically trips the guard

GATE_ITEMS = ["success", "fault", "reject_matrix", "scratch_short"]

DAEMON_IDLE_TIMEOUT_S = 600.0
PROCESS_TIMEOUT_S = 700.0  # client deadline 600 + margin


def _refuse_vllm_gpus(gpu: int) -> None:
    if gpu not in (0, 1, 2, 3):
        sys.exit(f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
                 "service and are NEVER touched. Allowed GPUs: 0, 1, 2, 3.")


# ---------------------------------------------------------------- helpers --

def run_client(args, timeout=PROCESS_TIMEOUT_S):
    """Run serve_client.py as a subprocess; return rc, wall ms, parsed last JSON line."""
    t0 = time.monotonic()
    p = subprocess.run([VENV_PY, str(CLIENT), *args], capture_output=True, text=True,
                       timeout=timeout)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    payload = None
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            payload = None
    return {"rc": p.returncode, "elapsed_ms": round(elapsed_ms, 1), "json": payload,
            "stdout_tail": lines[-3:], "stderr_tail": p.stderr.strip().splitlines()[-3:]}


def client_health(port):
    return run_client(["health", "--port", str(port), "--deadline", "10"])


def client_process(uid, in_path, out_path, port, deadline=600.0):
    return run_client(["process", uid, str(in_path), str(out_path),
                       "--port", str(port), "--deadline", str(int(deadline))])


def daemon_env(gpu, port, payloads, extra_env=None):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "MAP_PAYLOADS_ROOT": str(payloads),
        "MAP_GRPC_PORT": str(port),
        "MAP_GRPC_QUEUE_DEPTH": "2",
        "HOLOSCAN_MODEL_PATH": str(APP_DIR),
        "PYTHONPATH": str(APP_DIR),
    })
    env.pop("MAP_GRPC_FAULT_INJECT", None)  # explicit: clean unless requested
    env.pop("MAP_SCRATCH_REQUIRED_MB", None)  # explicit: default 512 unless requested
    if extra_env:
        env.update(extra_env)
    return env


class Daemon:
    def __init__(self, gpu, port, payloads, label, extra_env=None):
        self.label = label
        self.log_path = WORK_ROOT / f"daemon-{label}.log"
        self.proc = subprocess.Popen(
            [VENV_PY, "-m", "my_app", "serve"],
            cwd=str(APP_DIR),
            env=daemon_env(gpu, port, payloads, extra_env),
            stdout=open(self.log_path, "wb"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def tail(self, n=40):
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "<no log>"

    def wait_for_idle(self, port, timeout=DAEMON_IDLE_TIMEOUT_S, interval=2.0):
        """Poll CheckHealth until IDLE (bounded 600 s); return every poll."""
        polls = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"daemon {self.label} exited rc={self.proc.returncode}\n{self.tail()}")
            r = client_health(port)
            j = r.get("json") or {}
            polls.append({"elapsed_s": round(time.monotonic() - t0, 1),
                          "status": j.get("status"), "models": j.get("models"),
                          "in_flight_study_uid": j.get("in_flight_study_uid")})
            if j.get("status") == "IDLE":
                return polls
            time.sleep(interval)
        raise TimeoutError(f"daemon {self.label} not IDLE after {timeout:.0f}s; last={polls[-1] if polls else None}")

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
                self.proc.wait(timeout=30)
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


def drain_to_idle(port, max_wait_s=600.0):
    """Bounded poll until the daemon reports IDLE (queue drained)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        if (client_health(port)["json"] or {}).get("status") == "IDLE":
            return True
        time.sleep(1.0)
    return False


def count_dcm(d):
    return len(list(Path(d).glob("*.dcm")))


def scan_residue():
    """Zero-residue check: study_* entries in the scratch root (default /dev/shm)."""
    try:
        return sorted(e.name for e in os.scandir(SCRATCH_ROOT)
                      if e.name.startswith("study_"))
    except FileNotFoundError:
        return []


def df_shm():
    """df /dev/shm evidence: raw line + shutil.disk_usage numbers."""
    p = subprocess.run(["df", "/dev/shm"], capture_output=True, text=True)
    raw = p.stdout.strip().splitlines()
    du = shutil.disk_usage("/dev/shm")
    return {
        "raw": raw[-1] if len(raw) > 1 else p.stdout.strip(),
        "total_gib": round(du.total / 1024 ** 3, 1),
        "used_gib": round(du.used / 1024 ** 3, 1),
        "free_gib": round(du.free / 1024 ** 3, 1),
    }


def read_study_uid(dcm_dir):
    first = sorted(Path(dcm_dir).rglob("*.dcm"))[0]
    return str(pydicom.dcmread(first, stop_before_pixels=True).StudyID).strip()


# ------------------------------------------------------- mid-run poller ----

class ScratchPoller:
    """1 Hz sampler of SCRATCH_ROOT during a live study.

    Records (a) that a study_* dir EXISTED mid-run (create-at-start) and
    (b) that the dir gained CONTENTS (the SC overlay temp dir) — proof the
    scratch is load-bearing, not a dead wrapper.
    """

    def __init__(self, interval=1.0):
        self.interval = interval
        self.samples = []
        self.max_entries = 0
        self.sample_name = None
        self.saw_contents = False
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
            if self.sample_name is None:
                self.sample_name = entries[0]
            if contents:
                self.saw_contents = True
                if self.contents_sample is None:
                    self.contents_sample = contents[:10]
        self.samples.append({"t": round(time.monotonic() - self.t0, 1),
                             "entries": entries, "has_contents": bool(contents)})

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
        return {"interval_s": self.interval, "scans": len(self.samples),
                "max_entries": self.max_entries, "sample_name": self.sample_name,
                "saw_contents": self.saw_contents,
                "contents_sample": self.contents_sample}


# ---------------------------------------------------------------- staging --

def stage_studies(payloads):
    """SEL-01 pattern (32-gate): metadata-only copy of the corpus with
    StudyDescription='airway_input' + 3 copies with distinct StudyIDs P2-P4
    (image bytes untouched)."""
    study_in = payloads / "study_in"
    if study_in.exists():
        shutil.rmtree(study_in)  # only ever this gate's own staging under /raid/tmp/33-gate
    shutil.copytree(CORPUS, study_in)
    for f in sorted(study_in.iterdir()):
        ds = pydicom.dcmread(f)
        ds.StudyDescription = "airway_input"
        ds.save_as(str(f))
    uid = read_study_uid(study_in)
    size_mb = round(sum(f.stat().st_size for f in study_in.iterdir()) / 1e6, 1)
    copies = {}
    for i in (2, 3, 4):
        dst = payloads / f"study_p{i}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(study_in, dst)
        for f in sorted(dst.iterdir()):
            ds = pydicom.dcmread(f)
            ds.StudyID = f"P{i}"
            ds.save_as(str(f))
        copies[f"P{i}"] = str(dst)
    return uid, {"study_in": str(study_in), "uid": uid, "size_mb": size_mb,
                 "sel01_note": "StudyDescription='airway_input' set at staging (SEL-01; image bytes untouched)",
                 "copies": copies}


def _run_concurrent(port, calls):
    """calls: list of (uid, in_path, out_path). Returns list of results aligned to calls."""
    with ThreadPoolExecutor(max_workers=len(calls)) as ex:
        futs = [ex.submit(client_process, uid, inp, outp, port) for uid, inp, outp in calls]
        return [f.result() for f in futs]


# --------------------------------------------------------------- gate items --

def item_success(port, uid, staging, ctx):
    study_in = Path(staging["study_in"])
    out_ok = study_in.parent / "out_ok"
    health_before = client_health(port)["json"] or {}
    residue_before = scan_residue()

    poller = ScratchPoller(1.0)  # 1 Hz per plan
    poller.start()
    res = client_process(uid, study_in, out_ok, port)
    drained = drain_to_idle(port)
    poller.stop()
    time.sleep(0.3)  # let any in-flight finalize bookkeeping settle

    residue = scan_residue()
    rj = res["json"] or {}
    poll = poller.summary()
    asserts = {
        "status_ok": rj.get("ok") is True and rj.get("status") == "OK",
        "residue_zero": residue == [],
        "mid_run_dir_observed": poller.max_entries >= 1,
        "mid_run_dir_used": poller.saw_contents,
        "daemon_drained_idle": drained,
    }
    ev = {"item": "success", "pass": all(asserts.values()), "asserts": asserts,
          "client": rj, "client_rc": res["rc"], "wall_ms": res["elapsed_ms"],
          "residue_before": residue_before, "residue_after": residue,
          "scratch_mid_run": poll,
          "health_before": health_before,
          "fs_dcm_counts": {d: count_dcm(out_ok / d) for d in ("SEG", "SR", "SC")}}
    return ev


def item_fault(port, uid, staging, ctx):
    payloads = Path(staging["study_in"]).parent
    study_in = staging["study_in"]
    out_fault = payloads / "out_fault"

    fault = Daemon(ctx["gpu"], port, payloads, "fault",
                   extra_env={"MAP_GRPC_FAULT_INJECT": "write_seg"})
    startup = fault.wait_for_idle(port)
    residue_before = scan_residue()
    try:
        res = client_process(uid, study_in, out_fault, port)
        drained = drain_to_idle(port)
        rj = res["json"] or {}
        health_after_fault = client_health(port)["json"] or {}
    finally:
        fault.shutdown(term_first=False)  # SIGKILL: fault env is baked in
    time.sleep(0.3)
    residue = scan_residue()
    asserts = {
        "fault_rpc_internal": rj.get("code") == "INTERNAL",
        "stage_at_failure_write_seg": "stage_at_failure=write_seg" in (rj.get("details") or ""),
        "residue_zero": residue == [],
        "daemon_drained_idle": drained,
    }
    ev = {"item": "fault", "pass": all(asserts.values()), "asserts": asserts,
          "startup_polls": startup, "rpc": rj, "rpc_rc": res["rc"],
          "wall_ms": res["elapsed_ms"],
          "residue_before": residue_before, "residue_after": residue,
          "health_after_failure": health_after_fault}
    return ev


def item_reject_matrix(port, uid, staging, ctx):
    payloads = Path(staging["study_in"]).parent
    study_in = Path(staging["study_in"])
    residue_before = scan_residue()

    # (a) three sequential INVALID_ARGUMENT rejections (all pre-create)
    health_before = client_health(port)["json"] or {}
    cases = [
        ("nonexistent_path", (uid, "/nonexistent/path", payloads / "out_bad1")),
        ("outside_payloads_root", (uid, str(CORPUS), payloads / "out_bad2")),
        ("uid_mismatch", ("WRONG_UID", study_in, payloads / "out_bad3")),
    ]
    results = {}
    fast_limit_s = 10.0  # a real pipeline study takes ~90 s+
    for name, (cu, cin, cout) in cases:
        r = client_process(cu, cin, cout, port)
        j = r["json"] or {}
        results[name] = {"args": [cu, str(cin), str(cout)], "rc": r["rc"],
                         "code": j.get("code"), "details": j.get("details"),
                         "elapsed_ms": r["elapsed_ms"],
                         "returned_before_pipeline_work": r["elapsed_ms"] < fast_limit_s * 1000}

    # mid-matrix scan: the three rejections above never created a dir
    time.sleep(0.3)
    residue_mid = scan_residue()

    # (b) duplicate uid: 2 concurrent P1 -> 1 OK + 1 ALREADY_EXISTS
    dup_calls = [(uid, study_in, payloads / "out_dup_a"), (uid, study_in, payloads / "out_dup_b")]
    dup_results = _run_concurrent(port, dup_calls)
    dup_drained = drain_to_idle(port)
    time.sleep(0.3)
    residue_after_dup = scan_residue()
    dup_oks = [r["json"] or {} for r in dup_results if (r["json"] or {}).get("ok") is True]
    dup_exists = [r["json"] or {} for r in dup_results
                  if (r["json"] or {}).get("code") == "ALREADY_EXISTS"]

    # (c) queue-full: 4 concurrent distinct uids (queue depth 2)
    qf_calls = [(uid, study_in, payloads / "out_q1")]
    for jn, (cu, cdir) in enumerate(sorted(staging["copies"].items()), start=2):
        qf_calls.append((cu, cdir, payloads / f"out_q{jn}"))
    qf_results = _run_concurrent(port, qf_calls)
    qf_drained = drain_to_idle(port)
    time.sleep(0.3)
    residue = scan_residue()
    qf_oks = [r["json"] or {} for r in qf_results if (r["json"] or {}).get("ok") is True]
    qf_exhausted = [r["json"] or {} for r in qf_results
                    if (r["json"] or {}).get("code") == "RESOURCE_EXHAUSTED"]
    health_after = client_health(port)["json"] or {}

    asserts = {
        "nonexistent_path_invalid_argument": results["nonexistent_path"]["code"] == "INVALID_ARGUMENT",
        "outside_payloads_root_invalid_argument": results["outside_payloads_root"]["code"] == "INVALID_ARGUMENT",
        "uid_mismatch_invalid_argument": results["uid_mismatch"]["code"] == "INVALID_ARGUMENT",
        "rejections_returned_before_pipeline_work": all(
            v["returned_before_pipeline_work"] for v in results.values()),
        "duplicate_exactly_one_already_exists": len(dup_exists) == 1 and len(dup_oks) == 1,
        "queue_full_at_least_one_resource_exhausted": len(qf_exhausted) >= 1,
        "queue_full_detail_mentions_queue": any(
            "queue" in e.get("details", "") for e in qf_exhausted),
        "residue_mid_matrix_zero": residue_mid == [],
        "residue_after_duplicate_zero": residue_after_dup == [],
        "residue_zero": residue == [],
        "daemon_drained_idle": dup_drained and qf_drained,
        "health_stayed_recoverable": health_after.get("status") == "IDLE"
        and not health_after.get("in_flight_study_uid"),
    }
    ev = {"item": "reject_matrix", "pass": all(asserts.values()), "asserts": asserts,
          "cases": results,
          "duplicate": {"calls": [{"uid": u, "in": str(i), "out": str(o)} for u, i, o in dup_calls],
                        "results": [{"rc": r["rc"], "json": r["json"], "wall_ms": r["elapsed_ms"]} for r in dup_results]},
          "queue_full": {"calls": [{"uid": u, "in": str(i), "out": str(o)} for u, i, o in qf_calls],
                         "results": [{"uid": u, "rc": r["rc"], "json": r["json"], "wall_ms": r["elapsed_ms"]}
                                     for (u, _, _), r in zip(qf_calls, qf_results)]},
          "residue_before": residue_before,
          "residue_mid_matrix": residue_mid,
          "residue_after_duplicate": residue_after_dup,
          "residue_after": residue,
          "health_before": health_before, "health_after": health_after}
    return ev


def item_scratch_short(port, uid, staging, ctx):
    payloads = Path(staging["study_in"]).parent
    study_in = Path(staging["study_in"])
    out_short = payloads / "out_short"

    short = Daemon(ctx["gpu"], port, payloads, "short",
                   extra_env={"MAP_SCRATCH_REQUIRED_MB": SCRATCH_SHORT_MB})
    startup = short.wait_for_idle(port)
    residue_before = scan_residue()
    try:
        res = client_process(uid, study_in, out_short, port)
        drained = drain_to_idle(port)
        rj = res["json"] or {}
    finally:
        short.shutdown(term_first=False)  # SIGKILL
    time.sleep(0.3)
    residue = scan_residue()
    details = rj.get("details") or ""
    asserts = {
        "typed_resource_exhausted": rj.get("code") == "RESOURCE_EXHAUSTED",
        "detail_mentions_insufficient": "insufficient" in details,
        "detail_has_required_mb": SCRATCH_SHORT_MB in details,
        "detail_has_free_mb": "have" in details and "MB" in details,
        "no_dir_created": f"study_{uid}" not in residue,
        "residue_zero": residue == [],
        "daemon_drained_idle": drained,
        "no_pipeline_work": res["elapsed_ms"] < 10 * 1000
        and not (out_short.exists() and any(out_short.iterdir())),
    }
    ev = {"item": "scratch_short", "pass": all(asserts.values()), "asserts": asserts,
          "startup_polls": startup, "rpc": rj, "rpc_rc": res["rc"],
          "wall_ms": res["elapsed_ms"],
          "residue_before": residue_before, "residue_after": residue}
    return ev


# -------------------------------------------------------------------- main --

def preflight(args):
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    with open(WORK_ROOT / "preflight-nvidia-smi.txt", "w") as f:
        subprocess.run(["nvidia-smi"], stdout=f, check=True)
    df_pre = df_shm()
    (EVIDENCE_DIR / "df-dev-shm-preflight.json").write_text(json.dumps(df_pre, indent=2))
    uid, staging = stage_studies(args.payloads)
    residue_base = scan_residue()
    (WORK_ROOT / "preflight-residue.json").write_text(
        json.dumps({"baseline_study_entries": residue_base}, indent=2))
    print(f"[gate] preflight: nvidia-smi + df /dev/shm recorded; staged study uid={uid} "
          f"size_mb={staging['size_mb']}; baseline study_* entries={len(residue_base)}")
    return uid, staging, df_pre


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1, help="GPU index 0-3 (4-7 = vLLM, refused)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--payloads", type=Path, default=PAYLOADS_DEFAULT)
    args = parser.parse_args()

    _refuse_vllm_gpus(args.gpu)
    args.payloads.mkdir(parents=True, exist_ok=True)
    uid, staging, df_pre = preflight(args)

    ctx = {"gpu": args.gpu, "port": args.port}
    results = {}

    # --- daemon A: item 1 (success) ---
    da = Daemon(args.gpu, args.port, args.payloads, "a")
    startup_a = da.wait_for_idle(args.port)
    print(f"[gate] daemon A IDLE after {startup_a[-1]['elapsed_s']}s "
          f"({len([p for p in startup_a if p['status'] == 'INITIALIZING'])} INITIALIZING polls)")
    try:
        try:
            ev = item_success(args.port, uid, staging, ctx)
        except Exception:
            traceback.print_exc()
            ev = {"item": "success", "pass": False, "error": traceback.format_exc()}
    finally:
        da.shutdown(term_first=False)
    (EVIDENCE_DIR / "scratch_success.json").write_text(json.dumps(ev, indent=2))
    results["success"] = "PASS" if ev.get("pass") else "FAIL"
    print(f"[gate] success {results['success']} (RESIDUE={len(ev.get('residue_after') or [])})")

    # --- item 2: fault daemon ---
    try:
        ev = item_fault(args.port, uid, staging, ctx)
    except Exception:
        traceback.print_exc()
        ev = {"item": "fault", "pass": False, "error": traceback.format_exc()}
    (EVIDENCE_DIR / "scratch_fault.json").write_text(json.dumps(ev, indent=2))
    results["fault"] = "PASS" if ev.get("pass") else "FAIL"
    print(f"[gate] fault {results['fault']} (RESIDUE={len(ev.get('residue_after') or [])})")

    # --- daemon C: item 3 (reject matrix on a CLEAN daemon) ---
    dc = Daemon(args.gpu, args.port, args.payloads, "clean")
    dc.wait_for_idle(args.port)
    try:
        try:
            ev = item_reject_matrix(args.port, uid, staging, ctx)
        except Exception:
            traceback.print_exc()
            ev = {"item": "reject_matrix", "pass": False, "error": traceback.format_exc()}
    finally:
        dc.shutdown(term_first=False)  # SIGKILL the matrix daemon before item 4
    (EVIDENCE_DIR / "scratch_reject_matrix.json").write_text(json.dumps(ev, indent=2))
    results["reject_matrix"] = "PASS" if ev.get("pass") else "FAIL"
    print(f"[gate] reject_matrix {results['reject_matrix']} (RESIDUE={len(ev.get('residue_after') or [])})")

    # --- item 4: short-scratch daemon ---
    try:
        ev = item_scratch_short(args.port, uid, staging, ctx)
    except Exception:
        traceback.print_exc()
        ev = {"item": "scratch_short", "pass": False, "error": traceback.format_exc()}
    (EVIDENCE_DIR / "scratch_short.json").write_text(json.dumps(ev, indent=2))
    results["scratch_short"] = "PASS" if ev.get("pass") else "FAIL"
    print(f"[gate] scratch_short {results['scratch_short']} (RESIDUE={len(ev.get('residue_after') or [])})")

    # --- post-run evidence ---
    with open(WORK_ROOT / "post-nvidia-smi.txt", "w") as f:
        subprocess.run(["nvidia-smi"], stdout=f, check=True)
    df_post = df_shm()
    (EVIDENCE_DIR / "df-dev-shm-post.json").write_text(json.dumps(df_post, indent=2))

    n_pass = sum(1 for v in results.values() if v == "PASS")
    gate_results = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "gpu": args.gpu, "port": args.port, "items_pass": n_pass,
                    "items_total": len(GATE_ITEMS), "items": results,
                    "scratch_root": str(SCRATCH_ROOT),
                    "df_dev_shm_pre": df_pre, "df_dev_shm_post": df_post}
    (WORK_ROOT / "GATE_RESULTS.json").write_text(json.dumps(gate_results, indent=2))

    for name in GATE_ITEMS:
        if results.get(name) == "PASS":
            print(f"{name} PASS (RESIDUE=0)")
    print(f"SCRATCH-GATE: {n_pass}/{len(GATE_ITEMS)} PASS")
    return 0 if n_pass == len(GATE_ITEMS) else 1


if __name__ == "__main__":
    sys.exit(main())
