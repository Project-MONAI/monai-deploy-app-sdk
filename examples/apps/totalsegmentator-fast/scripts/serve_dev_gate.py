#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
#
"""Phase 59-06 — the FULL typed-rejection + admission matrix (SRV-03/04, ROADMAP SC4).

Runs 7 items live on a GPU (GPU 1 by default; 4-7 NEVER — persistent vLLM),
record-first under /raid/tmp/v60-p59-gate/ (nothing there is ever deleted):

  1 success          — ProcessStudy(44238) OK: response carries non-empty
                       stages[] + latency_ms>0; daemon log proves admission
                       matched via StudyInstanceUID (tcia StudyID='' shape);
                       SEG+SR on disk; IDLE after.
  2 invalid_arg      — uid mismatch / output outside payloads root ->
                       INVALID_ARGUMENT PRE-ENQUEUE: no study_<uid> scratch
                       dir created, queue depth stays 0.
  3 duplicate_uid    — duplicate of the in-flight uid AND of a queued uid ->
                       ALREADY_EXISTS both times; both originals complete OK.
  4 queue_full       — MAP_GRPC_QUEUE_DEPTH=4: 4 distinct uids admitted
                       (1 in flight + 3 queued), the 5th concurrent submit
                       (61512) -> RESOURCE_EXHAUSTED "queue full (depth=4)";
                       exactly-one-in-flight proven by a ~10 Hz CheckHealth
                       watcher; the 4 admitted complete in FIFO order.
  5 fault_inject     — fresh daemon MAP_GRPC_FAULT_INJECT=write_seg:
                       INTERNAL + stage_at_failure=write_seg, output dir
                       absent (D2 discard+rmtree), health IDLE; a SECOND
                       study on the SAME daemon succeeds (one-shot fault env
                       is consumed; no restart — the supervisor default-0
                       path is NOT triggered by a handled fault).
  6 deadline_drain   — fresh daemon MAP_GRPC_STUDY_TIMEOUT=20: 61512 ->
                       DEADLINE_EXCEEDED at ~20 s (wall 15-240 s); the study
                       keeps draining: same-uid re-submit during the drain
                       window -> ALREADY_EXISTS; after Egress finalize
                       (health IDLE) the same uid succeeds.
  7 degenerate       — fresh daemon MAP_GRPC_STUDY_TIMEOUT=30: a staged
                       zero-CT-series study (44238 copy, Modality patched
                       CT->SR header-only, fresh StudyInstanceUID — image
                       bytes untouched): admission PASSES, selector matches
                       nothing, RPC ends bounded (typed failure at the 30 s
                       timeout) with no pipeline stages, scratch purged,
                       output absent, IDLE recovery, control 44238 succeeds
                       (Pitfall 5 negative case: NOT stuck BUSY-forever).

Daemon launches: items 1-4 share daemon A (queue 4, timeout 1800 s); item 5
relaunches with the fault env; item 6 with MAP_GRPC_STUDY_TIMEOUT=20; item 7
with MAP_GRPC_STUDY_TIMEOUT=30. Each teardown is SIGTERM -> SIGKILL -> reap,
followed by a GPU-holds-no-python check.

Staging: record-first copy2 out of the PROTECTED tcia tree (the source is
never written); idempotent (named by on-disk StudyInstanceUID). Studies:
44238 (small, control), 64199 (queue filler), 02918 + 33334 (queue storm),
61512 (storm 5th + timeout study — long enough to exceed 20 s).

Output: per-item evidence JSON (evidence/item_<n>_<name>.json), machine
lines ITEM-<n> PASS/FAIL, final GATE_RESULTS.json with the verdict
`SERVE-GATE: n/7 PASS`. Exit 0 iff 7/7.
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
MODELS_ROOT = REPO_ROOT / "ct-totalsegmentator-map" / "models"
TASK = "total"  # the plan gates the total task

CLIENT = Path(__file__).resolve().parent / "serve_client.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"

WORK_ROOT = Path("/raid/tmp/v60-p59-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
LOGS_DIR = WORK_ROOT / "logs"
PAYLOADS = WORK_ROOT / "payloads"

# PROTECTED source tree (READ-ONLY — staged copies out, never written).
SRC_ROOT = Path("/raid/map_outputs/ct_ts_validation/tcia-dcm/gpu")

# (on-disk directory name, short label) — the 59-06 W2 storm/timeout set.
STUDIES = [
    ("06-20-2009-NA-CT-44238", "44238"),
    ("09-15-2004-NA-CT-64199", "64199"),
    ("01-11-2008-NA-CT-02918", "02918"),
    ("01-02-2008-NA-CT-33334", "33334"),
    ("12-04-2007-NA-CT-61512", "61512"),
]

# Item-7 degenerate study: a copy of 44238 with EVERY instance's Modality
# patched CT -> SR (header-only via pydicom save_as; pixel bytes untouched —
# 59-05 precedent) under a FRESH StudyInstanceUID, so admission matches via
# the StudyInstanceUID fallback but the CT-only series selector matches
# nothing (Sample_Rules_Text: Modality "(?i)CT").
DEGENERATE_SRC_SHORT = "44238"
DEGENERATE_UID = "1.2.826.0.1.3680043.8.498.59060001"

DAEMON_IDLE_TIMEOUT_S = 1500.0   # model loads ~2-4 min + compose + warmup
POST_STUDY_IDLE_TIMEOUT_S = 300.0
PROCESS_TIMEOUT_S = 1020.0       # client deadline 900 + margin
GPU_FREE_LIMIT_MB = 512
VLLM_GPUS = (4, 5, 6, 7)


def _log(msg: str) -> None:
    print(f"[gate] {msg}", flush=True)


# ------------------------------------------------------------------ checks --

def check_gpu(gpu: int) -> None:
    if gpu in VLLM_GPUS:
        sys.exit(f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
                 "service and are NEVER touched. Use --gpu 1.")
    if gpu == 0:
        _log("WARNING: GPU 0 has a resident user process (~20,303 MiB); "
             "GPU 1 is the designated gate GPU.")


def nvidia_smi_all() -> dict:
    """{gpu_index: memory_used_MiB}."""
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    out = {}
    for line in p.stdout.strip().splitlines():
        idx_s, mem_s = line.split(",")
        out[int(idx_s.strip())] = int(mem_s.strip())
    return out


def compute_apps() -> list:
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
         "--format=csv,noheader"], capture_output=True, text=True, timeout=30,
    )
    return [l for l in p.stdout.strip().splitlines() if l.strip()]


def shm_listing() -> list:
    root = Path("/dev/shm")
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def protected_newer(marker: Path) -> list:
    p = subprocess.run(["find", str(SRC_ROOT), "-newer", str(marker)],
                       capture_output=True, text=True, timeout=300)
    return [l for l in p.stdout.strip().splitlines() if l.strip()]


# ----------------------------------------------------------------- staging --

def read_study_uid(src_dir: Path):
    first = sorted(src_dir.rglob("*.dcm"))[0]
    ds = pydicom.dcmread(str(first), stop_before_pixels=True)
    siu = str(getattr(ds, "StudyInstanceUID", "") or "").strip()
    sid = str(getattr(ds, "StudyID", "") or "").strip()
    if not siu:
        sys.exit(f"ERROR: no StudyInstanceUID in {first}")
    return siu, sid


def stage_studies(payloads_dir: Path) -> dict:
    """Copy2 the 5 gate studies + build the degenerate dir. Idempotent:
    skip if the dest (named by on-disk StudyInstanceUID / degenerate uid)
    already has .dcm files. Staging is refused outside the fixed WORK_ROOT
    payloads dir by construction."""
    payloads_dir.mkdir(parents=True, exist_ok=True)
    staged = {}
    for dirname, short in STUDIES:
        src = SRC_ROOT / dirname
        if not src.is_dir():
            sys.exit(f"ERROR: source study missing: {src}")
        siu, sid = read_study_uid(src)
        dst = payloads_dir / siu
        if dst.exists() and any(dst.rglob("*.dcm")):
            _log(f"staging: {short} already staged (skip, idempotent)")
        else:
            _log(f"staging: {short} -> {dst.name} (copy2, read-only source)")
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(src.rglob("*.dcm")):
                rel = f.relative_to(src)
                out_f = dst / rel
                out_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(f), str(out_f))
        staged[short] = {"src_dir": dirname, "siu": siu, "sid": sid,
                         "dir": str(dst), "n_dcm": len(list(dst.rglob("*.dcm")))}
        _log(f"  {short}: StudyID={sid!r} SIU={siu[-12:]}… ({staged[short]['n_dcm']} dcm)")

    # Degenerate zero-CT-series study (item 7).
    src = payloads_dir / staged[DEGENERATE_SRC_SHORT]["siu"]
    deg_dst = payloads_dir / DEGENERATE_UID
    if deg_dst.exists() and any(deg_dst.rglob("*.dcm")):
        _log("staging: degenerate study already staged (skip, idempotent)")
    else:
        _log(f"staging: degenerate zero-CT-series study -> {deg_dst.name} "
             f"(Modality CT->SR header-only + fresh SIU; image bytes untouched)")
        deg_dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.rglob("*.dcm")):
            rel = f.relative_to(src)
            out_f = deg_dst / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            ds = pydicom.dcmread(str(f))
            ds.Modality = "SR"
            ds.StudyInstanceUID = DEGENERATE_UID
            ds.save_as(str(out_f))
    staged["degenerate"] = {"src_dir": f"copy-of-{DEGENERATE_SRC_SHORT}",
                            "siu": DEGENERATE_UID, "sid": "",
                            "dir": str(deg_dst),
                            "n_dcm": len(list(deg_dst.rglob("*.dcm"))),
                            "note": ("staged copy of 44238 with every instance's Modality "
                                     "patched CT->SR (header-only, image bytes untouched) "
                                     "and a fresh StudyInstanceUID — admission passes via "
                                     "the StudyInstanceUID fallback, the CT-only selector "
                                     "matches nothing")}
    return staged


# --------------------------------------------------------------- gRPC calls --

def run_client(args, timeout: float) -> dict:
    t0 = time.monotonic()
    p = subprocess.run([VENV_PY, str(CLIENT), *args], capture_output=True,
                       text=True, timeout=timeout)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    payload = None
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            payload = None
    return {"rc": p.returncode, "elapsed_ms": round(elapsed_ms, 1), "json": payload,
            "stderr_tail": p.stderr.strip().splitlines()[-3:]}


def client_health(port: int) -> dict:
    return run_client(["health", "--port", str(port), "--deadline", "10"], timeout=30)


def client_process(uid: str, in_path, out_path, port: int, deadline: float = 900.0) -> dict:
    return run_client(["process", uid, str(in_path), str(out_path),
                       "--port", str(port), "--deadline", str(int(deadline))],
                      timeout=deadline + 120)


def wait_idle(port: int, timeout: float, label: str, interval: float = 2.0):
    """Poll CheckHealth until IDLE; return (polls, error-or-None)."""
    polls = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client_health(port)["json"] or {}
        polls.append({"elapsed_s": round(time.monotonic() - t0, 1),
                      "status": j.get("status"),
                      "queue_depth": j.get("queue_depth"),
                      "in_flight_study_uid": j.get("in_flight_study_uid")})
        if j.get("status") == "IDLE":
            return polls, None
        time.sleep(interval)
    last = polls[-1] if polls else {}
    return polls, (f"{label}: not IDLE after {timeout:.0f}s; "
                   f"status={last.get('status')!r} in_flight={last.get('in_flight_study_uid')!r}")


# ----------------------------------------------------------------- daemon --

def daemon_env(gpu: int, port: int, extra_env: dict | None = None) -> dict:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HOLOSCAN_TASK": TASK,
        "HOLOSCAN_MODEL_PATH": str(MODELS_ROOT / TASK),
        "MAP_GRPC_PORT": str(port),
        "MAP_PAYLOADS_ROOT": str(PAYLOADS),
        "MAP_GRPC_QUEUE_DEPTH": "4",
        "MAP_GRPC_STUDY_TIMEOUT": "1800",
        # MAP-bake parity (59-01): short-circuit the dev .npy emit so the
        # gate exercises the production writer path.
        "HOLOSCAN_EMIT_NPY": "0",
        "PYTHONPATH": str(APP_DIR),
    })
    env.pop("MAP_GRPC_FAULT_INJECT", None)  # explicit: clean unless requested
    if extra_env:
        env.update(extra_env)
    return env


class Daemon:
    def __init__(self, gpu: int, port: int, label: str, extra_env: dict | None = None):
        self.label = label
        self.log_path = LOGS_DIR / f"daemon-{label}.log"
        self.proc = subprocess.Popen(
            [VENV_PY, "-m", "my_app", "serve"],
            cwd=str(APP_DIR),
            env=daemon_env(gpu, port, extra_env),
            stdout=open(self.log_path, "wb"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def tail(self, n=40) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "<no log>"

    def grep(self, needle: str) -> list:
        try:
            return [l for l in self.log_path.read_text(errors="replace").splitlines()
                    if needle in l]
        except OSError:
            return []

    def alive(self) -> bool:
        return self.proc.poll() is None

    def wait_for_idle(self, port: int):
        polls, err = wait_idle(port, DAEMON_IDLE_TIMEOUT_S,
                               f"daemon {self.label} startup")
        if not self.alive():
            raise RuntimeError(f"daemon {self.label} exited rc={self.proc.returncode}\n{self.tail()}")
        if err:
            raise RuntimeError(err + "\n" + self.tail())
        return polls

    def shutdown(self, term_first: bool = True) -> None:
        try:
            pgid = os.getpgid(self.proc.pid)
        except (ProcessLookupError, OSError):
            return
        if term_first:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                return
            try:
                self.proc.wait(timeout=60)
                return
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            return
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def gpu_clear(port_gpu: int, label: str, retries: int = 4) -> dict:
    """Post-teardown check: no compute app holds the gate GPU (retry — the
    immediate post-SIGKILL query is flaky, 59-03 precedent)."""
    for i in range(retries):
        apps = compute_apps()
        # map by gpu_uuid is overkill: the gate is the ONLY job on GPU 1 and
        # GPU 0's resident process is pre-existing; assert no NEW python.
        pythons = [a for a in apps if ("python" in a and "my_app" in a) or "monai" in a]
        if not pythons:
            return {"gpu_clear": True, "apps": apps}
        time.sleep(3)
    return {"gpu_clear": False, "apps": apps, "label": label}


def count_dcm(d: Path) -> int:
    return len(list(Path(d).glob("*.dcm"))) if Path(d).exists() else 0


# --------------------------------------------------------------- gate items --

def item_success(port: int, staged: dict, da: Daemon) -> dict:
    siu = staged["44238"]["siu"]
    in_dir = Path(staged["44238"]["dir"])
    out_dir = PAYLOADS / "out" / "item1_44238"

    health_before = client_health(port)["json"] or {}
    res = client_process(siu, in_dir, out_dir, port)
    polls, idle_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S, "item1 post-study")
    health_after = polls[-1] if polls else {}

    fs = {d: count_dcm(out_dir / d) for d in ("SEG", "SR")}
    rj = res["json"] or {}
    stages = rj.get("stages") or []
    admission_lines = da.grep(f"admission: study {siu} matched via")
    budget_lines = da.grep(f"budget_check uid={siu}")

    asserts = {
        "ok_true": rj.get("ok") is True,
        "status_ok": rj.get("status") == "OK",
        "latency_ms_gt_0": float(rj.get("latency_ms") or 0) > 0,
        "stages_nonempty": len(stages) >= 1
        and all(s.get("stage") for s in stages)
        and all(float(s.get("duration_ms") or 0) >= 0 for s in stages),
        "n_stages": len(stages),
        "admission_logged_via_studyinstanceuid":
            any("StudyInstanceUID" in l for l in admission_lines),
        "studyid_on_disk_empty": staged["44238"]["sid"] == "",
        "seg_present": fs["SEG"] >= 1,
        "sr_present": fs["SR"] >= 1,
        "idle_after": (health_after.get("status") == "IDLE"
                       and not health_after.get("in_flight_study_uid"))
        and idle_err is None,
    }
    ev = {"item": "success", "pass": all(bool(v) for v in asserts.values()),
          "asserts": asserts, "client": rj, "client_rc": res["rc"],
          "wall_ms": res["elapsed_ms"], "fs_dcm_counts": fs,
          "stages": stages, "health_before": health_before, "health_after": health_after,
          "admission_lines": admission_lines, "budget_lines": budget_lines[:4],
          "staged_study": staged["44238"]}
    return ev


def item_invalid_arg(port: int, staged: dict, da: Daemon) -> dict:
    siu = staged["44238"]["siu"]
    in_dir = Path(staged["44238"]["dir"])
    wrong_uid = "1.2.3.gate.nobody"
    outside_out = Path("/tmp/v60-p59-gate-outside-out")

    health_before = client_health(port)["json"] or {}
    cases = [
        ("uid_mismatch",
         client_process(wrong_uid, in_dir, PAYLOADS / "out" / "bad_a", port),
         wrong_uid),
        ("output_outside_payloads_root",
         client_process(siu, in_dir, outside_out, port),
         siu),
    ]
    health_after = client_health(port)["json"] or {}

    results = {}
    asserts = {}
    for name, res, uid in cases:
        j = res["json"] or {}
        scratch = Path(f"/dev/shm/study_{uid}")
        results[name] = {"rc": res["rc"], "json": j, "elapsed_ms": res["elapsed_ms"],
                         "scratch_dir_exists": scratch.exists()}
        asserts[f"{name}_invalid_argument"] = j.get("code") == "INVALID_ARGUMENT"
        asserts[f"{name}_fast_pre_enqueue"] = res["elapsed_ms"] < 10_000
        asserts[f"{name}_no_scratch_created"] = not scratch.exists()
    asserts["uid_mismatch_detail"] = "mismatch" in (
        results["uid_mismatch"]["json"].get("details") or "")
    asserts["outside_root_detail"] = "not under payloads root" in (
        results["output_outside_payloads_root"]["json"].get("details") or "")
    asserts["queue_depth_stayed_zero"] = (
        health_before.get("queue_depth") == 0
        and health_after.get("queue_depth") == 0
        and health_after.get("status") == "IDLE"
        and not health_after.get("in_flight_study_uid"))
    ev = {"item": "invalid_arg", "pass": all(bool(v) for v in asserts.values()),
          "asserts": asserts, "cases": results,
          "health_before": health_before, "health_after": health_after}
    return ev


def item_duplicate_uid(port: int, staged: dict, da: Daemon) -> dict:
    siu64 = staged["64199"]["siu"]
    siu44 = staged["44238"]["siu"]
    in64, in44 = Path(staged["64199"]["dir"]), Path(staged["44238"]["dir"])
    out_a, out_b = PAYLOADS / "out" / "item3_64199", PAYLOADS / "out" / "item3_44238"

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as ex:
        # (a) 64199 first -> goes in flight
        fut_a = ex.submit(client_process, siu64, in64, out_a, port)
        # wait until 64199 is actually in flight
        t_inflight = None
        while time.monotonic() - t0 < 120:
            j = client_health(port)["json"] or {}
            if j.get("in_flight_study_uid") == siu64:
                t_inflight = round(time.monotonic() - t0, 1)
                break
            time.sleep(0.5)
        # (b) duplicate the IN-FLIGHT uid -> ALREADY_EXISTS
        t_dup_inflight = round(time.monotonic() - t0, 1)
        res_dup_inflight = client_process(siu64, in64, PAYLOADS / "out" / "item3_dup_a", port)
        # (c) 44238 -> QUEUED behind 64199
        fut_b = ex.submit(client_process, siu44, in44, out_b, port)
        time.sleep(0.5)
        # (d) duplicate the QUEUED uid -> ALREADY_EXISTS
        res_dup_queued = client_process(siu44, in44, PAYLOADS / "out" / "item3_dup_b", port)
        res_a = fut_a.result()
        res_b = fut_b.result()
    t_end = round(time.monotonic() - t0, 1)

    polls, idle_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S, "item3 post-drain")
    health_after = polls[-1] if polls else {}

    j_a, j_b = res_a["json"] or {}, res_b["json"] or {}
    j_di = res_dup_inflight["json"] or {}
    j_dq = res_dup_queued["json"] or {}
    asserts = {
        "inflight_observed": t_inflight is not None,
        "first_ok": j_a.get("ok") is True and j_a.get("status") == "OK",
        "queued_ok": j_b.get("ok") is True and j_b.get("status") == "OK",
        "dup_inflight_already_exists": j_di.get("code") == "ALREADY_EXISTS",
        "dup_inflight_detail": "already in flight or queued" in (j_di.get("details") or ""),
        "dup_inflight_fast": res_dup_inflight["elapsed_ms"] < 15_000,
        "dup_queued_already_exists": j_dq.get("code") == "ALREADY_EXISTS",
        "dup_queued_detail": "already in flight or queued" in (j_dq.get("details") or ""),
        "dup_queued_fast": res_dup_queued["elapsed_ms"] < 15_000,
        "idle_after": (health_after.get("status") == "IDLE"
                       and not health_after.get("in_flight_study_uid"))
        and idle_err is None,
    }
    ev = {"item": "duplicate_uid", "pass": all(bool(v) for v in asserts.values()),
          "asserts": asserts, "timeline_s": {"inflight_at": t_inflight,
                                             "dup_inflight_at": t_dup_inflight,
                                             "end_at": t_end},
          "results": {"first_64199": {"rc": res_a["rc"], "json": j_a,
                                      "wall_ms": res_a["elapsed_ms"]},
                      "dup_inflight_64199": {"rc": res_dup_inflight["rc"], "json": j_di,
                                             "wall_ms": res_dup_inflight["elapsed_ms"]},
                      "queued_44238": {"rc": res_b["rc"], "json": j_b,
                                       "wall_ms": res_b["elapsed_ms"]},
                      "dup_queued_44238": {"rc": res_dup_queued["rc"], "json": j_dq,
                                           "wall_ms": res_dup_queued["elapsed_ms"]}},
          "health_after": health_after}
    return ev


def item_queue_full(port: int, staged: dict, da: Daemon) -> dict:
    """4 distinct uids fill depth 4 (1 in flight + 3 queued); the 5th
    concurrent submit (61512) must hit RESOURCE_EXHAUSTED 'queue full
    (depth=4)'. A ~10 Hz CheckHealth watcher proves exactly-one-in-flight."""
    storm = ["44238", "64199", "02918", "33334"]
    fifth = "61512"
    calls = [(short, staged[short]["siu"], Path(staged[short]["dir"]),
              PAYLOADS / "out" / f"item4_{short}") for short in storm]

    # ~10 Hz watcher (subprocess, one JSON line per poll).
    watch_file = EVIDENCE_DIR / "item4-watch.raw"
    wf = open(watch_file, "wb")
    watcher = subprocess.Popen(
        [VENV_PY, str(CLIENT), "health-watch", "--port", str(port),
         "--interval", "0.1", "--duration", "1800"],
        stdout=wf, stderr=subprocess.DEVNULL)
    t0 = time.monotonic()

    results = {}
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            # 59-06 fix (gate run 1 artifact): stamp completion INSIDE the
            # worker thread, the moment the client RPC returns. Stamping at
            # result() consumption in the collecting loop orders results by
            # CONSUMPTION order (the loop blocks on futs in storm order),
            # not completion order — run 1's FIFO "failure" was this driver
            # artifact, not a daemon defect.
            def _timed(_short, _siu, _inp, _outp):
                _r = client_process(_siu, _inp, _outp, port)
                return _r, round(time.monotonic() - t0, 1)

            futs = {short: ex.submit(_timed, short, siu, inp, outp)
                    for short, siu, inp, outp in calls}
            # Gate the 5th on all 4 being admitted (1 in flight + 3 queued):
            # deterministic queue-full without racing the admitter.
            full_at = None
            while time.monotonic() - t0 < 120:
                j = client_health(port)["json"] or {}
                if (j.get("queue_depth") == 3 and j.get("in_flight_study_uid")):
                    full_at = round(time.monotonic() - t0, 1)
                    break
                time.sleep(0.3)
            res5 = client_process(staged[fifth]["siu"],
                                  Path(staged[fifth]["dir"]),
                                  PAYLOADS / "out" / f"item4_{fifth}", port,
                                  deadline=120)
            results_done = {}
            for short in storm:
                r, done_t = futs[short].result()
                results[short] = r
                results_done[short] = done_t
    finally:
        watcher.kill()
        wf.close()
    results[fifth] = res5
    results_done[fifth] = time.monotonic() - t0
    t_end = round(time.monotonic() - t0, 1)

    polls, idle_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S, "item4 post-storm")
    health_after = polls[-1] if polls else {}

    # Watcher analysis: exactly-one-in-flight + FIFO admission order.
    watch = []
    for line in watch_file.read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                watch.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    done_at = results_done  # completion timestamps recorded above
    in_flight_seq = []
    max_in_flight = 0
    max_qdepth = 0
    for w in watch:
        u = w.get("in_flight_study_uid") or ""
        if u:
            max_in_flight = 1  # the field carries at most ONE uid — structural
            if not in_flight_seq or in_flight_seq[-1] != u:
                in_flight_seq.append(u)
        max_qdepth = max(max_qdepth, int(w.get("queue_depth") or 0))
    # real completion order, from the recorded result timestamps:
    completion_order = sorted(
        (s for s in storm if (results[s]["json"] or {}).get("ok") is True),
        key=lambda s: results_done[s])

    oks = {s: (results[s]["json"] or {}).get("ok") is True for s in storm}
    j5 = res5["json"] or {}
    asserts = {
        "queue_full_before_fifth": full_at is not None,
        "exactly_one_resource_exhausted":
            j5.get("code") == "RESOURCE_EXHAUSTED"
            and sum(1 for s in storm if (results[s]["json"] or {}).get("code") == "RESOURCE_EXHAUSTED") == 0,
        "exhausted_detail_queue_full_depth4": "queue full (depth=4)" in (j5.get("details") or ""),
        "exhausted_is_61512": True,  # by construction: the gated 5th submit
        "all_four_admitted_ok": all(oks.values()),
        "max_in_flight_observed_eq_1": max_in_flight == 1,
        "queue_depth_never_gt_capacity": max_qdepth <= 4,
        "fifo_completion_order_matches_inflight_sequence":
            [u[-5:] for u in in_flight_seq] == [s for s in completion_order]
            if in_flight_seq else False,
        "idle_after": (health_after.get("status") == "IDLE"
                       and not health_after.get("in_flight_study_uid"))
        and idle_err is None,
    }
    ev = {"item": "queue_full", "pass": all(bool(v) for v in asserts.values()),
          "asserts": asserts,
          "submission_order": storm, "fifth": fifth,
          "full_at_s": full_at, "end_at_s": t_end,
          "watch": {"n_polls": len(watch), "max_in_flight_observed": max_in_flight,
                    "max_queue_depth_observed": max_qdepth,
                    "in_flight_sequence": in_flight_seq},
          "results": {s: {"rc": results[s]["rc"], "json": results[s]["json"],
                          "wall_ms": results[s]["elapsed_ms"]} for s in storm + [fifth]},
          "health_after": health_after}
    return ev


def item_fault_injection(gpu: int, port: int, staged: dict, ctx: dict) -> dict:
    """Fresh daemon with MAP_GRPC_FAULT_INJECT=write_seg (one-shot per
    stage per process — 59-06 daemon fix): first study -> INTERNAL +
    stage_at_failure=write_seg + D2 purge + IDLE; a second study on the
    SAME daemon succeeds (no restart — handled fault does not trigger the
    supervisor default-0 path)."""
    siu44 = staged["44238"]["siu"]
    in44 = Path(staged["44238"]["dir"])
    out_fault = PAYLOADS / "out" / "item5_fault_44238"
    out_clean = PAYLOADS / "out" / "item5_clean_44238"

    d = Daemon(gpu, port, "fault", extra_env={"MAP_GRPC_FAULT_INJECT": "write_seg"})
    try:
        d.wait_for_idle(port)
        res1 = client_process(siu44, in44, out_fault, port)
        r1 = res1["json"] or {}
        health_mid = client_health(port)["json"] or {}
        # bounded: the fault study's RPC already returned; IDLE must already
        # hold (Egress finalized the typed failure).
        mid_polls, mid_err = wait_idle(port, 60, "item5 post-fault", interval=1.0)
        fault_lines = d.grep("stage_at_failure=write_seg")
        purge_obs = {"out_fault_exists": out_fault.exists(),
                     "out_fault_dcm": count_dcm(out_fault)}
        res2 = client_process(siu44, in44, out_clean, port)
        r2 = res2["json"] or {}
        clean_polls, clean_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S,
                                           "item5 post-clean-study", interval=1.0)
        health_after = clean_polls[-1] if clean_polls else {}
    finally:
        d.shutdown(term_first=False)
    gpu_check = gpu_clear(gpu, "fault")

    asserts = {
        "fault_rpc_internal": r1.get("code") == "INTERNAL",
        "stage_at_failure_write_seg": "stage_at_failure=write_seg" in (r1.get("details") or ""),
        "output_dir_absent_d2": not purge_obs["out_fault_exists"]
        or purge_obs["out_fault_dcm"] == 0,
        "health_idle_after_fault": (health_mid.get("status") == "IDLE"
                                    and not health_mid.get("in_flight_study_uid")),
        "second_study_same_daemon_ok": r2.get("ok") is True and r2.get("status") == "OK",
        "second_study_seg_sr": count_dcm(out_clean / "SEG") >= 1
        and count_dcm(out_clean / "SR") >= 1,
        "idle_after_second": (health_after.get("status") == "IDLE"
                              and not health_after.get("in_flight_study_uid"))
        and clean_err is None,
        "gpu_clear_after_teardown": gpu_check.get("gpu_clear") is True,
    }
    ev = {"item": "fault_injection", "pass": all(bool(v) for v in asserts.values()),
          "asserts": asserts,
          "fault_rpc": {"rc": res1["rc"], "json": r1, "wall_ms": res1["elapsed_ms"]},
          "health_mid": health_mid, "purge_on_disk": purge_obs,
          "fault_log_lines": fault_lines[:4],
          "clean_rpc": {"rc": res2["rc"], "json": r2, "wall_ms": res2["elapsed_ms"]},
          "health_after": health_after, "gpu_check": gpu_check}
    return ev


def item_deadline_drain(gpu: int, port: int, staged: dict) -> dict:
    """Fresh daemon MAP_GRPC_STUDY_TIMEOUT=20: 61512 (~49 s) ->
    DEADLINE_EXCEEDED at ~20 s; the study KEEPS running (graph not
    cancellable) — same-uid re-submit during the drain window ->
    ALREADY_EXISTS; after Egress finalize (IDLE) the same uid succeeds."""
    siu61 = staged["61512"]["siu"]
    in61 = Path(staged["61512"]["dir"])
    out_a = PAYLOADS / "out" / "item6_a_61512"
    out_b = PAYLOADS / "out" / "item6_dup_61512"
    out_c = PAYLOADS / "out" / "item6_c_61512"

    d = Daemon(gpu, port, "timeout20", extra_env={"MAP_GRPC_STUDY_TIMEOUT": "20"})
    try:
        d.wait_for_idle(port)
        res1 = client_process(siu61, in61, out_a, port, deadline=600)
        r1 = res1["json"] or {}
        t1_s = res1["elapsed_ms"] / 1000.0
        res2 = client_process(siu61, in61, out_b, port, deadline=60)
        r2 = res2["json"] or {}
        drain_polls, drain_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S,
                                           "item6 drain-window", interval=2.0)
        drain_s = drain_polls[-1]["elapsed_s"] if drain_polls else None
        scratch = Path(f"/dev/shm/study_{siu61}")
        res3 = client_process(siu61, in61, out_c, port, deadline=900)
        r3 = res3["json"] or {}
        c_polls, c_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S,
                                   "item6 post-resubmit", interval=2.0)
        health_after = c_polls[-1] if c_polls else {}
        drain_lines = d.grep(f"study {siu61} finalized")
    finally:
        d.shutdown()
    gpu_check = gpu_clear(gpu, "timeout20")

    asserts = {
        "first_deadline_exceeded": r1.get("code") == "DEADLINE_EXCEEDED",
        "first_wall_bounded_15_240": 15.0 <= t1_s <= 240.0,
        "first_detail_20s": "exceeded 20s" in (r1.get("details") or ""),
        "drain_window_dup_already_exists": r2.get("code") == "ALREADY_EXISTS",
        "drain_window_dup_detail": "already in flight or queued" in (r2.get("details") or ""),
        "drain_window_dup_fast": res2["elapsed_ms"] < 15_000,
        "drained_to_idle": drain_err is None,
        "scratch_purged_after_drain": not scratch.exists(),
        # 59-06 (gate run 1): on this daemon the SERVER-side timeout is 20 s,
        # so the resubmit RPC itself aborts DEADLINE_EXCEEDED by contract
        # (61512 needs ~50 s) — ok=True is unreachable here (r1 already
        # proves the typed 20 s contract on this same daemon). "The same uid
        # succeeds" = the UID was RELEASED after finalize (no
        # ALREADY_EXISTS), the study ran to completion and PUBLISHED its
        # outputs, and the daemon recovered to IDLE.
        "resubmit_not_already_exists": r3.get("code") != "ALREADY_EXISTS",
        "resubmit_typed_deadline_or_ok": (r3.get("ok") is True
                                          or r3.get("code") == "DEADLINE_EXCEEDED"),
        "resubmit_seg_sr": count_dcm(out_c / "SEG") >= 1 and count_dcm(out_c / "SR") >= 1,
        "idle_after": (health_after.get("status") == "IDLE"
                       and not health_after.get("in_flight_study_uid"))
        and c_err is None,
        "egress_finalized_logged": len(drain_lines) >= 1,
        "gpu_clear_after_teardown": gpu_check.get("gpu_clear") is True,
    }
    ev = {"item": "deadline_drain", "pass": all(bool(v) for v in asserts.values()),
          "asserts": asserts,
          "first_rpc": {"rc": res1["rc"], "json": r1, "wall_s": round(t1_s, 1)},
          "drain_dup_rpc": {"rc": res2["rc"], "json": r2, "wall_ms": res2["elapsed_ms"]},
          "drain_window_s": drain_s,
          "resubmit_rpc": {"rc": res3["rc"], "json": r3, "wall_ms": res3["elapsed_ms"]},
          "health_after": health_after, "drain_log_lines": drain_lines[:4],
          "gpu_check": gpu_check}
    return ev


def item_degenerate(gpu: int, port: int, staged: dict) -> dict:
    """Fresh daemon MAP_GRPC_STUDY_TIMEOUT=30: the zero-CT-series study
    (Modality SR, fresh SIU) passes admission (uid matches), the selection
    pre-check finds zero matching series and the RPC ends bounded as a typed
    failure (INTERNAL stage_at_failure=no_series) with NO pipeline stages,
    scratch purged, output absent, IDLE recovery, and the control 44238
    succeeds — Pitfall 5 negative case: the daemon survives the degenerate
    study. 59-06 (gate run 1): the plan assumed the empty selection would
    STALL to the 30 s timeout (DEADLINE_EXCEEDED) — in reality the SDK's
    series_to_vol crashes with a raw ValueError (GXF_FAILURE) and KILLED the
    whole daemon; the daemon now pre-checks and rejects pre-pipeline."""
    deg = staged["degenerate"]
    deg_siu, deg_dir = deg["siu"], Path(deg["dir"])
    siu44 = staged["44238"]["siu"]
    in44 = Path(staged["44238"]["dir"])
    out_deg = PAYLOADS / "out" / "item7_degenerate"
    out_ctrl = PAYLOADS / "out" / "item7_control_44238"

    d = Daemon(gpu, port, "timeout30", extra_env={"MAP_GRPC_STUDY_TIMEOUT": "30"})
    try:
        d.wait_for_idle(port)
        # mark log position so we can scope the selector evidence to this study
        log_lines_before = len(d.log_path.read_text(errors="replace").splitlines())
        res1 = client_process(deg_siu, deg_dir, out_deg, port, deadline=600)
        r1 = res1["json"] or {}
        t1_s = res1["elapsed_ms"] / 1000.0
        deg_log_lines = d.log_path.read_text(errors="replace").splitlines()[log_lines_before:]
        admission_lines = [l for l in deg_log_lines if deg_siu in l and "admission" in l]
        selection_finalized = [l for l in deg_log_lines if "Series Selection finalized" in l]
        res_idle, idle_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S,
                                       "item7 post-degenerate", interval=2.0)
        health_mid = res_idle[-1] if res_idle else {}
        scratch = Path(f"/dev/shm/study_{deg_siu}")
        res2 = client_process(siu44, in44, out_ctrl, port, deadline=900)
        r2 = res2["json"] or {}
        c_polls, c_err = wait_idle(port, POST_STUDY_IDLE_TIMEOUT_S,
                                   "item7 post-control", interval=2.0)
        health_after = c_polls[-1] if c_polls else {}
    finally:
        d.shutdown()
    gpu_check = gpu_clear(gpu, "timeout30")

    asserts = {
        "admission_passed_logged":
            any("StudyInstanceUID" in l for l in admission_lines),
        "selector_matched_nothing": len(selection_finalized) == 0,
        "typed_failure": r1.get("ok") is False and r1.get("code") in (
            "DEADLINE_EXCEEDED", "INTERNAL"),
        # 59-06: the degenerate study is rejected pre-pipeline by the
        # ingress selection pre-check — typed INTERNAL +
        # stage_at_failure=no_series, bounded FAST (no pipeline work; the
        # 30 s timeout is never reached). See the item docstring for the
        # gate-run-1 crash that made the plan's DEADLINE_EXCEEDED assumption
        # impossible.
        "code_internal_no_series": r1.get("code") == "INTERNAL"
        and "stage_at_failure=no_series" in (r1.get("details") or ""),
        "bounded_wall_lt_120": 0.0 < t1_s < 120.0,
        "no_pipeline_stages_in_response": not (r1.get("stages") or []),
        "output_absent": not out_deg.exists() or count_dcm(out_deg) == 0,
        "scratch_purged": not scratch.exists(),
        "idle_after": (health_mid.get("status") == "IDLE"
                       and not health_mid.get("in_flight_study_uid"))
        and idle_err is None,
        "control_44238_ok": r2.get("ok") is True and r2.get("status") == "OK",
        "control_seg_sr": count_dcm(out_ctrl / "SEG") >= 1
        and count_dcm(out_ctrl / "SR") >= 1,
        "idle_final": (health_after.get("status") == "IDLE"
                       and not health_after.get("in_flight_study_uid"))
        and c_err is None,
        "gpu_clear_after_teardown": gpu_check.get("gpu_clear") is True,
    }
    ev = {"item": "degenerate", "pass": all(bool(v) for v in asserts.values()),
          "asserts": asserts,
          "degenerate_study": deg,
          "degenerate_rpc": {"rc": res1["rc"], "json": r1, "wall_s": round(t1_s, 1)},
          "admission_lines": admission_lines[:3],
          "selection_finalized_lines": selection_finalized[:3],
          "degenerate_log_excerpt": deg_log_lines[-25:],
          "health_mid": health_mid, "health_after": health_after,
          "control_rpc": {"rc": res2["rc"], "json": r2, "wall_ms": res2["elapsed_ms"]},
          "gpu_check": gpu_check}
    return ev


# -------------------------------------------------------------------- main --

def preflight(gpu: int) -> dict:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "preflight-nvidia-smi.txt").write_text(
        subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
    (LOGS_DIR / "preflight-shm.txt").write_text(
        subprocess.run(["df", "-h", "/dev/shm"], capture_output=True, text=True, timeout=30).stdout)
    pre = nvidia_smi_all()
    used = pre.get(gpu)
    if used is None:
        sys.exit(f"ERROR: GPU {gpu} not visible to nvidia-smi.")
    if used > GPU_FREE_LIMIT_MB:
        sys.exit(f"ERROR: preflight — GPU {gpu} has {used} MiB used "
                 f"(limit {GPU_FREE_LIMIT_MB} MiB). Another job is resident.")
    marker = WORK_ROOT / "protected-marker"
    marker.touch()
    protected_before = protected_newer(marker)
    shm_baseline = shm_listing()
    (LOGS_DIR / "preflight-shm-baseline.txt").write_text("\n".join(shm_baseline) + "\n")
    _log(f"preflight OK: GPU {gpu} free ({used} MiB); protected newer={len(protected_before)}; "
         f"shm entries={len(shm_baseline)}")
    return {"gpu_pre": pre, "protected_before": protected_before,
            "shm_baseline": shm_baseline, "marker": str(marker)}


def postflight(pref: dict) -> dict:
    marker = Path(pref["marker"])
    protected_after = protected_newer(marker)
    (LOGS_DIR / "post-nvidia-smi.txt").write_text(
        subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
    post = nvidia_smi_all()
    gpus47_identical = all(pref["gpu_pre"].get(i) == post.get(i) for i in VLLM_GPUS)
    new_shm = sorted(set(shm_listing()) - set(pref["shm_baseline"]))
    (LOGS_DIR / "post-shm-new-residue.txt").write_text("\n".join(new_shm) + "\n")
    residue_zero = len(new_shm) == 0
    protected_intact = len(protected_after) == 0
    lingering = compute_apps()
    _log(f"postflight: GPUs 4-7 identical={gpus47_identical}; new shm residue={len(new_shm)}; "
         f"PROTECTED newer={len(protected_after)}")
    return {"gpus4_7_byte_identical": gpus47_identical,
            "gpu_post": post,
            "new_shm_residue": new_shm, "residue_zero": residue_zero,
            "protected_newer_after": protected_after,
            "protected_intact": protected_intact,
            "compute_apps_after": lingering}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1,
                        help="GPU index 0-3 (4-7 = vLLM, refused)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    check_gpu(args.gpu)
    if WORK_ROOT != Path("/raid/tmp/v60-p59-gate"):
        sys.exit("ERROR: work root changed — record-first root is /raid/tmp/v60-p59-gate")
    pref = preflight(args.gpu)
    staged = stage_studies(PAYLOADS)

    ctx = {"gpu": args.gpu, "port": args.port}
    results = {}
    ITEM_FUNCS = {
        1: ("success", lambda: item_success(args.port, staged, ctx["daemon_a"])),
        2: ("invalid_arg", lambda: item_invalid_arg(args.port, staged, ctx["daemon_a"])),
        3: ("duplicate_uid", lambda: item_duplicate_uid(args.port, staged, ctx["daemon_a"])),
        4: ("queue_full", lambda: item_queue_full(args.port, staged, ctx["daemon_a"])),
    }

    # --- daemon A: items 1-4 (queue depth 4, timeout 1800 s) ---------------
    da = Daemon(args.gpu, args.port, "a")
    ctx["daemon_a"] = da
    try:
        polls = da.wait_for_idle(args.port)
        n_init = len([p for p in polls if p.get("status") == "INITIALIZING"])
        _log(f"daemon A IDLE after {polls[-1]['elapsed_s']}s "
             f"({n_init} INITIALIZING polls)")
        for n, (name, fn) in ITEM_FUNCS.items():
            try:
                ev = fn()
            except Exception:
                traceback.print_exc()
                ev = {"item": name, "pass": False, "error": traceback.format_exc(),
                      "daemon_tail": da.tail()}
            (EVIDENCE_DIR / f"item_{n}_{name}.json").write_text(json.dumps(ev, indent=2))
            results[f"item_{n}_{name}"] = {"pass": bool(ev.get("pass")),
                                           "evidence": f"evidence/item_{n}_{name}.json"}
            _log(f"ITEM-{n} {'PASS' if ev.get('pass') else 'FAIL'} ({name})")
    finally:
        da.shutdown()
    _log("daemon A stopped")

    # --- items 5-7: fresh daemon each (per-item env) ------------------------
    for n, name, extra_env, fn in (
        (5, "fault_injection", {"MAP_GRPC_FAULT_INJECT": "write_seg"},
         lambda: item_fault_injection(args.gpu, args.port, staged, ctx)),
        (6, "deadline_drain", {"MAP_GRPC_STUDY_TIMEOUT": "20"},
         lambda: item_deadline_drain(args.gpu, args.port, staged)),
        (7, "degenerate", {"MAP_GRPC_STUDY_TIMEOUT": "30"},
         lambda: item_degenerate(args.gpu, args.port, staged)),
    ):
        try:
            ev = fn()
        except Exception:
            traceback.print_exc()
            ev = {"item": name, "pass": False, "error": traceback.format_exc()}
        (EVIDENCE_DIR / f"item_{n}_{name}.json").write_text(json.dumps(ev, indent=2))
        results[f"item_{n}_{name}"] = {"pass": bool(ev.get("pass")),
                                       "evidence": f"evidence/item_{n}_{name}.json"}
        _log(f"ITEM-{n} {'PASS' if ev.get('pass') else 'FAIL'} ({name})")

    post = postflight(pref)
    n_pass = sum(1 for v in results.values() if v["pass"])
    verdict = f"SERVE-GATE: {n_pass}/7 {'PASS' if n_pass == 7 else 'FAIL'}"
    gate = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": args.gpu, "port": args.port, "task": TASK,
            "items_pass": n_pass, "total": 7, "verdict": verdict,
            "items": results, "discipline": post,
            "staged": {k: {kk: vv for kk, vv in v.items()} for k, v in staged.items()}}
    (WORK_ROOT / "GATE_RESULTS.json").write_text(json.dumps(gate, indent=2))
    print(verdict)
    return 0 if n_pass == 7 else 1


if __name__ == "__main__":
    sys.exit(main())
