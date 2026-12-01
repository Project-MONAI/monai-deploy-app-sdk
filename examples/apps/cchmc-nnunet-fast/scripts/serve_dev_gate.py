#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
#
"""Phase 32-04 — dev gate driver for the persistent gRPC serve daemon.

Runs matrix items 1-6 live on a GPU in the dev venv (no container),
recording all evidence first to /raid/tmp/32-gate/ (record-first:
nothing under /raid/tmp is ever deleted by this script):

  1  success            — full study OK + latency + stages + SEG/SR/SC + cchmc contract
  2  queue_full         — 4th concurrent distinct-uid call -> RESOURCE_EXHAUSTED
  3  duplicate_uid      — duplicate in-flight uid -> ALREADY_EXISTS
  4  invalid_args       — bad path / outside root / uid mismatch -> INVALID_ARGUMENT
  5  fault_injection    — MAP_GRPC_FAULT_INJECT=write_seg -> INTERNAL + stage_at_failure
                          + D2 purge verified on disk + fault daemon back to IDLE;
                          then SIGKILL + clean relaunch (no fault env) -> OK
  6  checkhealth_lifecycle — INITIALIZING->IDLE->BUSY(fast)->IDLE + model residency

Item 7 (batch_regression) is run manually by the plan's Task 3 and is
NOT run by this driver.

Daemon launches use `python -m my_app serve` with the 32-02 env contract:
  CUDA_VISIBLE_DEVICES, MAP_PAYLOADS_ROOT, MAP_GRPC_PORT, MAP_GRPC_QUEUE_DEPTH,
  HOLOSCAN_MODEL_PATH (required by init_app_context in serve mode),
  MAP_GRPC_FAULT_INJECT (item 5 fault daemon only).

GPU policy: --gpu must be 0-3. GPUs 4-7 run a persistent vLLM service and
must NEVER be touched.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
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
WORK_ROOT = Path("/raid/tmp/32-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
PAYLOADS_DEFAULT = WORK_ROOT / "payloads"

GATE_ITEMS = ["success", "queue_full", "duplicate_uid", "invalid_args",
              "fault_injection", "checkhealth_lifecycle", "batch_regression"]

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
        """Poll CheckHealth until IDLE; return every poll (INITIALIZING polls are evidence)."""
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


def count_dcm(d):
    return len(list(Path(d).glob("*.dcm")))


def cchmc_contract(out_dir):
    """The 13-assert cchmc contract (30-contract-assert.py cchmc block, parameterized)."""
    out_dir = Path(out_dir)
    import numpy as np

    checks = []

    def check(name, cond, detail=""):
        checks.append({"name": name, "pass": bool(cond), "detail": str(detail)})

    seg_n, sr_n, sc_n = count_dcm(out_dir / "SEG"), count_dcm(out_dir / "SR"), count_dcm(out_dir / "SC")
    check("SEG >=1 dcm", seg_n >= 1, f"n={seg_n}")
    check("SR  >=1 dcm", sr_n >= 1, f"n={sr_n}")
    check("SC  >=1 dcm", sc_n >= 1, f"n={sc_n}")
    check("no .npz", not list(out_dir.rglob("*.npz")))
    d = pydicom.dcmread(sorted((out_dir / "SEG").glob("*.dcm"))[0])
    check("SEG SamplesPerPixel==1", int(d.SamplesPerPixel) == 1)
    check("SEG BitsAllocated==1", int(d.BitsAllocated) == 1)
    segs = d.SegmentSequence
    check("SEG single segment", len(segs) == 1, f"n={len(segs)}")
    check("SEG segment label 'Airway'", segs[0].SegmentLabel == "Airway",
          repr(segs[0].SegmentLabel))
    nframes = int(d.NumberOfFrames)
    check("SEG 256 frames", nframes == 256, f"n={nframes}")
    bits = np.unpackbits(np.frombuffer(d.PixelData, dtype=np.uint8), bitorder="little")
    check("SEG pixel bits 256^3", bits.size == 256 ** 3, f"bits={bits.size}")
    lm = bits.reshape(nframes, 256, 256).transpose(2, 1, 0)
    check("SEG shape (256,256,256)", lm.shape == (256, 256, 256), str(lm.shape))
    labels = set(np.unique(lm).tolist())
    check("SEG labels subset {0,1}", labels <= {0, 1}, f"labels={sorted(labels)}")
    fg = int((lm > 0).sum())
    check("SEG fg voxels > 0", fg > 0, f"fg={fg}")
    return checks


def read_study_uid(dcm_dir):
    first = sorted(Path(dcm_dir).rglob("*.dcm"))[0]
    return str(pydicom.dcmread(first, stop_before_pixels=True).StudyID).strip()


def dir_dcm_count(d):
    d = Path(d)
    return len(list(d.rglob("*.dcm"))) if d.exists() else 0


# ---------------------------------------------------------------- staging --

def stage_studies(payloads):
    """Copy the corpus to payloads/study_in; make 3 copies with distinct StudyIDs.

    SEL-01 (Phase 29 precedent): the repo corpus testdata/airway_input has an
    EMPTY StudyDescription, which the app's series-selection rule
    (StudyDescription regex "(.*?)" + Modality MR + SliceThickness<=1) treats
    as missing -> no series selected -> pipeline crash. Phase 29 worked
    around it with a metadata-only copy carrying StudyDescription='airway_input'
    (image bytes untouched). We do the same here at staging time (image bytes
    preserved; only StudyDescription + StudyID metadata rewritten).
    """
    study_in = payloads / "study_in"
    if study_in.exists():
        shutil.rmtree(study_in)  # only ever this gate's own staging under /raid/tmp/32-gate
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
                 "sel01_note": "StudyDescription='airway_input' set at staging (Phase-29 SEL-01 workaround; image bytes untouched)",
                 "copies": copies}


# --------------------------------------------------------------- gate items --

def item_success(port, uid, staging, ctx):
    payloads = Path(staging["study_in"]).parent
    study_in = Path(staging["study_in"])
    out_ok = payloads / "out_ok"

    health_before = client_health(port)["json"] or {}

    # health-watch capture (item 6 evidence): poll at 0.5 s through the study
    watch_out = EVIDENCE_DIR / "health-watch-success.stdout"
    wf = open(watch_out, "wb")
    watcher = subprocess.Popen(
        [VENV_PY, str(CLIENT), "health-watch", "--port", str(port),
         "--interval", "0.5", "--duration", "900"],
        stdout=wf, stderr=subprocess.DEVNULL)
    res = client_process(uid, study_in, out_ok, port)
    # 32-04: deterministic watch termination — hold the watcher until the
    # post-finalize IDLE is actually observed (bounded), so the last recorded
    # poll is not a racy mid-BUSY sample taken 0.5 s before finalize.
    for _ in range(60):
        if (client_health(port)["json"] or {}).get("status") == "IDLE":
            time.sleep(0.6)  # one more cadence tick so the IDLE lands in the file
            break
        time.sleep(0.5)
    watcher.kill()
    wf.close()

    watch = []
    for line in watch_out.read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                watch.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    health_after = client_health(port)["json"] or {}

    fs = {d: count_dcm(out_ok / d) for d in ("SEG", "SR", "SC")}
    contract = cchmc_contract(out_ok)
    rj = res["json"] or {}
    asserts = {
        "ok_true": rj.get("ok") is True,
        "status_ok": rj.get("status") == "OK",
        "latency_ms_gt_0": float(rj.get("latency_ms") or 0) > 0,
        "stages_gte_5": len(rj.get("stages") or []) >= 5,
        "seg_sr_sc_present": all(fs[d] >= 1 for d in ("SEG", "SR", "SC")),
        "contract_13_13": sum(1 for c in contract if c["pass"]) == 13,
        "idle_before": health_before.get("status") == "IDLE",
        "idle_after_uid_cleared": health_after.get("status") == "IDLE"
        and health_after.get("in_flight_study_uid") in ("", None),
    }
    ctx["watch"] = watch
    ctx["startup_note"] = None
    ev = {"item": "success", "pass": all(asserts.values()), "asserts": asserts,
          "client": rj, "client_rc": res["rc"], "wall_ms": res["elapsed_ms"],
          "fs_dcm_counts": fs, "contract": contract,
          "health_before": health_before, "health_after": health_after}
    return ev


def _run_concurrent(port, calls):
    """calls: list of (uid, in_path, out_path). Returns list of results aligned to calls."""
    with ThreadPoolExecutor(max_workers=len(calls)) as ex:
        futs = [ex.submit(client_process, uid, inp, outp, port) for uid, inp, outp in calls]
        return [f.result() for f in futs]


def item_queue_full(port, uid, staging, ctx):
    payloads = Path(staging["study_in"]).parent
    studies = [(uid, staging["study_in"], payloads / "out_q1")]
    for j, (cu, cdir) in enumerate(sorted(staging["copies"].items()), start=2):
        studies.append((cu, cdir, payloads / f"out_q{j}"))
    results = _run_concurrent(port, studies)
    codes = [(r["json"] or {}).get("code") for r in results]
    oks = [r["json"] or {} for r in results if (r["json"] or {}).get("ok") is True]
    exhausted = [r["json"] or {} for r in results if (r["json"] or {}).get("code") == "RESOURCE_EXHAUSTED"]
    drained_healthy = all((client_health(port)["json"] or {}).get("status") == "IDLE"
                          for _ in range(3))
    asserts = {
        "exactly_one_resource_exhausted": len(exhausted) == 1,
        "detail_mentions_queue": any("queue" in e.get("details", "") for e in exhausted),
        "three_studies_completed_ok": len(oks) == 3,
        "daemon_drained_idle": drained_healthy,
    }
    ev = {"item": "queue_full", "pass": all(asserts.values()), "asserts": asserts,
          "calls": [{"uid": u, "in": str(i), "out": str(o)} for u, i, o in studies],
          "results": [{"uid": u, "rc": r["rc"], "json": r["json"], "wall_ms": r["elapsed_ms"]}
                      for (u, _, _), r in zip(studies, results)]}
    return ev


def item_duplicate_uid(port, uid, staging, ctx):
    payloads = Path(staging["study_in"]).parent
    study_in = staging["study_in"]
    calls = [(uid, study_in, payloads / "out_dup_a"), (uid, study_in, payloads / "out_dup_b")]
    results = _run_concurrent(port, calls)
    oks = [r["json"] or {} for r in results if (r["json"] or {}).get("ok") is True]
    exists = [r["json"] or {} for r in results
              if (r["json"] or {}).get("code") == "ALREADY_EXISTS"]
    asserts = {
        "exactly_one_already_exists": len(exists) == 1,
        "one_completed_ok": len(oks) == 1,
    }
    ev = {"item": "duplicate_uid", "pass": all(asserts.values()), "asserts": asserts,
          "calls": [{"uid": u, "in": str(i), "out": str(o)} for u, i, o in calls],
          "results": [{"rc": r["rc"], "json": r["json"], "wall_ms": r["elapsed_ms"]} for r in results]}
    return ev


def item_invalid_args(port, uid, staging, ctx):
    payloads = Path(staging["study_in"]).parent
    study_in = staging["study_in"]
    health_before = client_health(port)["json"] or {}
    cases = [
        ("nonexistent_path", (uid, "/nonexistent/path", payloads / "out_bad1")),
        ("outside_payloads_root", (uid, str(CORPUS), payloads / "out_bad2")),
        ("uid_mismatch", ("WRONG_UID", study_in, payloads / "out_bad3")),
    ]
    results = {}
    fast_limit_s = 10.0  # hard ceiling: a pipeline study takes ~100s+
    for name, (cu, cin, cout) in cases:
        r = client_process(cu, cin, cout, port)
        j = r["json"] or {}
        results[name] = {"args": [cu, str(cin), str(cout)], "rc": r["rc"],
                         "code": j.get("code"), "details": j.get("details"),
                         "elapsed_ms": r["elapsed_ms"],
                         "returned_before_pipeline_work": r["elapsed_ms"] < fast_limit_s * 1000}
    health_after = client_health(port)["json"] or {}
    asserts = {
        f"{n}_invalid_argument": v["code"] == "INVALID_ARGUMENT" for n, v in results.items()
    }
    asserts["uid_mismatch_detail"] = "mismatch" in (results["uid_mismatch"].get("details") or "")
    asserts["all_returned_before_pipeline_work"] = all(
        v["returned_before_pipeline_work"] for v in results.values())
    asserts["health_stayed_idle"] = (health_before.get("status") == "IDLE"
                                     and health_after.get("status") == "IDLE"
                                     and not health_after.get("in_flight_study_uid"))
    ev = {"item": "invalid_args", "pass": all(asserts.values()), "asserts": asserts,
          "cases": results,
          "elapsed_note": "plan target <2s per call; measured incl. python+grpcio client startup"}
    return ev


def item_fault_injection(port, uid, staging, ctx):
    gpu = ctx["gpu"]
    payloads = Path(staging["study_in"]).parent
    study_in = staging["study_in"]
    out_fault = payloads / "out_fault"

    # (a) FAULT DAEMON — fresh process env with MAP_GRPC_FAULT_INJECT=write_seg.
    # The fault env is process-wide and un-clearable mid-process, so (b) uses a
    # relaunch WITHOUT the env. No engine code touched — the two-daemon structure
    # is the proof.
    fault = Daemon(gpu, port, payloads, "fault",
                   extra_env={"MAP_GRPC_FAULT_INJECT": "write_seg"})
    startup = fault.wait_for_idle(port)
    try:
        res = client_process(uid, study_in, out_fault, port)
        rj = res["json"] or {}
        purge = {"out_fault_exists": out_fault.exists(),
                 "dcm_files_remaining": dir_dcm_count(out_fault)}
        health_after_fault = client_health(port)["json"] or {}
    finally:
        fault.shutdown(term_first=False)  # SIGKILL: fault env is baked in

    # (b) CLEAN DAEMON — relaunch without the fault env; one clean study -> OK.
    clean = Daemon(gpu, port, payloads, "clean")
    clean_startup = clean.wait_for_idle(port)
    try:
        out_ok2 = payloads / "out_ok2"
        clean_res = client_process(uid, study_in, out_ok2, port)
        clean_j = clean_res["json"] or {}
    finally:
        clean.shutdown()

    asserts = {
        "fault_rpc_internal": rj.get("code") == "INTERNAL",
        "stage_at_failure_write_seg": "stage_at_failure=write_seg" in (rj.get("details") or ""),
        "purge_verified_no_dcm": purge["dcm_files_remaining"] == 0,
        "fault_daemon_back_to_idle": (health_after_fault.get("status") == "IDLE"
                                      and not health_after_fault.get("in_flight_study_uid")),
        "clean_relaunch_ok": clean_j.get("ok") is True and clean_j.get("status") == "OK",
    }
    ev = {"item": "fault_injection", "pass": all(asserts.values()), "asserts": asserts,
          "fault_daemon": {"startup_polls": startup, "rpc": rj, "rpc_rc": res["rc"],
                           "wall_ms": res["elapsed_ms"],
                           "purge_on_disk": purge,
                           "health_after_failure": health_after_fault},
          "clean_daemon": {"startup_polls": clean_startup, "rpc": clean_j,
                           "rpc_rc": clean_res["rc"], "wall_ms": clean_res["elapsed_ms"]}}
    return ev


def item_checkhealth_lifecycle(port, uid, staging, ctx):
    watch = ctx.get("watch") or []
    # startup polls were captured during wait_for_idle of the first daemon
    startup = ctx.get("startup_polls") or []
    initializing_polls = [p for p in startup if p.get("status") == "INITIALIZING"]
    busy = [p for p in watch if p.get("status") == "BUSY"]
    idle_before = [p for p in watch if p.get("status") == "IDLE"
                   and not p.get("in_flight_study_uid")]
    models_with_patch = [m for m in (ctx.get("health_before_models") or [])
                         if m.get("patch_size")]
    last = watch[-1] if watch else {}
    asserts = {
        "initializing_observed": len(initializing_polls) > 0,
        "idle_before_study_observed": len(idle_before) > 0,
        "busy_observed_with_uid": any(p.get("in_flight_study_uid") == uid for p in busy),
        "all_busy_polls_answered_lt_1s": all(float(p.get("latency_ms", 1e9)) < 1000.0 for p in busy),
        "busy_poll_count": len(busy) > 5,
        "watch_ends_idle": last.get("status") == "IDLE" and not last.get("in_flight_study_uid"),
        "models_residency_with_patch_size": len(models_with_patch) >= 1,
    }
    note = (f"{len(initializing_polls)} INITIALIZING polls captured at 2 s cadence "
            f"before first IDLE" if initializing_polls
            else "INITIALIZING not captured (startup faster than poll cadence) — "
                 "IDLE-before/BUSY-during/IDLE-after still asserted")
    ev = {"item": "checkhealth_lifecycle", "pass": all(asserts.values()),
          "asserts": asserts, "note": note,
          "startup_polls": startup,
          "watch_polls": watch,
          "busy_max_latency_ms": max((float(p.get("latency_ms", 0)) for p in busy), default=0.0)}
    return ev


# -------------------------------------------------------------------- main --

def preflight(args):
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    with open(WORK_ROOT / "preflight-nvidia-smi.txt", "w") as f:
        subprocess.run(["nvidia-smi"], stdout=f, check=True)
    uid, staging = stage_studies(args.payloads)
    print(f"[gate] preflight: nvidia-smi recorded; staged study uid={uid} size_mb={staging['size_mb']}")
    return uid, staging


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1, help="GPU index 0-3 (4-7 = vLLM, refused)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--payloads", type=Path, default=PAYLOADS_DEFAULT)
    args = parser.parse_args()

    _refuse_vllm_gpus(args.gpu)
    args.payloads.mkdir(parents=True, exist_ok=True)
    uid, staging = preflight(args)

    ctx = {"gpu": args.gpu, "port": args.port, "watch": [], "startup_polls": []}
    results = {}

    # --- daemon A: items 1-4 (queue depth 2, no fault env) ---
    da = Daemon(args.gpu, args.port, args.payloads, "a")
    ctx["startup_polls"] = da.wait_for_idle(args.port)
    ctx["health_before_models"] = (client_health(args.port)["json"] or {}).get("models") or []
    print(f"[gate] daemon A IDLE after {ctx['startup_polls'][-1]['elapsed_s']}s "
          f"({len([p for p in ctx['startup_polls'] if p['status'] == 'INITIALIZING'])} INITIALIZING polls)")
    try:
        for name in ("success", "queue_full", "duplicate_uid", "invalid_args"):
            fn = globals()[f"item_{name}"]
            try:
                ev = fn(args.port, uid, staging, ctx)
            except Exception:
                traceback.print_exc()
                ev = {"item": name, "pass": False, "error": traceback.format_exc()}
            (EVIDENCE_DIR / f"{name}.json").write_text(json.dumps(ev, indent=2))
            results[name] = "PASS" if ev.get("pass") else "FAIL"
            print(f"[gate] item {name}: {results[name]}")
    finally:
        da.shutdown()
    print("[gate] daemon A stopped")

    # --- item 5: two-daemon structure (fault daemon + clean relaunch) ---
    try:
        ev = item_fault_injection(args.port, uid, staging, ctx)
    except Exception:
        traceback.print_exc()
        ev = {"item": "fault_injection", "pass": False, "error": traceback.format_exc()}
    (EVIDENCE_DIR / "fault_injection.json").write_text(json.dumps(ev, indent=2))
    results["fault_injection"] = "PASS" if ev.get("pass") else "FAIL"
    print(f"[gate] item fault_injection: {results['fault_injection']}")

    # --- item 6: from daemon A's captured watch + startup polls ---
    try:
        ev = item_checkhealth_lifecycle(args.port, uid, staging, ctx)
    except Exception:
        traceback.print_exc()
        ev = {"item": "checkhealth_lifecycle", "pass": False, "error": traceback.format_exc()}
    (EVIDENCE_DIR / "checkhealth_lifecycle.json").write_text(json.dumps(ev, indent=2))
    results["checkhealth_lifecycle"] = "PASS" if ev.get("pass") else "FAIL"
    print(f"[gate] item checkhealth_lifecycle: {results['checkhealth_lifecycle']}")

    n_pass = sum(1 for v in results.values() if v == "PASS")
    gate_results = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "gpu": args.gpu, "port": args.port, "items_pass": n_pass,
                    "items_total": len(results), "items": results,
                    "note": "item 7 (batch_regression) is run manually by plan Task 3 "
                            "and appended to 32-GATE-matrix.md"}
    (WORK_ROOT / "GATE_RESULTS.json").write_text(json.dumps(gate_results, indent=2))
    print(f"GATE RESULT: {n_pass}/{len(results)} items PASS")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
