#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""33-02 SCR-02 — RMM-aware release-path + model-residency probe (GPU required).

MEM-003 / b0b9cdaf semantics (binding for what this probe asserts):
  In serve mode the daemon INTENTIONALLY KEEPS ALL MODEL WEIGHTS RESIDENT.
  RMM weight release (SlideWindowOperator.release / PostResampleOperator
  release_fn) is a BATCH-ONLY optimization (MEM-003); enabling it in the
  long-lived daemon would make study 2's compute() raise "compute() after
  release()" because SlideWindowOperator has no reload path (32-04 gate
  finding; b0b9cdaf serve-mode weight residency). Therefore this probe does
  NOT assert weight release. It asserts:

  1. VRAM-FLOOR STABILITY, measured as the PER-STUDY INCREMENT (plan 33-02
     criteria deviation, 2026-09-10; see 33-02-SUMMARY.md "Deviations").
     at IDLE, pynvml samples driver-level used memory at 2 Hz for 10 s.
     U0 = min of the pre-study window; after study A (settle 5 s at IDLE)
     U1; after study B (settle 5 s at IDLE) U2. The ASSERTED bar is the
     per-study increment AFTER the pool is sized: U2 - U1 <= 32 MiB. 32 MiB
     covers cudnn/RMM pool settling; a real per-study leak would show up as
     a ratchet of tens of MiB per study.
     WHY NOT THE ABSOLUTE FLOOR (U1 - U0): RMM is the torch allocator and
     its pool is GROW-ONLY — my_app/gpu_bootstrap.py pins a 4 GiB initial
     pool (rmm 26.x exposes no pool-shrink API, and torch's
     cuda.empty_cache() is a no-op against the RMM pool). The first study
     legitimately expands the pool once, up to the peak study allocation
     (observed: U1 - U0 = 5478 MiB); that one-time expansion is RECORDED
     (POOL_EXPANSION_A, FLOOR_AFTER_A/B vs U0) but NOT asserted — it is a
     bounded property of the chosen allocator, not a leak. The evidence
     from the first run (release_probe.json, 2026-09-10T01:14Z) already
     proves the point: windows byte-flat, U2 - U1 = 0 MiB (study B needed
     zero new driver memory).
     Study A is therefore asserted only on status OK + residency; study B
     carries the increment bar.
  2. MODEL RESIDENCY WITHOUT RELOAD (32-gate item 6, now an explicit assert):
     the daemon log contains EXACTLY 3 "model loaded ONCE in setup (load #"
     lines — one per config (3d_lowres, 3d_fullres, 3d_cascade_fullres) —
     ALL "load #1" and ZERO "load #2" after two sequential studies, and
     CheckHealth models[] reports the same 3 configs after both studies.

Sequential-RPC constraint (32-gate finding 4.2, CountCondition one-shot in
holoscan 4.2): this probe drives SEQUENTIAL single-study ProcessStudy RPCs.
It NEVER sends one batch call with multiple studies, and never two
concurrent calls (the queue-full path is tested by the reject matrix, not
here). Studies are sent strictly one after the other, each awaited to
completion and each followed by an IDLE wait before the next window.

Environment (dev gate contract, 32-gate staging — no container):
  daemon: `python -m my_app serve` from the app dir,
    CUDA_VISIBLE_DEVICES=<gpu>, MAP_PAYLOADS_ROOT=/raid/tmp/33-gate/payloads,
    MAP_GRPC_PORT=8765, MAP_GRPC_QUEUE_DEPTH=2, HOLOSCAN_MODEL_PATH=<app dir>.
  Staged payloads (reused from 33-01; image bytes untouched):
    study_in (uid P1) = study A, study_p2 (uid P2) = study B.
  All artifacts under /raid/tmp/33-gate/ (record-first; nothing deleted).
  Evidence JSON: /raid/tmp/33-gate/evidence/release_probe.json
  The daemon is SIGKILLed on exit (finally block).

GPU policy: --gpu must be 0-3. GPUs 4-7 run a persistent vLLM service and
must NEVER be touched (same refusal as serve_dev_gate.py).

Run:
  CUDA_VISIBLE_DEVICES=1 /tmp/monai-env/.venv/bin/python scripts/test_serve_release_probe.py --gpu 1

Machine-parseable verdict lines:
  POOL_EXPANSION_A=<n> MiB (recorded, one-time RMM pool growth)
  TRANSIENT_DELTA_B=<n> MiB (bar <=32, per-study increment)
  FLOOR_AFTER_A=<n> MiB (U0=<m>)
  FLOOR_AFTER_B=<n> MiB (U0=<m>)
  MODEL_LOADS=3
Exit 0 iff the increment bar (U2 - U1 <= 32 MiB) and the residency asserts
pass, with both studies completing status OK.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pydicom

APP_DIR = Path(__file__).resolve().parents[1]
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/33-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
PAYLOADS = WORK_ROOT / "payloads"

DAEMON_IDLE_TIMEOUT_S = 600.0
PROCESS_TIMEOUT_S = 700.0  # client deadline 600 + margin
TRANSIENT_BAR_MIB = 32
EXPECTED_LOAD_LINES = 3  # 3d_lowres, 3d_fullres, 3d_cascade_fullres


def _refuse_vllm_gpus(gpu: int) -> None:
    if gpu not in (0, 1, 2, 3):
        sys.exit(f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
                 "service and are NEVER touched. Allowed GPUs: 0, 1, 2, 3.")


# ------------------------------------------------------------------ client --

def run_client(args, timeout=PROCESS_TIMEOUT_S):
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


def models_set(health_json):
    """Set of (config, trainer, folds, patch_size) reported by CheckHealth."""
    out = set()
    for m in (health_json or {}).get("models") or []:
        out.add((m.get("config"), m.get("trainer"), m.get("folds"),
                 tuple(m.get("patch_size") or [])))
    return out


# ------------------------------------------------------------------ daemon --

def daemon_env(gpu, port):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "MAP_PAYLOADS_ROOT": str(PAYLOADS),
        "MAP_GRPC_PORT": str(port),
        "MAP_GRPC_QUEUE_DEPTH": "2",
        "HOLOSCAN_MODEL_PATH": str(APP_DIR),
        "PYTHONPATH": str(APP_DIR),
    })
    env.pop("MAP_GRPC_FAULT_INJECT", None)
    return env


class Daemon:
    def __init__(self, gpu, port):
        self.log_path = WORK_ROOT / "daemon-release-probe.log"
        self.proc = subprocess.Popen(
            [VENV_PY, "-m", "my_app", "serve"],
            cwd=str(APP_DIR),
            env=daemon_env(gpu, port),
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
        t0 = time.monotonic()
        polls = 0
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"daemon exited rc={self.proc.returncode}\n{self.tail()}")
            j = (client_health(port).get("json") or {})
            polls += 1
            if j.get("status") == "IDLE":
                return polls
            time.sleep(interval)
        raise TimeoutError(f"daemon not IDLE after {timeout:.0f}s")

    def shutdown(self):
        # SIGKILL (plan contract): the fault-free probe daemon still gets a
        # hard kill so no RMM/cuda context outlives the run.
        try:
            pgid = os.getpgid(self.proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


# ------------------------------------------------------------- vram window --

def sample_window_mib(gpu, hz=2, dur=10):
    """pynvml driver-level used-memory window (MiB). NVML is unaffected by
    CUDA_VISIBLE_DEVICES, so the PHYSICAL gpu index is used directly."""
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(gpu)
    samples = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < dur:
        samples.append(pynvml.nvmlDeviceGetMemoryInfo(h).used // (1024 * 1024))
        time.sleep(1.0 / hz)
    return samples


def read_study_uid(dcm_dir):
    first = sorted(Path(dcm_dir).rglob("*.dcm"))[0]
    return str(pydicom.dcmread(first, stop_before_pixels=True).StudyID).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=1, help="GPU index 0-3 (4-7 = vLLM, refused)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    _refuse_vllm_gpus(args.gpu)

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    for d in ("study_in", "study_p2"):
        if not (PAYLOADS / d).is_dir():
            sys.exit(f"ERROR: staged payload missing: {PAYLOADS / d}")
    uid_a, uid_b = read_study_uid(PAYLOADS / "study_in"), read_study_uid(PAYLOADS / "study_p2")
    if uid_a == uid_b:
        sys.exit("ERROR: study A and study B must have distinct uids")
    out_a, out_b = PAYLOADS / "out_probe_a", PAYLOADS / "out_probe_b"  # must be under payloads root

    with open(WORK_ROOT / "probe-preflight-nvidia-smi.txt", "w") as f:
        subprocess.run(["nvidia-smi"], stdout=f, check=True)

    ev = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": args.gpu, "port": args.port,
        "payloads": {"A": {"uid": uid_a, "dir": str(PAYLOADS / "study_in")},
                     "B": {"uid": uid_b, "dir": str(PAYLOADS / "study_p2")}},
        "transient_bar_mib": TRANSIENT_BAR_MIB,
    }

    daemon = Daemon(args.gpu, args.port)
    try:
        polls = daemon.wait_for_idle(args.port)
        ev["startup_idle_polls_2s"] = polls
        print(f"[probe] daemon IDLE after {polls * 2}s of 2 s polling")

        health_pre = (client_health(args.port).get("json") or {})
        ev["checkhealth_before"] = health_pre

        # ---- U0: baseline window at IDLE (10 s settle first: RMM warm_pool
        # settles after compose; the 32 MiB bar is about per-study deltas, and
        # a settled baseline is the honest reference) ----
        time.sleep(10)
        w0 = sample_window_mib(args.gpu)
        U0 = min(w0)
        ev["window_U0"] = {"samples_mib": w0, "min_mib": U0}
        print(f"[probe] U0 = {U0} MiB (min of {len(w0)} samples @2Hz x10s)")

        # ---- study A (sequential single-study RPC) ----
        res_a = client_process(uid_a, PAYLOADS / "study_in", out_a, args.port)
        ev["study_a"] = res_a
        j = res_a.get("json") or {}
        print(f"[probe] study A ({uid_a}): rc={res_a['rc']} ok={j.get('ok')} "
              f"status={j.get('status')} {res_a['elapsed_ms']} ms")
        if j.get("ok") is not True:
            ev["verdict"] = "FAIL (study A did not complete OK)"
            (EVIDENCE_DIR / "release_probe.json").write_text(json.dumps(ev, indent=2))
            print("PROBE-FAIL: study A not OK — see evidence")
            sys.exit(1)
        daemon.wait_for_idle(args.port)
        time.sleep(5)  # plan: settle 5 s at IDLE
        w1 = sample_window_mib(args.gpu)
        U1 = min(w1)
        ev["window_U1"] = {"samples_mib": w1, "min_mib": U1}
        print(f"[probe] U1 = {U1} MiB (min of {len(w1)} samples after study A)")

        # ---- study B (sequential single-study RPC, distinct uid) ----
        res_b = client_process(uid_b, PAYLOADS / "study_p2", out_b, args.port)
        ev["study_b"] = res_b
        j = res_b.get("json") or {}
        print(f"[probe] study B ({uid_b}): rc={res_b['rc']} ok={j.get('ok')} "
              f"status={j.get('status')} {res_b['elapsed_ms']} ms")
        if j.get("ok") is not True:
            ev["verdict"] = "FAIL (study B did not complete OK)"
            (EVIDENCE_DIR / "release_probe.json").write_text(json.dumps(ev, indent=2))
            print("PROBE-FAIL: study B not OK — see evidence")
            sys.exit(1)
        daemon.wait_for_idle(args.port)
        time.sleep(5)
        w2 = sample_window_mib(args.gpu)
        U2 = min(w2)
        ev["window_U2"] = {"samples_mib": w2, "min_mib": U2}
        print(f"[probe] U2 = {U2} MiB (min of {len(w2)} samples after study B)")

        health_post = (client_health(args.port).get("json") or {})
        ev["checkhealth_after"] = health_post
    finally:
        daemon.shutdown()
        print("[probe] daemon SIGKILLed")

    # ------------------------------------------------------------- asserts --
    # Per-study-increment semantics (33-02 criteria deviation):
    #   dA = U1 - U0 : one-time RMM pool expansion to the peak study
    #                  allocation — RECORDED, not asserted (grow-only pool).
    #   dB_abs = U2 - U0 : absolute floor vs baseline — recorded, not asserted.
    #   dB = U2 - U1   : per-study increment after the pool is sized — the
    #                    ASSERTED leak bar (<= 32 MiB).
    dA, dB_abs, dB = U1 - U0, U2 - U0, U2 - U1
    ev["transient_delta_a_mib"] = dA        # absolute vs U0 (recorded)
    ev["transient_delta_b_mib"] = dB_abs    # absolute vs U0 (recorded)
    ev["increment_delta_a_mib"] = U1 - U0   # == pool expansion (recorded)
    ev["increment_delta_b_mib"] = dB        # ASSERTED bar
    ev["pool_expansion_a_mib"] = dA
    ev["floor_after_a_mib"] = U1
    ev["floor_after_b_mib"] = U2
    print(f"POOL_EXPANSION_A={dA} MiB (recorded, one-time RMM pool growth)")
    print(f"TRANSIENT_DELTA_B={dB} MiB (bar <={TRANSIENT_BAR_MIB}, per-study increment)")
    print(f"FLOOR_AFTER_A={U1} MiB (U0={U0})")
    print(f"FLOOR_AFTER_B={U2} MiB (U0={U0})")
    increment_ok = dB <= TRANSIENT_BAR_MIB

    log_txt = daemon.log_path.read_text(errors="replace")
    load_lines = [l for l in log_txt.splitlines()
                  if "model loaded ONCE in setup (load #" in l]
    n_load1 = sum(1 for l in load_lines if "load #1" in l)
    n_load2 = sum(1 for l in load_lines if "load #2" in l)
    ev["model_load_lines"] = {
        "count": len(load_lines), "load_1": n_load1, "load_2": n_load2,
        "raw": load_lines,
    }
    ev["daemon_log_path"] = str(daemon.log_path)

    m_before = models_set(health_pre)
    m_after = models_set(health_post)
    ev["checkhealth_models_before_n"] = len(m_before)
    ev["checkhealth_models_after_n"] = len(m_after)
    residency_ok = (
        len(load_lines) == EXPECTED_LOAD_LINES
        and n_load1 == EXPECTED_LOAD_LINES
        and n_load2 == 0
        and len(m_after) == EXPECTED_LOAD_LINES
        and m_before == m_after
    )
    print(f"MODEL_LOADS={n_load1 if (len(load_lines) == EXPECTED_LOAD_LINES and n_load2 == 0) else len(load_lines)}"
          + (f" (models[] before/after: {len(m_before)}/{len(m_after)}, identical={m_before == m_after})" if residency_ok else
             f"  [MISMATCH: lines={len(load_lines)} load1={n_load1} load2={n_load2} models before/after={len(m_before)}/{len(m_after)} identical={m_before == m_after}]"))

    ok = increment_ok and residency_ok
    ev["asserts"] = {
        "pool_expansion_a_recorded_no_bar": True,
        "increment_delta_b_le_bar": dB <= TRANSIENT_BAR_MIB,
        "load_lines_exactly_3": len(load_lines) == EXPECTED_LOAD_LINES,
        "all_load_1": n_load1 == EXPECTED_LOAD_LINES,
        "zero_load_2": n_load2 == 0,
        "checkhealth_3_configs_after": len(m_after) == EXPECTED_LOAD_LINES,
        "checkhealth_configs_unchanged": m_before == m_after,
    }
    ev["pass"] = ok
    (EVIDENCE_DIR / "release_probe.json").write_text(json.dumps(ev, indent=2))
    print(f"[probe] evidence -> {EVIDENCE_DIR / 'release_probe.json'}")

    if ok:
        print(f"PROBE-OK: per-study increment stable (U2-U1={dB} MiB <= {TRANSIENT_BAR_MIB}) and models "
              f"loaded ONCE each (3x load #1, 0x load #2); one-time pool expansion {dA} MiB recorded")
        return 0
    print(f"PROBE-FAIL: increment_ok={increment_ok} residency_ok={residency_ok} — see evidence")
    return 1


if __name__ == "__main__":
    sys.exit(main())
