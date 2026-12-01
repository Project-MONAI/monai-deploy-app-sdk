#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
#
"""Phase 33-03 — >=3-different-shape sequential VRAM soak (SCR-02, GPU 1, venv, no container).

Runs THREE genuinely different study shapes through the persistent serve
daemon as SEQUENTIAL single-study ProcessStudy RPCs (NEVER a multi-study
batch call — the multi-study cascade is known-broken on study 2+ per the
32-gate CountCondition finding 4.2) and asserts NO VRAM ratchet while the
models stay resident:

  B0 = min of a 2 Hz x 10 s pynvml window at IDLE before any study
       (the model-resident baseline — CheckHealth models[] must list the
       3 configs before AND after all three studies)
  A  = study 1: status OK + residency only; the post-study floor B1 and
       pool_expansion_a = B1 - B0 are RECORDED, NOT asserted
  B  = study 2: increment ratchet R_B = B2 - B1 <= 64 MiB (ASSERTED)
  C  = study 3: increment ratchet R_C = B3 - B2 <= 64 MiB (ASSERTED)
  D  = repeat of study A (S44238) after C — RECORDED ONLY (no bar): the
       pool floor now sits at C's high-water mark, so re-running the small
       study A must not grow the floor meaningfully (direct same-run
       no-leak check; increment = floor_D - floor_C is printed + recorded)
  final: VRAM-RATCHET-MAX = max(R_B, R_C) <= 64 MiB AND /dev/shm
         residue == 0 (RESIDUE=0)

RATCHET CRITERION — RE-BASED TO PER-STUDY INCREMENT (recorded decision,
not assumed): the original plan criterion was "post-study VRAM returns to
the pre-run baseline B0 within 64 MiB for all three shapes". That is
impossible to satisfy by architecture, not by a leak: the RMM pool is
torch's CUDA allocator and is GROW-ONLY — my_app/gpu_bootstrap.py pins a
4 GiB initial pool and reinitializes with the torch-allocator call, and
rmm 26.x exposes no pool-shrink API (33-02-SUMMARY deviation #4, settled
by the 33-02 release probe: a flat post-study window with U2-U1 = 0 MiB
while the one-time expansion U1-U0 = 5478 MiB was recorded, not asserted).
The absolute floor therefore cannot return to the pre-run baseline after
the first study. The operational leak bar is the per-study INCREMENT
floor-to-floor (R_i = B_i - B_{i-1}): any un-freed per-study buffer would
ratchet the floor up study over study, while a healthy daemon shows
R_i ~ 0 (RMM reuses the pool; the LRU-bounded shape caches (33-02) cap
the rest). The one-time pool expansion on study A (B1 - B0) is recorded
in the evidence and printed, but NOT asserted. The 64 MiB bar covers
cuDNN-workspace / RMM settling noise (Phase-18 VRAM-watch precedent:
2 Hz pynvml sampling for exactly this). This re-base is recorded in the
evidence JSON (criterion_rebase key) — it supersedes one plan criterion
per the orchestrator decision, citing gpu_bootstrap.py +
33-02-SUMMARY deviation #4.

STUDY C SUBSTITUTION (Rule-1 deviation, orchestrator-approved, recorded
not assumed): the plan's original study C was
/raid/map_outputs/ct_ts_validation/tcia-dcm/cpu/08-24-2007-NA-CT-31322
(uid S31322, 345 slices; resamples to ~654x981x654 ≈ 420 M 1 mm
voxels). A prior partial soak run OOMed the 40 GB A100 on it: the RMM
pool extension was refused by the driver (failed allocs 384.1 MiB in
the lowres slidewindow and 3.126 GiB in the fullres slidewindow at
40381/40960 MiB used; see /raid/tmp/33-gate/evidence/
vram_soak_partial.json + daemon-soak-soak.log). This is EXPECTED:
S31322 lives in the cpu/ partition of the v3.4 corpus — one of 25 of
384 studies documented as NOT fitting GPU (334 in gpu/) — which is
exactly why it was partitioned there. Orchestrator decision: substitute
S31322 with /raid/map_outputs/ct_ts_validation/tcia-dcm/gpu/
12-04-2007-NA-CT-61512 (uid S61512, 300 slices, ~157 M 1 mm voxels;
predicted peak ~18–20 GiB — comfortably fits the 40 GB A100). The
SCR-02 must-have (≥3 genuinely different shapes from the PROTECTED TCIA
tree) is preserved: A=S44238 (42 slices), B=S64199 (217), C=S61512
(300) are pairwise distinct in slice count, and the pairwise-distinct
(n_slices, rows, cols) assert below still runs on the three chosen
studies.

WHY THESE STUDIES: the v2.2 gate trio (A and B as planned; C substituted
per the deviation above), established by the v3.4 corpus work as three
genuinely different CT shapes (different slice counts and volumes;
recorded (n_slices, rows, cols) tuples are asserted pairwise distinct in
at least one dimension — here all three differ in n_slices). The
PROTECTED TCIA tree (/raid/map_outputs/ct_ts_validation/tcia-dcm) is
opened READ-ONLY; staged copies live under /raid/tmp/33-gate/payloads/.
Staging patches Modality->MR and SliceThickness->1.0 (header-only)
BECAUSE the app's series rule is `Modality: (?i)MR` + `SliceThickness <=
1`. SEGMENTATION OUTPUT IS NOT VALIDATED IN THE SOAK: CT is run through
the airway pipeline solely to exercise three distinct shapes/volumes;
only status OK, memory, and residency are measured.

Tolerance rationale (bar <= 64 MiB): per-study full-volume allocation is
~1 GiB (airway plans.json budget total ~0.97 GiB; larger for these CT
volumes), so any un-freed per-study buffer would show as a ratchet of at
least tens of MiB per study; 64 MiB covers cudnn-workspace / RMM-pool
settling noise.

GPU policy: --gpu must be 0-3. GPUs 4-7 run a persistent vLLM service and
must NEVER be touched (preflight/post nvidia-smi recorded; vLLM residency
re-asserted after the run). /dev/shm df pre/post. Evidence recorded first
to /raid/tmp/33-gate/evidence/ AND committed copies (33-soak-evidence.json
+ 33-soak-samples.csv) into the phase dir.

Daemon launch: `python -m my_app serve`, 32-gate env contract (CUDA_
VISIBLE_DEVICES, MAP_PAYLOADS_ROOT, MAP_GRPC_PORT, MAP_GRPC_QUEUE_DEPTH=2,
HOLOSCAN_MODEL_PATH). Startup IDLE wait bounded 600 s. Daemon SIGKILLed
on exit. Client deadline for this soak is extended 600 -> 2400 s (and
MAP_GRPC_STUDY_TIMEOUT -> 2700) because study C (345 CT slices)
extrapolates to ~16 min of pipeline work; the documented 600 s long-RPC
deadline is unchanged in the app.

Exit 0 iff studies A-D all OK, R_B <= 64, R_C <= 64, residency 3 configs
before AND after, and RESIDUE=0. Study D is recorded, never asserted.

SAMPLER FIX (2026-09-10 correction): the original harness never reset
Sampler.rows, so per-phase row lists accumulated across phases and every
post_* floor came out as min of ALL accumulated rows (always the B0
sample), reporting a spurious ratchet=0. start() now resets self.rows;
the evidence from commit 2540161d (reported PASS) is superseded by this
honest run — see the harness_fix evidence key and 33-03-SUMMARY.
"""

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pynvml

APP_DIR = Path(__file__).resolve().parents[1]
TCIA = Path("/raid/map_outputs/ct_ts_validation/tcia-dcm")
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
STAGE = Path(__file__).resolve().parent / "stage_study.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/33-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
PAYLOADS_DEFAULT = WORK_ROOT / "payloads"
PHASE_DIR = APP_DIR.parents[2] / ".planning" / "phases" / "33-scratch-memory-residency"

# Three genuinely different CT shapes (v2.2 gate trio; C substituted per
# the docstring deviation: S31322 OOMs the A100 — it is a cpu/ study).
# PROTECTED tree — READ-ONLY source; staged copies only.
STUDIES = [
    ("A", "S44238", TCIA / "gpu" / "06-20-2009-NA-CT-44238"),
    ("B", "S64199", TCIA / "gpu" / "09-15-2004-NA-CT-64199"),
    ("C", "S61512", TCIA / "gpu" / "12-04-2007-NA-CT-61512"),
]

# Staging dest per tag. C uses soak_c2 because /raid/tmp/33-gate/payloads/
# soak_c already holds the SUPERSEDED S31322 staging from the aborted
# partial run; the hard run rule permits deleting only the stale
# /dev/shm/study_S31322 dir, so the old payload is left in place and the
# substitution stages into a fresh dir (recorded in the temp inventory).
STAGE_DEST = {"A": "soak_a", "B": "soak_b", "C": "soak_c2"}

# Stale /dev/shm dir left by the aborted partial soak run (S31322 OOM,
# daemon SIGKILLed before purge). Handled record-first (OPS-02): inventory
# written to /raid/tmp/33-gate/stale_shm_inventory.txt BEFORE deletion.
STALE_SHM_DIR = Path("/dev/shm/study_S31322")
STALE_SHM_INVENTORY = WORK_ROOT / "stale_shm_inventory.txt"

RATCHET_BAR_MIB = 64
DAEMON_IDLE_TIMEOUT_S = 600.0
PROCESS_TIMEOUT_S = 2500.0  # subprocess wrapper: client deadline 2400 + margin (soak note below)
PROCESS_DEADLINE_S = 2400.0  # soak extends the default 600 s client deadline: the 345-slice study C extrapolates to ~16 min of pipeline work; the documented 600 s is for typical studies
SETTLE_S = 5.0
WINDOW_S = 10.0
HZ = 2.0
N_MODELS_EXPECTED = 3
VLLM_MIN_RESIDENT_MIB = 20 * 1024  # vLLM ~39,549 MiB — still resident if above this


def _refuse_vllm_gpus(gpu: int) -> None:
    if gpu not in (0, 1, 2, 3):
        sys.exit(f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
                 "service and are NEVER touched. Allowed GPUs: 0, 1, 2, 3.")


# ---------------------------------------------------------------- helpers --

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


def client_process(uid, in_path, out_path, port, deadline=PROCESS_DEADLINE_S):
    return run_client(["process", uid, str(in_path), str(out_path),
                       "--port", str(port), "--deadline", str(int(deadline))])


def daemon_env(gpu, port, payloads, extra_env=None):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "MAP_PAYLOADS_ROOT": str(payloads),
        "MAP_GRPC_PORT": str(port),
        "MAP_GRPC_QUEUE_DEPTH": "2",
        "MAP_GRPC_STUDY_TIMEOUT": "2700",  # daemon-side per-study timeout > client deadline 2400 (study C ~16 min)
        "HOLOSCAN_MODEL_PATH": str(APP_DIR),
        "PYTHONPATH": str(APP_DIR),
    })
    env.pop("MAP_GRPC_FAULT_INJECT", None)
    env.pop("MAP_SCRATCH_REQUIRED_MB", None)
    if extra_env:
        env.update(extra_env)
    return env


class Daemon:
    def __init__(self, gpu, port, payloads, label, extra_env=None):
        self.label = label
        self.log_path = WORK_ROOT / f"daemon-soak-{label}.log"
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


def drain_to_idle(port, max_wait_s=DAEMON_IDLE_TIMEOUT_S):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        if (client_health(port)["json"] or {}).get("status") == "IDLE":
            return True
        time.sleep(1.0)
    return False


def nvidia_smi():
    return subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout


def nvidia_smi_mem():
    """(index, used_mib, total_mib) per GPU."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().splitlines()
    rows = []
    for line in out:
        idx, used, total = (x.strip() for x in line.split(","))
        rows.append((int(idx), int(used), int(total)))
    return rows


def df_shm():
    return subprocess.run(["df", "-h", "/dev/shm"], capture_output=True, text=True).stdout.strip()


def run_stage(src, dest, uid):
    r = subprocess.run(
        [VENV_PY, str(STAGE), str(src), str(dest), uid,
         "--modality", "MR", "--thickness", "1.0"],
        capture_output=True, text=True, timeout=900)
    tail = (r.stdout.strip().splitlines() or ["<no output>"])[-3:]
    if r.returncode != 0:
        raise RuntimeError(f"stage_study failed rc={r.returncode}: {' | '.join(tail)}\n"
                           f"{r.stderr.strip()[-2000:]}")
    return tail[-1]


class Sampler:
    """2 Hz pynvml used-MiB sampler on the PHYSICAL gpu index (NVML is
    unaffected by CUDA_VISIBLE_DEVICES — 33-02 finding F2)."""

    def __init__(self, gpu):
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        self.rows = []  # (t_iso, t_rel_s, phase, used_mib)
        self._stop = threading.Event()
        self._thread = None
        self._phase = "sampler"

    def used_mib(self):
        return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used // (1024 * 1024)

    def start(self, phase):
        self._phase = phase
        self.rows = []  # FIX: reset per window — rows must NOT accumulate across phases (spurious ratchet=0 bug)
        self._stop.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_phase(self, phase):
        self._phase = phase

    def _loop(self):
        period = 1.0 / HZ
        while not self._stop.is_set():
            t = time.monotonic()
            try:
                used = self.used_mib()
                self.rows.append((time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                  round(t - self._t0, 3), self._phase, used))
            except Exception:  # noqa: BLE001 — sampling must never kill the soak
                pass
            time.sleep(max(0.0, period - (time.monotonic() - t)))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.rows


def shape_of(dcm_dir: Path):
    """(n_slices, rows, cols, in-plane spacing) from staged DICOM headers."""
    import pydicom
    files = sorted(dcm_dir.rglob("*.dcm"))
    if not files:
        raise RuntimeError(f"no .dcm files under {dcm_dir}")
    ds = pydicom.dcmread(files[0], stop_before_pixels=True)
    spacing = None
    if "PixelSpacing" in ds:
        spacing = [float(x) for x in ds.PixelSpacing]
    return (len(files), int(ds.Rows), int(ds.Columns), spacing)


def models_count(health_json):
    return len((health_json or {}).get("models") or [])


# ------------------------------------------------------------------- main --

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1, help="GPU index 0-3 (4-7 = vLLM, refused)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--payloads", type=Path, default=PAYLOADS_DEFAULT)
    args = parser.parse_args()

    _refuse_vllm_gpus(args.gpu)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    ev = {
        "soak": "vram_soak (33-03)",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": args.gpu,
        "port": args.port,
        "criterion_rebase": {
            "original_plan_criterion": "post-study VRAM floor returns to pre-run baseline B0 within 64 MiB for all three shapes",
            "rebased_criterion": "per-study INCREMENT ratchet R_i = B_i - B_{i-1} <= 64 MiB for studies B and C; study A's one-time RMM pool expansion (B1 - B0) is RECORDED, NOT asserted",
            "why": "RMM is torch's grow-only CUDA allocator: gpu_bootstrap.py pins a 4 GiB initial pool and rmm 26.x exposes no shrink API (33-02-SUMMARY deviation #4; 33-02 release probe: flat post-study windows, U2-U1=0 MiB, one-time expansion 5478 MiB recorded). The absolute floor cannot return to baseline after the first study by allocator architecture, not by leak.",
            "precedent": "33-02 release probe re-based the same way (U2-U1 <= 32 MiB assert; 2 Hz pynvml, 10 s windows, min-of-window floors); Phase-18 VRAM watch used 2 Hz sampling for the same purpose.",
            "bar": f"<= {RATCHET_BAR_MIB} MiB per-study increment (cuDNN-workspace / RMM settling noise tolerance)",
            "recorded": "decision was orchestrator-approved; this key records it in the evidence — not assumed",
        },
        "harness_fix": {
            "bug": "Sampler.start() did not reset self.rows, so per-phase row lists accumulated across phases; post_* floors were min of ALL accumulated rows (always the B0 sample, 5095 MiB) and the CSV duplicated every earlier phase",
            "fix": "self.rows reset at the top of start(); b0_rows / run_rows / post_rows each hold only their own phase's samples; the CSV now contains each phase exactly once",
            "supersedes": "commit 2540161d evidence (reported post=5095 / ratchet=0 / PASS). Its own raw CSV proves the true per-phase floors: post_A 9857, post_B 13159, post_C 34943 (B0 5095); true ratchets A +4762 (recorded), B +3302, C +21784",
        },
        "selection_rule": "v2.2 gate trio (v3.4 corpus work): three genuinely different CT shapes; (n_slices, rows, cols) tuples asserted pairwise distinct at runtime",
        "study_c_substitution": {
            "original": "cpu/08-24-2007-NA-CT-31322 (S31322, 345 slices, resamples to ~420 M 1mm voxels ~654x981x654)",
            "substitute": "gpu/12-04-2007-NA-CT-61512 (S61512, 300 slices, ~157 M 1mm voxels; predicted peak ~18-20 GiB on 40 GB A100)",
            "reason": "S31322 OOMed the A100 in the aborted partial run (RMM pool extension refused: 384.1 MiB lowres + 3.126 GiB fullres allocs at 40381/40960 MiB used). It is a cpu/ study — one of 25 of 384 corpus studies documented as NOT fitting GPU. Orchestrator decision; Rule-1 deviation recorded, not assumed.",
            "distinctness": "A=42 / B=217 / C=300 slices — pairwise distinct; runtime assert still applies to the three chosen studies",
        },
        "segmentation_note": "segmentation output is NOT validated in the soak; CT is run through the airway pipeline solely to exercise three distinct shapes/volumes (Modality->MR + SliceThickness->1.0 header patch is for the series rule only)",
        "protected_tree_readonly": str(TCIA),
        "commands": {
            "stage": f"{VENV_PY} scripts/stage_study.py <tcia study> payloads/soak_<x> <uid> --modality MR --thickness 1.0",
            "daemon": f"python -m my_app serve (32-gate env, CUDA_VISIBLE_DEVICES={args.gpu}, MAP_GRPC_QUEUE_DEPTH=2, MAP_GRPC_STUDY_TIMEOUT=2700)",
            "deadline_note": "client deadline extended 600 -> 2400 s for these CT studies: the 300-slice study C extrapolates to ~13 min of pipeline work (measured: 217-slice B took ~564 s); the documented 600 s long-RPC deadline is for typical studies and is unchanged in the app",
        },
    }

    # ---- preflight ----
    # Record-first cleanup of the stale /dev/shm/study_S31322 dir left by
    # the aborted partial run (hard rule: the ONLY deletion permitted is
    # this one, and only AFTER it is recorded). Without it the final
    # RESIDUE=0 assert would be polluted by a pre-existing dir from the
    # killed run.
    if STALE_SHM_DIR.exists():
        if not STALE_SHM_INVENTORY.exists():
            ls_shm = subprocess.run(
                ["bash", "-c", "ls -la /dev/shm | grep study_"],
                capture_output=True, text=True).stdout.strip()
            STALE_SHM_INVENTORY.write_text(
                f"# record-first inventory before deleting stale /dev/shm/study_S31322\n"
                f"# (left by the aborted 33-03 partial soak run: S31322 OOM, daemon SIGKILLed\n"
                f"#  before its scratch purge could run). Recorded {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.\n\n"
                f"--- df -h /dev/shm ---\n{df_shm()}\n\n"
                f"--- ls -la /dev/shm | grep study_ ---\n{ls_shm}\n"
            )
        shutil.rmtree(STALE_SHM_DIR)
        ev["stale_shm_cleanup"] = {
            "dir": str(STALE_SHM_DIR),
            "inventory": str(STALE_SHM_INVENTORY),
            "note": "stale dir from the aborted partial run (S31322 OOM); recorded to inventory file before deletion (OPS-02 record-first)",
        }
        print(f"[soak] removed stale {STALE_SHM_DIR} (inventory: {STALE_SHM_INVENTORY})")

    (WORK_ROOT / "preflight-soak-nvidia-smi.txt").write_text(nvidia_smi())
    mem_pre = nvidia_smi_mem()
    ev["nvidia_smi_mem_pre"] = [{"index": i, "used_mib": u, "total_mib": t} for i, u, t in mem_pre]
    ev["df_devshm_pre"] = df_shm()
    ev["devshm_study_dirs_pre"] = [e.name for e in os.scandir("/dev/shm") if e.name.startswith("study_")]  # post-cleanup snapshot: must be empty at start (stale dir removed record-first above)
    pynvml.nvmlInit()
    total_mib = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(args.gpu)).total // 2**20
    free_mib = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(args.gpu)).free // 2**20
    ev["pynvml_preflight"] = {"gpu": args.gpu, "total_mib": total_mib, "free_mib": free_mib}
    for idx, used, _ in mem_pre:
        if idx in (4, 5, 6, 7) and used < VLLM_MIN_RESIDENT_MIB:
            raise RuntimeError(f"preflight: GPU {idx} not showing vLLM residency (used {used} MiB) — STOP")
    print(f"[soak] preflight: GPU {args.gpu} total {total_mib} MiB; GPUs 4-7 vLLM resident")

    # ---- stage the three studies (PROTECTED tree read-only) ----
    staged = {}
    shapes = {}
    for tag, uid, src in STUDIES:
        dest = args.payloads / STAGE_DEST[tag]
        print(run_stage(src, dest, uid))
        staged[tag] = str(dest)
        shapes[tag] = shape_of(dest)
    ev["staging"] = staged
    ev["shapes"] = {tag: {"n_slices": s[0], "rows": s[1], "cols": s[2], "pixel_spacing_mm": s[3]}
                    for tag, s in shapes.items()}
    # pairwise distinctness assert on (n_slices, rows, cols)
    keys = [(s[0], s[1], s[2]) for s in shapes.values()]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i] == keys[j]:
                raise RuntimeError(f"shape distinctness FAILED: {tag} {keys[i]} == {keys[j]} — "
                                   "substitute the next alphabetical TCIA study and record it")
    print(f"[soak] shapes (z,y,x) pairwise distinct: "
          + ", ".join(f"{t}={shapes[t][:3]}" for t in "ABC"))

    # ---- daemon ----
    d = Daemon(args.gpu, args.port, args.payloads, "soak")
    csv_rows = []
    floors = {}
    try:
        polls = d.wait_for_idle(args.port)
        n_init = sum(1 for p in polls if p["status"] == "INITIALIZING")
        print(f"[soak] daemon IDLE after {polls[-1]['elapsed_s']}s ({n_init} INITIALIZING polls)")

        health_before = client_health(args.port)["json"] or {}
        ev["models_before"] = health_before.get("models")
        if models_count(health_before) != N_MODELS_EXPECTED:
            raise RuntimeError(f"residency precondition FAILED: expected {N_MODELS_EXPECTED} configs "
                               f"before soak, got {models_count(health_before)}")

        sampler = Sampler(args.gpu)

        # ---- B0 baseline ----
        time.sleep(SETTLE_S)
        sampler.start("baseline_B0")
        time.sleep(WINDOW_S)
        sampler.stop()
        b0_rows = sampler.rows
        csv_rows.extend(b0_rows)
        B0 = min(r[3] for r in b0_rows)
        ev["window_B0"] = {"min_mib": B0, "max_mib": max(r[3] for r in b0_rows), "n": len(b0_rows)}
        print(f"[soak] B0 = {B0} MiB (min of {len(b0_rows)} samples @2Hz x10s, model-resident baseline)")

        prev_floor = B0
        prev_tag = "B0"
        per_study = {}
        all_ok = True
        for tag, uid, _src in STUDIES:
            phase = f"study_{tag}"
            sampler.start(phase)
            res = client_process(uid, staged[tag], args.payloads / f"out_soak_{tag.lower()}", args.port)
            sampler.stop()
            run_rows = sampler.rows
            csv_rows.extend(run_rows)
            peak = max((r[3] for r in run_rows), default=B0)
            j = res["json"] or {}
            ok = res["rc"] == 0 and j.get("ok") is True and j.get("status") == "OK"
            print(f"[soak] study {tag} ({uid}): {'OK' if ok else 'NOT OK'} "
                  f"latency_ms={j.get('latency_ms')} peak={peak} MiB"
                  + (f" detail={j.get('code')} {j.get('details')}" if not ok else ""))
            if not ok:
                # a non-OK status marks the soak INCONCLUSIVE for that study
                all_ok = False
                break
            if not drain_to_idle(args.port):
                raise RuntimeError(f"daemon not IDLE after study {tag}")
            time.sleep(SETTLE_S)
            post_phase = f"post_{tag}"
            sampler.start(post_phase)
            time.sleep(WINDOW_S)
            sampler.stop()
            post_rows = sampler.rows
            csv_rows.extend(post_rows)
            floor = min(r[3] for r in post_rows)
            ratchet = floor - prev_floor
            floors[tag] = {"min_mib": floor, "max_mib": max(x[3] for x in post_rows),
                           "n": len(post_rows), "ratchet_mib": ratchet}
            shape_str = f"{shapes[tag][0]},{shapes[tag][1]},{shapes[tag][2]}"
            if tag == "A":
                print(f"study={uid} shape=({shape_str}) peak={peak} MiB post={floor} MiB "
                      f"ratchet={ratchet} MiB (recorded, one-time RMM pool growth)")
                per_study[tag] = {"uid": uid, "status": "OK", "latency_ms": j.get("latency_ms"),
                                  "peak_mib": peak, "post_min_mib": floor,
                                  "pool_expansion_mib": ratchet,
                                  "ratchet_note": "recorded, NOT asserted — one-time RMM pool growth (grow-only allocator)",
                                  "client": res}
            else:
                print(f"study={uid} shape=({shape_str}) peak={peak} MiB post={floor} MiB "
                      f"ratchet={ratchet} MiB (bar <=64, per-study increment)")
                per_study[tag] = {"uid": uid, "status": "OK", "latency_ms": j.get("latency_ms"),
                                  "peak_mib": peak, "post_min_mib": floor,
                                  "ratchet_mib": ratchet,
                                  "ratchet_bar_mib": RATCHET_BAR_MIB,
                                  "ratchet_le_bar": ratchet <= RATCHET_BAR_MIB,
                                  "client": res}
            prev_floor = floor
            prev_tag = tag

        # ---- study D: repeat of study A after C (RECORDED ONLY — no-leak check) ----
        # The RMM pool floor now sits at C's high-water mark. Re-running the
        # small study A must NOT grow the floor meaningfully (expect ~0; a few
        # hundred MiB from _ShapeCache re-populating A's shapes would also be
        # recorded, never asserted).
        if all_ok:
            time.sleep(SETTLE_S)
            sampler.start("study_D")
            res_d = client_process("S44238", staged["A"],
                                   args.payloads / "out_soak_d", args.port)
            sampler.stop()
            run_rows_d = sampler.rows
            csv_rows.extend(run_rows_d)
            peak_d = max((r[3] for r in run_rows_d), default=prev_floor)
            j_d = res_d["json"] or {}
            ok_d = res_d["rc"] == 0 and j_d.get("ok") is True and j_d.get("status") == "OK"
            print(f"[soak] study D (S44238 repeat): {'OK' if ok_d else 'NOT OK'} "
                  f"latency_ms={j_d.get('latency_ms')} peak={peak_d} MiB"
                  + (f" detail={j_d.get('code')} {j_d.get('details')}" if not ok_d else ""))
            if not ok_d:
                all_ok = False
            else:
                if not drain_to_idle(args.port):
                    raise RuntimeError("daemon not IDLE after study D")
                time.sleep(SETTLE_S)
                sampler.start("post_D")
                time.sleep(WINDOW_S)
                sampler.stop()
                post_rows_d = sampler.rows
                csv_rows.extend(post_rows_d)
                floor_d = min(r[3] for r in post_rows_d)
                inc_d = floor_d - prev_floor
                floors["D"] = {"min_mib": floor_d, "max_mib": max(x[3] for x in post_rows_d),
                               "n": len(post_rows_d), "increment_mib": inc_d}
                shape_str_d = f"{shapes['A'][0]},{shapes['A'][1]},{shapes['A'][2]}"
                print(f"study=S44238(shape=({shape_str_d})) [repeat D] peak={peak_d} MiB "
                      f"post={floor_d} MiB increment={inc_d} MiB (recorded, no-leak check)")
                per_study["D"] = {"uid": "S44238", "status": "OK", "latency_ms": j_d.get("latency_ms"),
                                  "peak_mib": peak_d, "post_min_mib": floor_d,
                                  "increment_mib": inc_d,
                                  "note": "RECORDED ONLY — repeat of study A after C; not asserted against any bar (direct same-run no-leak check)",
                                  "client": res_d}
                prev_floor = floor_d
                prev_tag = "D"

        health_after = client_health(args.port)["json"] or {}
        ev["models_after"] = health_after.get("models")
        residency_ok = all_ok and models_count(health_after) == N_MODELS_EXPECTED \
            and sorted(m.get("config") for m in health_after.get("models") or []) == \
            sorted(m.get("config") for m in health_before.get("models") or [])

        residue = [e.name for e in os.scandir("/dev/shm") if e.name.startswith("study_")]
        residue_zero = all_ok and len(residue) == 0

        mem_post = nvidia_smi_mem()
        ev["nvidia_smi_mem_post"] = [{"index": i, "used_mib": u, "total_mib": t} for i, u, t in mem_post]
        ev["vllm_resident_after"] = all(u >= VLLM_MIN_RESIDENT_MIB for i, u, _ in mem_post if i in (4, 5, 6, 7))
        ev["df_devshm_post"] = df_shm()
        (WORK_ROOT / "post-soak-nvidia-smi.txt").write_text(nvidia_smi())

        ratchets_asserted = [per_study[t]["ratchet_mib"] for t in ("B", "C") if t in per_study]
        ratchet_max = max(ratchets_asserted) if ratchets_asserted else None
        ev.update({
            "B0_mib": B0,
            "floors": floors,
            "per_study": per_study,
            "residency_ok": residency_ok,
            "residue": residue,
            "residue_zero": residue_zero,
            "vram_ratchet_max_mib": ratchet_max,
            "vram_ratchet_max_le_bar": bool(ratchet_max is not None and ratchet_max <= RATCHET_BAR_MIB),
            "inconclusive": not all_ok,
            "pass": all_ok and residency_ok and residue_zero
            and ratchet_max is not None and ratchet_max <= RATCHET_BAR_MIB,
            "daemon_log": str(d.log_path),
        })
    except Exception as exc:  # noqa: BLE001 — record evidence, then fail
        ev["error"] = f"{type(exc).__name__}: {exc}"
        ev.setdefault("per_study", {})
        ev["pass"] = False
        print(f"[soak] FAIL: {exc}", file=sys.stderr)
    finally:
        d.shutdown(term_first=False)  # SIGKILL on exit (deterministic)
    print(f"[soak] daemon {d.label} SIGKILLed")

    # ---- evidence: JSON + CSV, work root then committed copies ----
    csv_path = EVIDENCE_DIR / "vram_soak_samples.csv"
    with open(csv_path, "w", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["t_iso", "t_rel_s", "phase", "used_mib"])
        w.writerows(csv_rows)
    (EVIDENCE_DIR / "vram_soak.json").write_text(json.dumps(ev, indent=2))
    PHASE_DIR.mkdir(parents=True, exist_ok=True)
    (PHASE_DIR / "33-soak-evidence.json").write_text(json.dumps(ev, indent=2))
    shutil_copy = PHASE_DIR / "33-soak-samples.csv"
    shutil_copy.write_text(csv_path.read_text())
    print(f"[soak] evidence -> {EVIDENCE_DIR / 'vram_soak.json'} + {csv_path}")
    print(f"[soak] committed copies -> {PHASE_DIR / '33-soak-evidence.json'} + {shutil_copy}")

    if ev.get("inconclusive"):
        print("SOAK-RESULT: INCONCLUSIVE (a study returned non-OK; not papered over)")
        return 1
    if ev.get("pass"):
        print(f"VRAM-RATCHET-MAX={ev['vram_ratchet_max_mib']} MiB (bar <=64)")
        print("RESIDUE=0")
        print("SOAK-OK: no ratchet, models resident (3 configs before and after), /dev/shm clean")
        return 0
    if ev.get("vram_ratchet_max_mib") is not None:
        print(f"VRAM-RATCHET-MAX={ev['vram_ratchet_max_mib']} MiB (bar <=64) — EXCEEDS BAR")
    print(f"RESIDUE={len(ev.get('residue') or [])}")
    print("SOAK-FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
