#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phase 59-05 — ts-fast VRAM soak A/B/C + repeat-D + OOM-reject (SCR-02, GPU 1).

Proves the budget gate on the REAL ts-fast envelope (the cchmc 33-03 shape,
re-measured for ts-fast's 5-part serialized pipeline):

  1. THREE genuinely different study shapes (A=44238 / B=64199 / C=61512 from
     the PROTECTED tcia gpu/ partition, staged copies only) run as SEQUENTIAL
     single-study ProcessStudy RPCs through ONE persistent total daemon —
     NEVER a multi-study batch call (the CountCondition one-shot lesson).
     2 Hz pynvml sampling (PHYSICAL index — NVML ignores CUDA_VISIBLE_DEVICES,
     F2) records per-study baseline / peak / floor.
  2. Repeat-D (re-run of A after C): the leak bar is the per-study INCREMENT
     floor_D - max(floor_C, B0) <= 64 MiB. The RMM pool is grow-only (no
     shrink API; empty_cache is a no-op for the pool), so floors HIGH-
     WATER-MARK A->B->C by architecture, not by leak — recorded, documented,
     never chased.
  3. Fresh calibration fit: exact 3-point quadratic through
     (vsum_X, peak_X - startup_used_X), vsum = max-over-parts M-voxels
     (parts are SERIALIZED per the P9 OOM fix — the resident peak is the
     largest single part, never a sum). a/b/c land in
     my_app/study_vram_calibration.json (committed — a Phase-60 build input;
     cchmc's values must NOT be reused; CALIBRATION-FRESH asserts distinctness).
     The part plans are parsed from the daemon log's budget_part_plans line,
     so the fit uses EXACTLY admission's per-part spacings.
  4. OOM-class live reject: an OOM-class study (31322 from the cpu/
     partition if its calibrated estimate x1.15 exceeds the measured
     startup headroom; else a header-only synthetic ~2x/4x/8x variant of it)
     must be rejected with typed RESOURCE_EXHAUSTED in <1 s BEFORE the
     pipeline starts (no inference/preprocess stage lines for its uid),
     health IDLE before and after, scratch purged, and a subsequent CONTROL
     study (A re-staged under a fresh uid) must succeed.

During the FIRST soak pass the 59-04 shape-aware budget path is INERT
(study_vram_calibration.json does not exist yet) — A/B/C/D are admitted via
the flat plans-median fallback; that is expected and recorded in the
evidence. The calibration JSON is written AFTER A/B/C/D and the per-RPC
load_calibration() picks it up live for the OOM-reject probe (no restart).

GPU policy: --gpu 4-7 is a HARD refusal (persistent vLLM service — snapshot
pre/post, byte-identical re-assert). GPU 0 carries a resident user process
(~20,303 MiB) — never co-locate; the soak runs on GPU 1, which must be free
(<= 512 MiB) at preflight. PROTECTED tcia tree is opened READ-ONLY
(staged copies under the work root; source bytes never touched).

Record-first: ALL evidence under /raid/tmp/v60-p59-soak/ (payloads, logs,
evidence/soak-evidence.json, soak-samples.csv). Exit 0 only if every bar
passes. Final line: VRAM-SOAK: n/n PASS.
"""

import argparse
import ast
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import pydicom  # noqa: E402
import pynvml  # noqa: E402

from my_app import study_vram  # noqa: E402

VENV_PY = "/tmp/monai-env/.venv/bin/python"
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
WORK_ROOT = Path("/raid/tmp/v60-p59-soak")
EVIDENCE_DIR = WORK_ROOT / "evidence"
LOGS_DIR = WORK_ROOT / "logs"
PAYLOADS_DIR = WORK_ROOT / "payloads"
PROTECTED_ROOT = Path("/raid/map_outputs/ct_ts_validation/tcia-dcm")
SRC_GPU_ROOT = PROTECTED_ROOT / "gpu"
OOM_SRC_DEFAULT = PROTECTED_ROOT / "cpu" / "08-24-2007-NA-CT-31322"
MODELS_ROOT = APP_DIR.parents[2] / "ct-totalsegmentator-map" / "models"
TS_CAL_PATH = APP_DIR / "my_app" / "study_vram_calibration.json"
CCHMC_CAL_PATH = APP_DIR.parent / "cchmc-nnunet-fast" / "my_app" / "study_vram_calibration.json"
CCHMC_ABC = (0.164953, 22.6545, 4238.07)  # cchmc 33-04 fit — must NOT be reused

# Sequential soak studies (tag, on-disk dir name under gpu/).
STUDIES = [
    ("A", "06-20-2009-NA-CT-44238"),
    ("B", "09-15-2004-NA-CT-64199"),
    ("C", "12-04-2007-NA-CT-61512"),
]

REPEAT_BAR_MIB = 64          # per-study increment bar (repeat-D leak check)
GPU_FREE_LIMIT_MB = 512      # soak GPU must be free at preflight
VLLM_GPUS = (4, 5, 6, 7)     # NEVER touched
HZ = 2.0
SETTLE_S = 5.0
BASELINE_WINDOW_S = 5.0
FLOOR_WINDOW_S = 20.0        # min-of-window floor post-completion
PROCESS_DEADLINE_S = 2400.0  # == MAP_GRPC_STUDY_TIMEOUT (300-slice study C ~15-20 min)
DAEMON_IDLE_TIMEOUT_S = 1500.0
POST_STUDY_IDLE_TIMEOUT_S = 300.0
OOM_DEADLINE_S = 30.0
SAFETY_FACTOR = 1.15
STAGE_MARKS = ("inference", "preprocess", "slidewindow", "seg_", "merge", "postresample",
               "resample", "crop", "window")

# ------------------------------------------------------------------ helpers --


def _log(msg: str) -> None:
    print(f"[soak] {msg}", flush=True)


def run_client(args, timeout: float):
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
            "stdout_tail": lines[-3:], "stderr_tail": p.stderr.strip().splitlines()[-3:]}


def client_health(port: int):
    return run_client(["health", "--port", str(port), "--deadline", "10"], timeout=30)


def client_process(uid: str, in_path: Path, out_path: Path, port: int, deadline: float):
    return run_client(["process", uid, str(in_path), str(out_path),
                       "--port", str(port), "--deadline", str(int(deadline))],
                      timeout=deadline + 120)


def nvidia_smi() -> str:
    return subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout


def nvidia_smi_mem() -> dict:
    """{gpu_index: (used_mib, total_mib)} for all GPUs."""
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    out = {}
    for line in p.stdout.strip().splitlines():
        idx_s, used_s, total_s = (x.strip() for x in line.split(","))
        out[int(idx_s)] = (int(used_s), int(total_s))
    return out


def df_shm() -> str:
    return subprocess.run(["df", "-h", "/dev/shm"], capture_output=True, text=True).stdout.strip()


def shm_study_dirs() -> list:
    return sorted(e.name for e in os.scandir("/dev/shm") if e.name.startswith("study_"))


# ------------------------------------------------------------------ staging --


def read_first_header(dcm_dir: Path) -> "pydicom.Dataset":
    files = sorted(dcm_dir.rglob("*.dcm"))
    if not files:
        raise RuntimeError(f"no .dcm files under {dcm_dir}")
    return pydicom.dcmread(str(files[0]), stop_before_pixels=True)


def read_study_uid(dcm_dir: Path) -> str:
    ds = read_first_header(dcm_dir)
    siu = str(getattr(ds, "StudyInstanceUID", "") or "").strip()
    if not siu:
        raise RuntimeError(f"no StudyInstanceUID in {dcm_dir}")
    return siu


def stage_study(src: Path, dest: Path) -> int:
    """copy2 every .dcm (PROTECTED source read-only; idempotent)."""
    if dest.exists() and any(dest.rglob("*.dcm")):
        return sum(1 for _ in dest.rglob("*.dcm"))
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.rglob("*.dcm")):
        rel = f.relative_to(src)
        out_f = dest / rel
        out_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(f), str(out_f))
        n += 1
    return n


def study_geometry(dcm_dir: Path) -> dict:
    """Header-only geometry via the estimator's own function (single source
    of truth — the fit and the admission path use identical math)."""
    return study_vram.study_geometry(Path(dcm_dir))


# ------------------------------------------------------------------- daemon --


def daemon_env(gpu: int, task: str, port: int) -> dict:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HOLOSCAN_TASK": task,
        "HOLOSCAN_MODEL_PATH": str(MODELS_ROOT / task),
        "MAP_GRPC_PORT": str(port),
        "MAP_PAYLOADS_ROOT": str(PAYLOADS_DIR),
        "MAP_GRPC_QUEUE_DEPTH": "4",
        # Plan: MAP_GRPC_STUDY_TIMEOUT=2400 — the 300-slice study C
        # extrapolates to ~15-20 min of pipeline work.
        "MAP_GRPC_STUDY_TIMEOUT": "2400",
        # MAP-bake parity (Phase-60 bakes use HOLOSCAN_EMIT_NPY=0): exercise
        # the production writer path, not the dev-only emit branch.
        "HOLOSCAN_EMIT_NPY": "0",
        "PYTHONPATH": str(APP_DIR),
    })
    env.pop("MAP_GRPC_FAULT_INJECT", None)
    env.pop("MAP_SCRATCH_REQUIRED_MB", None)
    return env


class Daemon:
    def __init__(self, gpu: int, port: int):
        self.log_path = LOGS_DIR / "daemon-soak.log"
        self.proc = subprocess.Popen(
            [VENV_PY, "-m", "my_app", "serve"],
            cwd=str(APP_DIR),
            env=daemon_env(gpu, "total", port),
            stdout=open(self.log_path, "wb"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(errors="replace")
        except OSError:
            return ""

    def tail(self, n: int = 20) -> str:
        return "\n".join(self.log_text().splitlines()[-n:])

    def wait_for_idle(self, port: int, timeout: float, interval: float = 2.0):
        polls = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"daemon exited rc={self.proc.returncode}\n{self.tail()}")
            j = client_health(port)["json"] or {}
            polls.append({"elapsed_s": round(time.monotonic() - t0, 1),
                          "status": j.get("status"),
                          "in_flight_study_uid": j.get("in_flight_study_uid")})
            if j.get("status") == "IDLE":
                return polls
            time.sleep(interval)
        raise TimeoutError(f"daemon not IDLE after {timeout:.0f}s; "
                           f"last={polls[-1] if polls else None}")

    def drain_to_idle(self, port: int, timeout: float = POST_STUDY_IDLE_TIMEOUT_S) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if (client_health(port)["json"] or {}).get("status") == "IDLE":
                return True
            time.sleep(1.0)
        return False

    def shutdown(self, term_first: bool = True) -> None:
        try:
            pgid = os.getpgid(self.proc.pid)
        except ProcessLookupError:
            return
        if term_first:
            try:
                os.killpg(pgid, signal.SIGTERM)
                self.proc.wait(timeout=60)
                return
            except (subprocess.TimeoutExpired, ProcessLookupError):
                pass
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def parse_headroom(log_text: str):
    """Parse the budget_ceiling line -> {total, startup_used, slack, headroom}
    or None. This is the measured startup-headroom constant."""
    m = re.search(
        r"budget_ceiling: total=(\d+) MiB startup_used=(\d+) MiB "
        r"slack=(\d+) MiB -> headroom=(\d+) MiB", log_text)
    if not m:
        return None
    return {"total_mib": int(m.group(1)), "startup_used_mib": int(m.group(2)),
            "slack_mb": int(m.group(3)), "headroom_mib": int(m.group(4)),
            "line": m.group(0)}


def parse_part_plans(log_text: str):
    """Parse the compose-time budget_part_plans line -> [{"part","spacing"}].
    Using the daemon's OWN derived plans guarantees the fit and the
    admission path share identical per-part spacings."""
    m = re.search(r"budget_part_plans: \d+ part\(s\) (\[.*\]) \(59-04", log_text)
    if not m:
        return None
    pairs = ast.literal_eval(m.group(1))
    return [{"part": name, "spacing": [float(v) for v in sp]} for name, sp in pairs]


# ------------------------------------------------------------------ sampler --


class Sampler:
    """2 Hz pynvml used-MiB sampler on the PHYSICAL gpu index (NVML is
    unaffected by CUDA_VISIBLE_DEVICES — F2)."""

    def __init__(self, gpu: int):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        self.rows = []  # (t_iso, t_rel_s, phase, used_mib)
        self._stop = threading.Event()
        self._thread = None
        self._phase = "sampler"

    def used_mib(self) -> int:
        return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used // (1024 * 1024)

    def start(self, phase: str) -> None:
        self._phase = phase
        self.rows = []  # reset per window — accumulation across phases is a bug
        self._stop.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        period = 1.0 / HZ
        while not self._stop.is_set():
            t = time.monotonic()
            try:
                self.rows.append((
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    round(t - self._t0, 3), self._phase, self.used_mib()))
            except Exception:  # noqa: BLE001 — sampling must never kill the soak
                pass
            time.sleep(max(0.0, period - (time.monotonic() - t)))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.rows

    def window(self, phase: str, seconds: float):
        self.start(phase)
        time.sleep(seconds)
        return self.stop()


# ----------------------------------------------------------------- OOM probe --


def patch_oom_headers(dcm_dir: Path, level: int) -> str:
    """Header-only volume INFLATION of a STAGED copy (image bytes untouched):
    resampled voxel count scales with the PHYSICAL extent (cols*sx), so
    inflation MULTIPLIES the spacings: level 1 doubles the z extent
    (IPP z + SliceThickness x2 -> z voxels x2); level 2 additionally doubles
    PixelSpacing (in-plane x4, total x8); level 3 quadruples PixelSpacing
    (in-plane x16, total x32). study_geometry reports the inflated volume."""
    z_scale = 2.0 if level >= 1 else 1.0
    xy_scale = {2: 2.0, 3: 4.0}.get(level, 1.0)
    for f in sorted(Path(dcm_dir).rglob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        if level >= 1:
            ipp = [float(v) for v in ds.ImagePositionPatient]
            ds.ImagePositionPatient = [ipp[0], ipp[1], ipp[2] * z_scale]
            if hasattr(ds, "SliceThickness"):
                ds.SliceThickness = float(ds.SliceThickness) * z_scale
        if level >= 2:
            ps = [float(v) * xy_scale for v in ds.PixelSpacing]
            ds.PixelSpacing = ps
        ds.save_as(str(f))
    return (f"header-only patch level {level}: z_extent x{1 / z_scale:g}, "
            f"in-plane x{1 / xy_scale:g} (PixelSpacing + IPP z / SliceThickness; "
            f"pixel data untouched)")


# -------------------------------------------------------------------- main --


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 59-05 — ts-fast VRAM soak A/B/C + repeat-D + OOM-reject (GPU 1).")
    parser.add_argument("--gpu", type=int, default=1,
                        help="GPU index 0-3 (4-7 = vLLM, refused by construction)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--oom-study", type=Path, default=OOM_SRC_DEFAULT,
                        help="OOM-class source study (cpu/ partition, 31322 default)")
    args = parser.parse_args()

    if args.gpu in VLLM_GPUS:
        sys.exit(f"ERROR: --gpu {args.gpu} refused — GPUs 4-7 run a persistent vLLM "
                 "service and are NEVER touched. Use --gpu 1.")
    if args.gpu == 0:
        _log("WARNING: GPU 0 has a resident user process (~20,303 MiB); "
             "GPU 1 is the designated soak GPU — aborting per directive.")
        sys.exit("ERROR: --gpu 0 refused (resident user process; never co-locate).")

    run_id = time.strftime("soak-%Y%m%d-%H%M%S")
    for d in (WORK_ROOT, EVIDENCE_DIR, LOGS_DIR, PAYLOADS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    ev = {
        "soak": "ts-fast VRAM soak (59-05, SCR-02)",
        "run_id": run_id,
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": args.gpu,
        "port": args.port,
        "venv": VENV_PY,
        "studies": {tag: name for tag, name in STUDIES} | {"D": "repeat of A (44238)"},
        "bars": {},
    }

    def record(name: str, ok: bool, detail: str = "") -> None:
        ev["bars"][name] = {"pass": bool(ok), "detail": detail}
        _log(f"  bar {name}: {'PASS' if ok else 'FAIL'} {('— ' + detail) if (detail and not ok) else ''}")

    daemon: Daemon | None = None
    csv_rows = []
    try:
        # ============================================================== preflight
        marker = WORK_ROOT / "preflight-marker"
        if not marker.exists():
            marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
        find_cmd = f"find {SRC_GPU_ROOT} -newer {marker} | wc -l"
        pre_mem = nvidia_smi_mem()
        pre_protected = subprocess.run(["bash", "-c", find_cmd],
                                       capture_output=True, text=True).stdout.strip()
        used, total = pre_mem.get(args.gpu, (None, None))
        if used is None:
            sys.exit(f"ERROR: GPU {args.gpu} not visible to nvidia-smi.")
        if used > GPU_FREE_LIMIT_MB:
            sys.exit(
                f"ERROR: preflight — GPU {args.gpu} has {used} MiB used "
                f"(limit {GPU_FREE_LIMIT_MB} MiB). GPU 0 has a resident user "
                "process (~20,303 MiB) — never co-locate; wait for a free GPU 1 "
                "or abort. NOT waiting, NOT co-locating on GPU 0.")
        preflight_txt = (
            f"# preflight transcript — run {run_id} — {ev['date']}\n"
            f"# gpu={args.gpu} (must be <= {GPU_FREE_LIMIT_MB} MiB used)\n\n"
            "## nvidia-smi (full)\n" + nvidia_smi() + "\n"
            f"## PROTECTED tcia gpu/ partition: find -newer marker = {pre_protected} path(s)\n"
            f"## df -h /dev/shm\n{df_shm()}\n"
            f"## /dev/shm study_* dirs at start: {shm_study_dirs()}\n"
        )
        (WORK_ROOT / "preflight.txt").write_text(preflight_txt)
        ev["nvidia_smi_mem_pre"] = {str(k): list(v) for k, v in pre_mem.items()}
        ev["df_devshm_pre"] = df_shm()
        shm_baseline = shm_study_dirs()
        ev["devshm_study_dirs_pre"] = shm_baseline
        # Pre-existing dirs may be owned by other users (not deletable by this
        # user); the residue bar is NEW residue vs this baseline, not absolute
        # emptiness. Recorded in preflight.txt + evidence.
        ev["protected_find_newer_pre"] = int(pre_protected or 0)
        _log(f"preflight OK: GPU {args.gpu} free ({used}/{total} MiB)")

        # ================================================================ staging
        staged, shapes, uids = {}, {}, {}
        for tag, name in STUDIES:
            src = SRC_GPU_ROOT / name
            if not src.is_dir():
                sys.exit(f"ERROR: source study missing (PROTECTED tree): {src}")
            dest = PAYLOADS_DIR / f"soak_{tag.lower()}_{name.rsplit('-', 1)[-1]}"
            n = stage_study(src, dest)
            siu = read_study_uid(dest)
            geom = study_geometry(dest)
            staged[tag] = str(dest)
            uids[tag] = siu
            shapes[tag] = {k: geom[k] for k in ("n_slices", "rows", "cols", "sx", "sy", "sz")}
            _log(f"staged {tag} ({name}) -> {dest.name}: {n} dcm, uid=…{siu[-10:]}, "
                 f"shape (z,y,x)=({geom['n_slices']},{geom['rows']},{geom['cols']}) "
                 f"spacing=({geom['sx']:.3f},{geom['sy']:.3f},{geom['sz']:.3f})")
        ev["staging"] = staged
        ev["uids"] = uids
        ev["shapes"] = shapes

        keys = [(shapes[t]["n_slices"], shapes[t]["rows"], shapes[t]["cols"])
                for t, _ in STUDIES]
        distinct = True
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                if keys[i] == keys[j]:
                    distinct = False
                    _log(f"  shape collision: {STUDIES[i][0]} {keys[i]} == "
                         f"{STUDIES[j][0]} {keys[j]}")
        record("shapes_distinct", distinct,
               "pairwise (n_slices,rows,cols) must differ in >=1 dimension")
        _log(f"SHAPES-DISTINCT: {'PASS' if distinct else 'FAIL'} "
             + ", ".join(f"{t}={tuple(shapes[t][k] for k in ('n_slices', 'rows', 'cols'))}"
                         for t, _ in STUDIES))
        if not distinct:
            raise RuntimeError("shape distinctness FAILED — substitute a study and record it")

        # ============================================================== daemon
        daemon = Daemon(args.gpu, args.port)
        _log(f"daemon pid={daemon.proc.pid} log={daemon.log_path}")
        polls = daemon.wait_for_idle(args.port, DAEMON_IDLE_TIMEOUT_S)
        _log(f"daemon IDLE after {polls[-1]['elapsed_s']}s ({len(polls)} polls)")

        # The daemon's own derived per-part plans (identical to admission's).
        part_plans = parse_part_plans(daemon.log_text())
        if part_plans is None:
            raise RuntimeError("budget_part_plans line not found in daemon log — "
                               "shape-aware inputs unavailable; cannot fit consistently")
        ev["part_plans"] = part_plans

        # Startup-headroom constant (the 59-04 admission constraint).
        head = parse_headroom(daemon.log_text())
        if head is None:
            raise RuntimeError("budget_ceiling line not found in daemon log")
        ev["headroom"] = head
        record("headroom_recorded", True, head["line"])
        _log(f"headroom constant (live budget_ceiling line): {head['line']}")

        # 59-04 shape-aware path status for the A/B/C/D pass. Decided by the
        # calibration file's existence at soak start (the daemon's one-time
        # "inactive" log line only appears at the first per-RPC budget check,
        # i.e. during study A — too late to check here).
        if TS_CAL_PATH.is_file():
            ev["shape_aware_path_first_pass"] = "ACTIVE (calibration JSON present at soak start)"
        else:
            ev["shape_aware_path_first_pass"] = (
                "INERT (study_vram_calibration.json absent at soak start — flat "
                "plans-median fallback admitted A/B/C/D; expected during the first pass)")
        _log(f"shape-aware path: {ev['shape_aware_path_first_pass']}")

        sampler = Sampler(args.gpu)

        # B0: model-resident baseline window.
        time.sleep(SETTLE_S)
        b0_rows = sampler.window("baseline_B0", BASELINE_WINDOW_S)
        csv_rows.extend(b0_rows)
        B0 = min(r[3] for r in b0_rows)
        ev["B0_mib"] = B0
        _log(f"B0 = {B0} MiB (min of {len(b0_rows)} @2Hz x{BASELINE_WINDOW_S:.0f}s)")

        # ============================================================ A B C D loop
        per_study = {}
        floors = {}
        prev_floor = B0
        all_ok = True
        for tag, _name in STUDIES + [("D", None)]:
            src_tag = "A" if tag == "D" else tag
            uid = uids[src_tag]
            in_dir = Path(staged[src_tag])
            out_dir = PAYLOADS_DIR / f"out_{tag.lower()}"
            if tag == "D":
                _log(f"--- study D (repeat of A, uid=…{uid[-10:]}) ---")
            else:
                _log(f"--- study {tag} ({_name}, uid=…{uid[-10:]}) ---")

            hb = client_health(args.port)["json"] or {}
            if hb.get("status") != "IDLE":
                raise RuntimeError(f"daemon not IDLE before study {tag}: {hb.get('status')}")
            if not daemon.drain_to_idle(args.port):
                raise RuntimeError(f"daemon not IDLE before study {tag} (bounded wait)")

            base_rows = sampler.window(f"baseline_{tag}", BASELINE_WINDOW_S)
            csv_rows.extend(base_rows)
            baseline = min(r[3] for r in base_rows)

            sampler.start(f"study_{tag}")
            res = client_process(uid, in_dir, out_dir, args.port, PROCESS_DEADLINE_S)
            sampler.stop()
            run_rows = sampler.rows
            csv_rows.extend(run_rows)
            peak = max((r[3] for r in run_rows), default=baseline)
            j = res["json"] or {}
            ok = res["rc"] == 0 and j.get("ok") is True and j.get("status") == "OK"
            _log(f"study {tag}: {'OK' if ok else 'NOT OK'} "
                 f"latency_ms={j.get('latency_ms')} wall_ms={res['elapsed_ms']} "
                 f"peak={peak} MiB"
                 + (f" code={j.get('code')} detail={j.get('details','')[:200]}" if not ok else ""))
            if not ok:
                all_ok = False
                record(f"study_{tag}_ok", False, f"rc={res['rc']} json={j}")
                break
            record(f"study_{tag}_ok", True)

            if not daemon.drain_to_idle(args.port):
                raise RuntimeError(f"daemon not IDLE after study {tag}")
            time.sleep(SETTLE_S)
            post_rows = sampler.window(f"post_{tag}", FLOOR_WINDOW_S)
            csv_rows.extend(post_rows)
            floor = min(r[3] for r in post_rows)
            ratchet = floor - prev_floor
            floors[tag] = {"min_mib": floor, "max_mib": max(x[3] for x in post_rows),
                           "n": len(post_rows), "increment_mib": ratchet}
            ev[f"floor_{tag}"] = floors[tag]
            per_study[tag] = {
                "uid": uid, "status": "OK", "latency_ms": j.get("latency_ms"),
                "wall_ms": res["elapsed_ms"], "baseline_mib": baseline,
                "peak_mib": peak, "floor_mib": floor,
                "increment_mib_vs_prev": ratchet,
                "n_segments": sum(1 for _ in (out_dir / "SEG").rglob("*.dcm"))
                if (out_dir / "SEG").exists() else 0,
            }
            _log(f"study {tag}: baseline={baseline} peak={peak} floor={floor} MiB "
                 f"(increment vs prev floor: {ratchet} MiB — recorded)")
            prev_floor = floor

        # Leak bar: repeat-D increment vs the highest floor seen (grow-only
        # RMM floor; B/C increments are RECORDED, only D is asserted).
        if all_ok:
            floor_d = floors["D"]["min_mib"]
            inc_d = floor_d - max(floors["C"]["min_mib"], B0)
            ev["repeat_increment_mib"] = inc_d
            ev["grow_only_note"] = (
                "RMM pool is grow-only (torch allocator; no shrink API; "
                "torch.cuda.empty_cache() is a no-op for pool blocks): floors "
                "high-water-mark A->B->C by architecture, not by leak. Per-study "
                "increments are recorded; the leak bar is the repeat-D increment "
                f"(floor_D - max(floor_C, B0) = {inc_d} MiB, bar <= {REPEAT_BAR_MIB}).")
            _log(f"REPEAT-INCREMENT: {inc_d} MiB (bar {REPEAT_BAR_MIB}) — "
                 f"{'PASS' if inc_d <= REPEAT_BAR_MIB else 'FAIL'}")
            record("repeat_increment_le_64", inc_d <= REPEAT_BAR_MIB,
                   (f"increment {inc_d} MiB > {REPEAT_BAR_MIB} MiB bar (study D)"
                    if inc_d > REPEAT_BAR_MIB else
                    f"increment {inc_d} MiB <= {REPEAT_BAR_MIB} MiB bar (study D vs max(floor_C, B0))"))
            ev["per_study"] = per_study

            # ============================================================== residue
            residue = shm_study_dirs()
            new_residue = [d for d in residue if d not in shm_baseline]
            ev["residue"] = residue
            ev["residue_new_vs_baseline"] = new_residue
            ev["df_devshm_post"] = df_shm()
            record("residue_zero", len(new_residue) == 0,
                   f"new residue vs preflight baseline: {new_residue}")
            _log("RESIDUE=0" if not new_residue else f"RESIDUE={len(new_residue)} (new)")

            # ==================================================== calibration fit
            meta = {"run_id": run_id, "date": ev["date"], "gpu": args.gpu,
                    "B0_mib": B0}
            cal, cal_ev = fit_calibration(daemon, part_plans, per_study, head, uids,
                                          staged, shapes, args, meta)
            ev["calibration"] = cal_ev
            record("calibration_fresh", cal_ev.get("fresh_vs_cchmc"),
                   f"a/b/c must differ from cchmc's {CCHMC_ABC}")
            _log(f"CALIBRATION-FRESH: {'PASS' if cal_ev.get('fresh_vs_cchmc') else 'FAIL'} "
                 f"(a={cal['a']} b={cal['b']} c={cal['c']})")
            if not cal_ev.get("fresh_vs_cchmc"):
                raise RuntimeError("calibration values identical to cchmc's — copy-paste guard tripped")

            # =========================================================== OOM reject
            oom_ev = run_oom_reject(daemon, args.port, part_plans, cal, head,
                                    args.oom_study)
            ev["oom_reject"] = oom_ev
            record("oom_reject", oom_ev.get("pass"),
                   f"code={oom_ev.get('typed_code')} wall={oom_ev.get('wall_ms')}ms "
                   f"est={oom_ev.get('required_mib')} vs headroom={head['headroom_mib']}")
            _log(f"OOM-REJECT: {'PASS' if oom_ev.get('pass') else 'FAIL'} "
                 f"({oom_ev.get('wall_ms')} ms, est {oom_ev.get('required_mib')} MiB "
                 f"> headroom {head['headroom_mib']} MiB, "
                 f"{'real' if oom_ev.get('real_study') else 'synthetic level ' + str(oom_ev.get('patch_level'))} "
                 f"31322)")

            # Final residue re-assert after OOM reject + control (scratch
            # lifecycle across the whole run, not just the 3-study soak).
            # Confirm the daemon logged the one-time 'shape-aware VRAM path
            # inactive' notice (the ingress logs it at the FIRST per-RPC
            # budget check — study A — when the JSON was absent at soak
            # start; evidence that the shape-aware path was dormant for
            # A/B/C/D). Checked here, after all studies, so the line exists.
            lt = daemon.log_text()
            ev["shape_aware_inactive_notice_in_log"] = (
                "shape-aware VRAM path inactive" in lt)

            residue_final = shm_study_dirs()
            new_final = [d for d in residue_final if d not in shm_baseline]
            ev["residue_final"] = residue_final
            ev["residue_final_new_vs_baseline"] = new_final
            if new_final:
                ev["pass"] = False
                _log(f"WARNING: final new residue after OOM/control: {new_final}")

        # ================================================================ teardown
        daemon.shutdown(term_first=True)
        _log("daemon terminated (SIGTERM->SIGKILL fallback), reaped")
        time.sleep(3.0)

        # GPU 1 must be released.
        gpu1_procs = subprocess.run(
            ["nvidia-smi", f"--query-compute-apps=pid,used_memory",
             f"--format=csv", f"--id={args.gpu}"], capture_output=True, text=True).stdout.strip()
        ev["gpu_compute_apps_after"] = gpu1_procs or "none"

        # ============================================================== post-checks
        post_mem = nvidia_smi_mem()
        ev["nvidia_smi_mem_post"] = {str(k): list(v) for k, v in post_mem.items()}
        vllm_ok = all(post_mem.get(i) == pre_mem.get(i) for i in VLLM_GPUS)
        ev["vllm_4_7_byte_identical"] = vllm_ok
        post_protected = subprocess.run(["bash", "-c", find_cmd],
                                        capture_output=True, text=True).stdout.strip()
        ev["protected_find_newer_post"] = int(post_protected or 0)
        ev["protected_intact"] = int(post_protected or 0) == 0
        (WORK_ROOT / "post-soak-nvidia-smi.txt").write_text(nvidia_smi())
        _log(f"post: GPUs 4-7 byte-identical={vllm_ok}; PROTECTED intact="
             f"{ev['protected_intact']} (find -newer = {post_protected})")

        # ============================================================== evidence
        csv_path = WORK_ROOT / "soak-samples.csv"
        with open(csv_path, "w", newline="\n") as f:
            w = csv.writer(f)
            w.writerow(["t_iso", "t_rel_s", "phase", "used_mib"])
            w.writerows(csv_rows)
        ev["evidence"] = {"json": str(EVIDENCE_DIR / "soak-evidence.json"),
                          "csv": str(csv_path)}
        ev["pass"] = all(b["pass"] for b in ev["bars"].values()) and all_ok
        (EVIDENCE_DIR / "soak-evidence.json").write_text(json.dumps(ev, indent=2))
        _log(f"evidence -> {EVIDENCE_DIR / 'soak-evidence.json'} + {csv_path}")

    except Exception as exc:  # noqa: BLE001 — record evidence, then fail
        ev["error"] = f"{type(exc).__name__}: {exc}"
        ev["pass"] = False
        try:
            (EVIDENCE_DIR / "soak-evidence.json").write_text(json.dumps(ev, indent=2))
        except Exception:  # noqa: BLE001
            pass
        _log(f"FAIL: {exc}")
    finally:
        if daemon is not None and daemon.proc.poll() is None:
            daemon.shutdown(term_first=False)

    n_pass = sum(1 for b in ev["bars"].values() if b["pass"])
    n_total = len(ev["bars"])
    print(f"VRAM-SOAK: {n_pass}/{n_total} PASS", flush=True)
    return 0 if (ev.get("pass") and n_pass == n_total) else 1


# ------------------------------------------------------- calibration + OOM --


def fit_calibration(daemon: Daemon, part_plans: list, per_study: dict, head: dict,
                    uids: dict, staged: dict, shapes: dict, args, meta: dict) -> tuple:
    """Exact 3-point quadratic through (vsum_X, peak_X - startup_used_X);
    vsum = max-over-parts M-voxels via the estimator's own functions. Writes
    my_app/study_vram_calibration.json (committed — Phase-60 build input),
    then round-trip-checks it through load_calibration/estimate_study_peak_mib."""
    import numpy as np

    pts = []
    for tag in ("A", "B", "C"):
        short = Path(staged[tag]).name.rsplit("_", 1)[-1]
        geom = study_geometry(Path(staged[tag]))
        per_part = study_vram.resampled_voxels_per_part(geom, part_plans)
        vsum = float(study_vram.vsum_max_mvox(per_part))
        peak_above_floor = float(per_study[tag]["peak_mib"]) - head["startup_used_mib"]
        pts.append({
            "study": f"S{short}",
            "study_uid": uids[tag],
            "payload": Path(staged[tag]).name,
            "shape_z_y_x": [shapes[tag][k] for k in ("n_slices", "rows", "cols")],
            "vsum_mvox": round(vsum, 3),
            "peak_mib": round(peak_above_floor, 1),
            "source": "59-05 soak run (evidence/soak-evidence.json)",
        })

    V = np.array([p["vsum_mvox"] for p in pts])
    Y = np.array([p["peak_mib"] for p in pts])
    M = np.vstack([V * V, V, np.ones_like(V)]).T
    a_exact, b_exact, c_exact = (float(v) for v in np.linalg.solve(M, Y))
    a, b, c = a_exact, b_exact, c_exact
    fit_method = "exact_3pt_quadratic"
    fit_note = None
    if a < 0:
        # Rule-1 deviation (measured, not assumed): ts-fast's per-study
        # working-set growth SATURATES (P9 per-part serialization releases
        # each part's logit stack; cuDNN workspaces are cached), so the
        # exact 3-point quadratic through these points is DOWNWARD-OPENING
        # (a < 0). A concave model is the exact opposite of what the
        # admission gate needs: it goes negative beyond the fit range and
        # can NEVER reject an oversized study (59-04 assumed cchmc-like
        # convexity — the ts-fast envelope does not have it). Fall back to
        # the least-conservative MONOTONE upper bound: a=0 (a legal
        # degenerate quadratic — study_vram's a*v^2+b*v+c formula and the
        # JSON schema are unchanged), slope = A->C outer secant, intercept
        # = max per-point residual cover (never under-predicts at any fit
        # point, over-predicts the saturating true curve beyond the data).
        slope = float((Y[-1] - Y[0]) / (V[-1] - V[0]))
        intercept = float(max(Y[i] - slope * V[i] for i in range(len(V))))
        a, b, c = 0.0, slope, intercept
        fit_method = ("monotone_upper_bound_line (a<0 fallback; exact 3-point "
                      f"quadratic was concave, a_exact={a_exact:.6f})")
        fit_note = (
            f"The exact 3-point quadratic through the measured ts-fast points "
            f"is concave (a_exact={a_exact:.6f} < 0): downward-opening, "
            "non-conservative for admission (negative beyond the fit range; "
            "cannot reject oversized studies). Replaced with the monotone "
            "upper-bound line (a=0): slope = A->C secant, intercept = max "
            "per-point residual cover. quadratic_in_vsum formula and JSON "
            "schema unchanged (a=0 is a legal degenerate case). See 59-05 "
            "SUMMARY deviation record."
        )
        _log(f"NOTE: exact 3-point quadratic concave (a={a_exact:.6f} < 0) — "
             f"fitting monotone upper-bound line (a=0, b={b:.4f}, c={c:.2f})")

    for p in pts:
        pred = a * p["vsum_mvox"] ** 2 + b * p["vsum_mvox"] + c
        p["predicted_mib"] = round(pred, 1)
        p["fit_err_pct"] = round(100.0 * (pred - p["peak_mib"]) / p["peak_mib"], 3)

    # Validation row: 31322 (the OOM-class probe source) predicted peak.
    val_geom = study_geometry(args.oom_study)
    val_vsum = float(study_vram.vsum_max_mvox(
        study_vram.resampled_voxels_per_part(val_geom, part_plans)))
    val_est = a * val_vsum ** 2 + b * val_vsum + c
    val_required = val_est * SAFETY_FACTOR
    validation = {
        "study": "S31322",
        "source": str(args.oom_study),
        "shape_z_y_x": [val_geom[k] for k in ("n_slices", "rows", "cols")],
        "vsum_mvox": round(val_vsum, 3),
        "predicted_mib": round(val_est, 1),
        "required_mib_incl_safety": round(val_required, 1),
        "headroom_mib": head["headroom_mib"],
        "expected": (
            "REJECT pre-pipeline — real study IS the OOM probe (est x1.15 "
            f"> headroom {head['headroom_mib']} MiB)"
            if val_required > head["headroom_mib"] else
            f"admitted by the gate (est {val_est:.0f} MiB x1.15 = {val_required:.0f} MiB "
            f"<= headroom {head['headroom_mib']} MiB) — the OOM probe is a "
            "header-inflated synthetic of this study (PITFALLS #12: OOM-class "
            "studies excluded from the gate corpus; probe only)"
        ),
    }

    cal = {
        "model": "quadratic_in_vsum",
        "formula": "peak_mib = a*vsum^2 + b*vsum + c   (vsum in M-voxels)",
        "vsum_definition": (
            "MAX-OVER-PARTS (P9 serialization): the largest single part's "
            "resampled FULL-volume (pre-crop upper bound) voxel count in "
            "M-voxels. Parts run one-at-a-time (per-part fan-in re-arms), so "
            "the resident logit-stack peak is the biggest part — never a sum "
            "(summing the 5 same-config total parts would over-reject ~5x)."
        ),
        "a": round(a, 6), "b": round(b, 4), "c": round(c, 2),
        "safety_factor_default": SAFETY_FACTOR,
        "fit_method": fit_method,
        **({"fit_note": fit_note} if fit_note else {}),
        "fit_points": pts,
        "validation": validation,
        "provenance": (
            f"59-05 ts-fast soak run {meta['run_id']} ({meta['date']}): sequential "
            "A(44238)/B(64199)/C(61512) + repeat-D on ONE persistent total daemon, "
            f"GPU {meta['gpu']} (40,960 MiB A100, venv {VENV_PY}); B0 (model-resident "
            f"baseline) = {meta['B0_mib']} MiB; startup_used = {head['startup_used_mib']} MiB; "
            f"live headroom constant = {head['headroom_mib']} MiB "
            f"(total {head['total_mib']} - startup_used - slack {head['slack_mb']}); "
            f"fit y = peak_gpu_used - startup_used per study; fit method: {fit_method}; "
            f"part plans parsed from the daemon log budget_part_plans line "
            f"({len(part_plans)} parts, ts-fast's own). "
            f"staged payloads under {PAYLOADS_DIR}; PROTECTED tcia tree read-only."
        ),
        "recompute_when": ("weights or pipeline change, or a measured study deviates "
                           "> 25% from the model"),
    }
    TS_CAL_PATH.write_text(json.dumps(cal, indent=2) + "\n")
    _log(f"wrote {TS_CAL_PATH} (a={cal['a']} b={cal['b']} c={cal['c']})")

    # Round-trip: the committed file, loaded through the estimator's own
    # load_calibration/estimate_study_peak_mib path, reproduces the TIGHTEST
    # fit point's value (admission uses exactly this code path). Exact
    # interpolation is exact at every point; the a<0 fallback line is exact
    # only at the max-residual-covered point — so pick the tightest.
    idx_tight = min(range(len(pts)), key=lambda i: abs(pts[i]["fit_err_pct"]))
    tag_tight = ("A", "B", "C")[idx_tight]
    cal_loaded = study_vram.load_calibration()
    est_t, _ = study_vram.estimate_study_peak_mib(Path(staged[tag_tight]), part_plans, cal_loaded)
    fit_t = pts[idx_tight]["peak_mib"]
    rt = {"load_calibration_returns": cal_loaded is not None,
          "study": tag_tight,
          "est_mib": round(est_t, 1), "fit_point_mib": fit_t,
          "delta_mib": round(est_t - fit_t, 1),
          "ok": cal_loaded is not None and abs(est_t - fit_t) < 1.0}
    _log(f"round-trip: load_calibration() -> study {tag_tight} est {rt['est_mib']} MiB "
         f"(fit point {fit_t} MiB, delta {rt['delta_mib']})")

    return cal, {"a": a, "b": b, "c": c, "a_exact": a_exact, "b_exact": b_exact,
                 "c_exact": c_exact, "fit_method": fit_method, "fit_note": fit_note,
                 "points": pts, "validation": validation,
                 "round_trip": rt, "json_path": str(TS_CAL_PATH),
                 "fresh_vs_cchmc": (round(a, 6), round(b, 4), round(c, 2)) != CCHMC_ABC}


def run_oom_reject(daemon: Daemon, port: int, part_plans: list, cal: dict,
                   head: dict, oom_src: Path) -> dict:
    """Typed RESOURCE_EXHAUSTED in <1 s before pipeline start, health IDLE
    before/after, scratch purged, then a control study succeeds."""
    ev = {}
    # Stage the OOM-class study (31322, cpu/ partition — READ-ONLY source).
    oom_src = Path(oom_src)
    oom_stage = PAYLOADS_DIR / "oom_31322"
    stage_study(oom_src, oom_stage)
    oom_uid = read_study_uid(oom_stage)

    def est_for(d: Path):
        est, _ = study_vram.estimate_study_peak_mib(d, part_plans, cal)
        return est

    est = est_for(oom_stage)
    required = est * SAFETY_FACTOR
    real = required > head["headroom_mib"]
    probe_dir = oom_stage
    if not real:
        # Header-only synthetic inflation of the staged copy (pixel data
        # untouched) until estimate x safety exceeds the headroom.
        probe_dir = PAYLOADS_DIR / "oom_31322_syn"
        level = 1
        while True:
            shutil.rmtree(probe_dir, ignore_errors=True)
            shutil.copytree(oom_stage, probe_dir)
            ev["patch"] = patch_oom_headers(probe_dir, level)
            est = est_for(probe_dir)
            required = est * SAFETY_FACTOR
            if required > head["headroom_mib"] or level >= 3:
                break
            level += 1
        ev["patch_level"] = level
        _log(f"synthetic OOM-class variant: {ev['patch']} "
             f"(est {required:.0f} MiB vs headroom {head['headroom_mib']} MiB)")
    ev["real_study"] = real
    ev["study_uid"] = oom_uid
    ev["probe_dir"] = str(probe_dir)
    ev["est_mib"] = round(est, 1)
    ev["required_mib"] = round(required, 1)
    ev["headroom_mib"] = head["headroom_mib"]

    pre_idle = (client_health(port)["json"] or {}).get("status") == "IDLE"
    res = client_process(oom_uid, probe_dir, PAYLOADS_DIR / "out_oom", port, OOM_DEADLINE_S)
    j = res["json"] or {}
    ev["wall_ms"] = res["elapsed_ms"]
    ev["typed_code"] = j.get("code")
    ev["details"] = (j.get("details") or "")[:500]
    ev["pre_idle"] = pre_idle

    # No inference/preprocess stage lines for the rejected uid.
    lt = daemon.log_text()
    uid_lines = [l for l in lt.splitlines() if oom_uid in l]
    ev["daemon_lines_for_rejected_uid"] = [l[:300] for l in uid_lines]
    stage_lines = [l for l in uid_lines
                   if any(m in l.lower() for m in STAGE_MARKS)
                   and "budget" not in l.lower()]
    ev["stage_lines_for_rejected_uid"] = [l[:300] for l in stage_lines]

    if not daemon.drain_to_idle(port):
        raise RuntimeError("daemon not IDLE after OOM reject")
    ev["post_idle"] = True
    ev["scratch_purged"] = oom_uid not in shm_study_dirs()

    # Control study: A re-staged under a FRESH uid must still succeed.
    # (Valid DICOM UID form — pydicom rejects non-numeric UIDs on save.)
    ctrl_dir = PAYLOADS_DIR / "control_44238"
    shutil.rmtree(ctrl_dir, ignore_errors=True)
    a_dirs = sorted(d for d in os.listdir(PAYLOADS_DIR) if d.startswith("soak_a_"))
    if not a_dirs:
        raise RuntimeError("staged study A not found for the control re-stage")
    shutil.copytree(PAYLOADS_DIR / a_dirs[0], ctrl_dir)
    ctrl_uid = f"1.2.826.0.1.{int(time.time())}"
    for f in sorted(ctrl_dir.rglob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        ds.StudyInstanceUID = ctrl_uid
        ds.save_as(str(f))
    _log(f"control study: uid={ctrl_uid}")
    res_c = client_process(ctrl_uid, ctrl_dir, PAYLOADS_DIR / "out_control", port,
                           PROCESS_DEADLINE_S)
    jc = res_c["json"] or {}
    ok_c = res_c["rc"] == 0 and jc.get("ok") is True and jc.get("status") == "OK"
    ev["control"] = {"uid": ctrl_uid, "ok": ok_c,
                     "latency_ms": jc.get("latency_ms"), "wall_ms": res_c["elapsed_ms"]}
    if not ok_c:
        ev["control"]["detail"] = (jc.get("details") or jc.get("detail") or "")[:300]

    ev["pass"] = (
        pre_idle and ev["post_idle"]
        and j.get("code") == "RESOURCE_EXHAUSTED"
        and res["elapsed_ms"] < 1000.0
        and not stage_lines
        and ev["scratch_purged"]
        and ok_c
    )
    return ev


if __name__ == "__main__":
    sys.exit(main())
