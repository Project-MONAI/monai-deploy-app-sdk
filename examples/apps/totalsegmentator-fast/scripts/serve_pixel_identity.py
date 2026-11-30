#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this copy of this software without a written permission.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phase 59-08 — serve-vs-batch pixel identity dev gate (VAL-01 dev half).

The phase's flagship correctness gate: for 3 tcia-dcm studies
(44238 / 64199 / 61512 — the same 3 shapes as the 59-05 soak, so both
small and 300-slice-class writers are exercised) on BOTH tasks
(``total`` AND ``body``), the daemon ProcessStudy output vs the
batch-mode output for the SAME staged input must have ZERO pixel/label
divergence:

  * SEG: 100% PixelData byte-identity + 0 differing decoded voxels +
    exact geometry match (rows/cols/frames, spacing, orientation,
    segment structure) — the cchmc ``pixel_diff.py`` comparator in
    ``--exact`` mode (one source of truth: sys.path import of the
    committed ``examples/apps/cchmc-nnunet-fast/scripts/pixel_diff.py``,
    NOT a forked copy — a fork would drift silently from the Phase 57/58
    re-lock comparator, and the re-lock report is defined against it)
  * SR: content-level EXACT parity (every DICOM element equal except the
    explicitly enumerated run-intrinsic volatile set — see
    SR_VOLATILE_TAGS). Full-file sha256 is recorded for provenance but is
    NOT the pass bar: the shared SR writer (write_common_modules, same
    code path in batch and serve) embeds wall-clock timestamps and random
    generated UIDs, so no two independent runs — even two back-to-back
    batch runs — can be byte-identical. The content-level bar is the same
    one the project's established SR gates use (p10_gate.sr_parity_check,
    58-relock): zero divergence in all clinical content.

Matrix: 2 tasks x 3 studies = 6 pairs. Per pair: stage (copy2 of the
PROTECTED tcia study into the work root — the SAME staged dir feeds both
modes) -> batch run -> serve ProcessStudy -> compare -> per-pair JSON
evidence + machine line ``PIXEL-ID <task>/<study>: PASS|FAIL``.
Final machine line: ``PIXEL-ID: 6/6 PASS`` (exit 0 iff 6/6).

Batch path (byte-identical to the re-locked path — NO batch edits):
  * total: the p10 harness via a GPU-1 one-line copy (sed on the CUDA
    line only; the diff is recorded in the report; the repo harness is
    untouched — the 58-relock pattern)
  * body: direct ``python -m my_app -i <staged> -o <out> -m models/body``
    with ``HOLOSCAN_TASK=body`` (no p10 harness exists for body)
  * success is asserted on the app's OWN marker line
    ``LIFECYCLE stage=shutdown mode=batch code=0`` in the captured log,
    NOT on the process rc (Pitfall 12 #1)

Serve path: one daemon per task (launched once, reused across that
task's 3 studies), ``HOLOSCAN_EMIT_NPY=1`` (dev default; the npy is
routed to per-study scratch per D-57-1 and purged, so the final output
tree is SEG/ + SR/ only — same shape as the batch's SEG/ + SR/).

Record-first: everything under /raid/tmp/v60-p59-identity/ (never
deleted). PROTECTED /raid/map_outputs/ct_ts_validation/tcia-dcm and
/raid/tmp/ts_baseline are READ-ONLY (staging is copy2 out; verified
post-run with a find -newer marker).

GPU policy: --gpu 4-7 is a HARD error (persistent vLLM service — NEVER
touched). GPU 0 carries a resident user process (~20,303 MiB). GPU 1 is
the designated gate GPU; preflight asserts it is free (<= 512 MiB).
Post-run the GPUs 4-7 memory values must be byte-identical to preflight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pydicom

# ---------------------------------------------------------------- constants --

APP_DIR = Path(__file__).resolve().parents[1]
VENV_PY = "/tmp/monai-env/.venv/bin/python"
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
REPO_ROOT = APP_DIR.parents[2]
MODELS_ROOT = REPO_ROOT / "ct-totalsegmentator-map" / "models"

# Record-first work root (fixed by the plan; staging is refused outside it).
WORK_ROOT = Path("/raid/tmp/v60-p59-identity")

# PROTECTED source tree (READ-ONLY — staged copies out, never written).
SRC_ROOT = Path("/raid/map_outputs/ct_ts_validation/tcia-dcm/gpu")
PROTECTED_PATHS = [SRC_ROOT, Path("/raid/tmp/ts_baseline")]

P10_HARNESS = REPO_ROOT / ".planning" / "scripts" / "p10_run_study.sh"

DEFAULT_GPU = 1
VLLM_GPUS = (4, 5, 6, 7)
GPU_FREE_LIMIT_MB = 512
TASKS = ("total", "body")
DEFAULT_PORT = 8765

# (on-disk directory name under SRC_ROOT, short label).
STUDIES = [
    ("06-20-2009-NA-CT-44238", "44238"),
    ("09-15-2004-NA-CT-64199", "64199"),
    ("12-04-2007-NA-CT-61512", "61512"),
]

DAEMON_IDLE_TIMEOUT_S = 1500.0  # model loads ~2-4 min + compose + warmup
BATCH_TIMEOUT_S = 2400
SERVE_DEADLINE_S = 1800.0

# Batch success marker (the app's OWN line — assert on this, not the rc;
# Pitfall 12 #1). Present in app.log when the graph ran clean.
BATCH_SUCCESS_MARKER = "LIFECYCLE stage=shutdown mode=batch code=0"

# Run-intrinsic SR metadata: the shared SR writer (write_common_modules)
# stamps wall-clock dates/times and generates random SOP/Series UIDs and a
# random SeriesNumber in BOTH batch and serve. These differ between any
# two independent runs (even two consecutive batch runs) — they are not
# a batch-vs-serve divergence. Every other element must be exactly equal.
def _tag(g: int, e: int):
    from pydicom.tag import Tag
    return Tag(g, e)


SR_VOLATILE_TAGS = frozenset({
    _tag(0x0002, 0x0003),  # MediaStorageSOPInstanceUID (file meta)
    _tag(0x0008, 0x0013),  # InstanceCreationTime
    _tag(0x0008, 0x0016),  # InstanceCreationDate
    _tag(0x0008, 0x0018),  # SOPInstanceUID
    _tag(0x0008, 0x002A),  # AcquisitionDateTime
    _tag(0x0008, 0x002D),  # AcquisitionDate
    _tag(0x0008, 0x0030),  # SeriesDate
    _tag(0x0008, 0x0031),  # SeriesTime
    _tag(0x0008, 0x0032),  # ContentDate
    _tag(0x0008, 0x0033),  # ContentTime
    _tag(0x0020, 0x000E),  # SeriesInstanceUID
    _tag(0x0020, 0x0011),  # SeriesNumber
})


def _log(msg: str) -> None:
    print(f"[identity] {msg}", flush=True)


# ------------------------------------------------------------------ checks --


def check_gpu(gpu: int) -> None:
    if gpu in VLLM_GPUS:
        sys.exit(
            f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
            "service and are NEVER touched. Use --gpu 1."
        )
    if gpu == 0:
        _log("WARNING: GPU 0 has a resident user process (~20,303 MiB); "
             "GPU 1 is the designated identity GPU.")


def nvidia_smi_mem() -> dict:
    """{gpu_index: memory_used_MiB} for all GPUs."""
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    out = {}
    for line in p.stdout.strip().splitlines():
        idx_s, mem_s = line.split(",")
        out[int(idx_s.strip())] = int(mem_s.strip())
    return out


def nvidia_smi_full() -> str:
    return subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                          timeout=30).stdout


def shm_df() -> str:
    return subprocess.run(["df", "-h", "/dev/shm"], capture_output=True,
                          text=True, timeout=30).stdout


def shm_study_dirs() -> set:
    out = set()
    for e in os.scandir("/dev/shm"):
        if e.name.startswith("study_"):
            out.add(e.name)
    return out


def protected_newer_count(marker: Path) -> dict:
    res = {}
    for p in PROTECTED_PATHS:
        r = subprocess.run(
            ["find", str(p), "-newer", str(marker)],
            capture_output=True, text=True, timeout=120)
        res[str(p)] = len([l for l in r.stdout.splitlines() if l.strip()])
    return res


# --------------------------------------------------------------- matrix/comparator --


def identity_matrix(task: str) -> list:
    """The (task, study) pairs to run."""
    tasks = [task] if task in TASKS else list(TASKS)
    return [(t, short) for t in tasks for _, short in STUDIES]


def comparator_module():
    """The ONE SEG comparator: the committed cchmc pixel_diff.py.

    Source-of-truth decision (documented per the plan): import via
    sys.path instead of copying. The 57/58 re-lock gate and its report
    are defined against THAT file; a forked copy in ts-fast scripts/
    would silently drift from the re-lock comparator and the 4,914-frame
    contract evidence chain.
    """
    cchmc_scripts = REPO_ROOT / "examples" / "apps" / "cchmc-nnunet-fast" / "scripts"
    if str(cchmc_scripts) not in sys.path:
        sys.path.insert(0, str(cchmc_scripts))
    import pixel_diff  # noqa: E402
    return pixel_diff


# ------------------------------------------------------------------ helpers --


def verdict_line(task: str, study: str, ok: bool) -> str:
    return f"PIXEL-ID {task}/{study}: {'PASS' if ok else 'FAIL'}"


def final_verdict(results: list) -> str:
    n = sum(1 for r in results if r["pass"])
    return f"PIXEL-ID: {n}/{len(results)} PASS"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _diff_datasets(da, db, path, diffs, volatile):
    """Recursively diff two pydicom Datasets (element-wise, str compare).

    Elements in SR_VOLATILE_TAGS are recorded in `volatile` (allowed);
    every other difference goes to `diffs` (FAIL)."""
    da_tags = {e.tag: e for e in da}
    db_tags = {e.tag: e for e in db}
    for tag in sorted(set(da_tags) | set(db_tags)):
        ea, eb = da_tags.get(tag), db_tags.get(tag)
        name = (ea or eb).name
        where = f"{path}/{tag} {name}"
        if ea is None or eb is None:
            side = "serve" if ea is not None else "batch"
            diffs.append(f"{where}: present in {side} only")
            continue
        if ea.VR == "SQ":
            if len(ea.value) != len(eb.value):
                diffs.append(f"{where}: sequence length {len(ea.value)} != {len(eb.value)}")
                continue
            for i, (ia, ib) in enumerate(zip(ea.value, eb.value)):
                _diff_datasets(ia, ib, f"{where}[{i}]", diffs, volatile)
        else:
            sa, sb = str(ea.value), str(eb.value)
            if sa != sb:
                entry = f"{where}: {sa[:100]!r} != {sb[:100]!r}"
                (volatile if tag in SR_VOLATILE_TAGS else diffs).append(entry)


def sr_content_parity(path_serve, path_batch) -> dict:
    """Content-level EXACT parity of the two SR files.

    Every element (dataset + file meta, incl. the full ContentSequence)
    must be equal EXCEPT SR_VOLATILE_TAGS. Any non-volatile difference is
    a divergence -> fail with the tag named."""
    a = pydicom.dcmread(str(path_serve))
    b = pydicom.dcmread(str(path_batch))
    diffs, volatile = [], []
    _diff_datasets(a, b, "", diffs, volatile)
    _diff_datasets(a.file_meta, b.file_meta, "file_meta", diffs, volatile)
    return {
        "identical": not diffs,
        "content_diffs": diffs[:50],
        "n_volatile_diffs": len(volatile),
        "volatile_diffs": volatile,
    }


def read_study_uid(study_dir: Path):
    first = sorted(study_dir.rglob("*.dcm"))[0]
    ds = pydicom.dcmread(str(first), stop_before_pixels=True)
    siu = str(getattr(ds, "StudyInstanceUID", "") or "").strip()
    sid = str(getattr(ds, "StudyID", "") or "").strip()
    if not siu:
        sys.exit(f"ERROR: no StudyInstanceUID in {first}")
    return siu, sid


def stage_study(task: str, short: str, payloads_dir: Path) -> dict:
    """copy2 one PROTECTED study into payloads/<task>_<short>/ (idempotent).

    The SAME staged dir feeds batch and serve — no per-mode restaging, so
    the inputs are trivially identical."""
    dirname = dict((s, d) for d, s in STUDIES)[short]
    src = SRC_ROOT / dirname
    if not src.is_dir():
        sys.exit(f"ERROR: source study missing: {src}")
    siu, sid = read_study_uid(src)
    dst = payloads_dir / f"{task}_{short}"
    if not str(dst.resolve()).startswith(str(payloads_dir.resolve()) + os.sep):
        sys.exit(f"ERROR: staging target outside payloads root: {dst}")
    if dst.exists() and any(dst.rglob("*.dcm")):
        _log(f"staging: {task}/{short} already staged at {dst} (skip, idempotent)")
    else:
        _log(f"staging: {task}/{short} -> {dst} (copy2, read-only source)")
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.rglob("*.dcm")):
            rel = f.relative_to(src)
            out_f = dst / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(f), str(out_f))
    return {"staged_dir": str(dst), "study_instance_uid": siu, "study_id": sid,
            "source_dir": str(src),
            "n_dcm": len(list(dst.rglob("*.dcm")))}


def make_p10_gpu1_copy(workroot: Path, gpu: int) -> tuple:
    """GPU-N one-line copy of the p10 harness (58-relock pattern).

    Returns (harness_path, diff_text). The repo harness is byte-identical
    to the re-lock baseline; the copy changes ONLY the CUDA line."""
    src = P10_HARNESS.read_text()
    dst = workroot / f"p10_run_study_gpu{gpu}.sh"
    if not dst.exists():
        lines = src.splitlines(keepends=True)
        changed = 0
        for i, l in enumerate(lines):
            if l == "export CUDA_VISIBLE_DEVICES=0\n":
                lines[i] = f"export CUDA_VISIBLE_DEVICES={gpu}\n"
                changed += 1
        if changed != 1:
            sys.exit(f"ERROR: expected exactly one CUDA line in {P10_HARNESS}, got {changed}")
        dst.write_text("".join(lines))
        os.chmod(dst, 0o755)
    diff = subprocess.run(["diff", str(P10_HARNESS), str(dst)],
                          capture_output=True, text=True, timeout=30).stdout
    return dst, diff


def assert_batch_outputs(out_dir: Path, label: str) -> dict:
    segs = sorted((out_dir / "SEG").glob("*.dcm"))
    srs = sorted((out_dir / "SR").glob("*.dcm"))
    if len(segs) != 1:
        raise RuntimeError(f"{label}: expected exactly 1 SEG .dcm, found {len(segs)}")
    if len(srs) != 1:
        raise RuntimeError(f"{label}: expected exactly 1 SR .dcm, found {len(srs)}")
    return {"seg": str(segs[0]), "sr": str(srs[0])}


# ------------------------------------------------------------------ batch --


def run_batch(task: str, short: str, staged: Path, out_dir: Path, gpu: int,
              p10_copy: Path) -> dict:
    """Byte-identical batch path: total via the GPU-N p10 copy, body via
    direct `python -m my_app` with HOLOSCAN_TASK=body. Success is asserted
    on the app's OWN LIFECYCLE marker line in the log, not the rc."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "app.log"
    t0 = time.monotonic()
    if task == "total":
        # p10 harness copy (CWD isolation + span asserts live in the harness)
        p = subprocess.run(["bash", str(p10_copy), str(staged), str(out_dir)],
                           capture_output=True, text=True, timeout=BATCH_TIMEOUT_S + 300)
        wall = time.monotonic() - t0
        harness_ok = p.returncode == 0
        marker_ok = BATCH_SUCCESS_MARKER in log_path.read_text(errors="replace") \
            if log_path.exists() else False
        if not (harness_ok and marker_ok):
            raise RuntimeError(
                f"batch total {short}: harness rc={p.returncode} "
                f"(span asserts in-harness), marker={marker_ok}; "
                f"tail: {p.stdout[-400:]!r}")
    else:
        # body: no p10 harness — direct invocation mirroring the harness env
        cwd = Path(subprocess.run(
            ["mktemp", "-d", f"/raid/tmp/p10_cwd_XXXXXX"],
            capture_output=True, text=True, timeout=30).stdout.strip())
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONPATH": str(APP_DIR),
            "HOLOSCAN_TASK": "body",
        })
        cmd = (
            f"ulimit -s unlimited; cd {cwd} && timeout -k 60 {BATCH_TIMEOUT_S} "
            f"{VENV_PY} -m my_app -i {staged} -o {out_dir} "
            f"-m {MODELS_ROOT / 'body'} 2>&1 | tee {log_path}"
        )
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                           timeout=BATCH_TIMEOUT_S + 300, env=env)
        wall = time.monotonic() - t0
        marker_ok = log_path.exists() and BATCH_SUCCESS_MARKER in log_path.read_text(errors="replace")
        if not marker_ok:
            raise RuntimeError(
                f"batch body {short}: app success marker missing "
                f"(rc={p.returncode}); tail: {p.stdout[-400:]!r}")
    outputs = assert_batch_outputs(out_dir, f"batch {task}/{short}")
    return {"wall_s": round(wall, 2), "log": str(log_path), **outputs}


# ------------------------------------------------------------------ serve --


def daemon_env(gpu: int, task: str, port: int, payloads_dir: Path) -> dict:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HOLOSCAN_TASK": task,
        "HOLOSCAN_MODEL_PATH": str(MODELS_ROOT / task),
        "MAP_GRPC_PORT": str(port),
        "MAP_PAYLOADS_ROOT": str(payloads_dir),
        "MAP_GRPC_QUEUE_DEPTH": "4",
        "MAP_GRPC_STUDY_TIMEOUT": "1800",
        # Dev default: the npy emit is ON but routed to per-study scratch
        # (D-57-1) and purged — the final output tree is SEG/ + SR/ only.
        "HOLOSCAN_EMIT_NPY": "1",
        "PYTHONPATH": str(APP_DIR),
    })
    return env


def launch_daemon(task: str, gpu: int, port: int, payloads_dir: Path,
                  logs_dir: Path) -> tuple:
    log_path = logs_dir / f"daemon-{task}.log"
    # AGENTS.md: the daemon runs with ulimit -s 32768.
    proc = subprocess.Popen(
        ["bash", "-c", f"ulimit -s 32768; exec {VENV_PY} -m my_app serve"],
        cwd=str(APP_DIR),
        env=daemon_env(gpu, task, port, payloads_dir),
        stdout=open(log_path, "wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, log_path


def client_call(args, timeout: float) -> dict:
    p = subprocess.run([VENV_PY, str(CLIENT), *args], capture_output=True,
                       text=True, timeout=timeout)
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    payload = None
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            payload = None
    return {"rc": p.returncode, "json": payload,
            "stdout_tail": lines[-3:], "stderr_tail": p.stderr.strip().splitlines()[-3:]}


def wait_for_idle(port: int, timeout: float, label: str) -> list:
    polls = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client_call(["health", "--port", str(port), "--deadline", "10"], 30)["json"] or {}
        polls.append({"elapsed_s": round(time.monotonic() - t0, 1),
                      "status": j.get("status"),
                      "queue_depth": j.get("queue_depth"),
                      "in_flight_study_uid": j.get("in_flight_study_uid")})
        if j.get("status") == "IDLE":
            return polls
        time.sleep(2.0)
    raise RuntimeError(f"{label}: daemon not IDLE after {timeout:.0f}s; "
                       f"last={polls[-1] if polls else None}")


def shutdown_daemon(proc) -> dict:
    """SIGTERM then SIGKILL fallback; always reap. Returns exit record."""
    if proc is None:
        return {"skipped": True}
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return {"already_exited": True, "rc": proc.poll()}
    try:
        os.killpg(pgid, signal.SIGTERM)
        rc = proc.wait(timeout=60)
        return {"signal": "SIGTERM", "rc": rc}
    except (subprocess.TimeoutExpired, ProcessLookupError):
        pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        rc = None
    return {"signal": "SIGKILL", "rc": rc}


def run_serve(task: str, short: str, uid: str, staged: Path, out_dir: Path,
              port: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    r = client_call(["process", uid, str(staged), str(out_dir),
                     "--port", str(port), "--deadline", str(int(SERVE_DEADLINE_S))],
                    SERVE_DEADLINE_S + 120)
    wall = time.monotonic() - t0
    j = r["json"] or {}
    if r["rc"] != 0 or not j.get("ok"):
        raise RuntimeError(f"serve {task}/{short}: ProcessStudy failed "
                           f"rc={r['rc']} json={j} stderr={r['stderr_tail']}")
    outputs = assert_batch_outputs(out_dir, f"serve {task}/{short}")
    return {"wall_s": round(wall, 2), "client_latency_ms": j.get("latency_ms"),
            "status": j.get("status"), "stages": j.get("stages"),
            **outputs}


# ---------------------------------------------------------------- compare --


def compare_pair(task: str, short: str, uid: str, res_serve: dict,
                 res_batch: dict, evidence_dir: Path) -> dict:
    """SEG via the cchmc pixel_diff comparator (exact) + SR sha256.

    Record-first: the per-pair evidence JSON is written BEFORE the return,
    so a later crash still leaves the comparison on disk."""
    pd = comparator_module()
    seg = {}
    seg_ok = False
    try:
        rc, report = pd.compare(
            f"serve_{task}_{short}", res_serve["seg"],
            f"batch_{task}_{short}", res_batch["seg"],
            min_identity=100.0, max_diff_voxels=0, exact=True, max_listed=20)
        geo = report["geometry"]
        px = report["pixels"]
        seg = {
            "byte_identity_pct": px["byte_identity_pct"],
            "diff_voxels": px["differing_voxels"],
            "iou": px["iou"],
            "geometry_match": geo["match"],
            "geometry_differences": geo["differences"],
            "n_segments": _n_segments(res_serve["seg"]),
            "diff_coords_zrc_ab": px["diff_coords_zrc_ab"],
            "comparator_exit": rc,
        }
        seg_ok = bool(report["pass"])
    except Exception as e:  # noqa: BLE001 — a comparator blowup is a FAIL with evidence
        seg = {"error": repr(e), "comparator_exit": None}
        seg_ok = False

    # SR: content-level EXACT parity (full-file sha256 is recorded for
    # provenance; the volatile metadata set is run-intrinsic — see
    # SR_VOLATILE_TAGS). See module docstring for the bar rationale.
    sr_serve = file_sha256(res_serve["sr"])
    sr_batch = file_sha256(res_batch["sr"])
    try:
        sr = sr_content_parity(res_serve["sr"], res_batch["sr"])
        sr["sha256_serve"] = sr_serve
        sr["sha256_batch"] = sr_batch
        sr["sha256_note"] = ("full-file sha256 differs by construction "
                             "(volatile timestamps/UIDs in both modes); "
                             "content parity is the bar")
        sr_ok = sr["identical"]
    except Exception as e:  # noqa: BLE001
        sr = {"identical": False, "error": repr(e),
              "sha256_serve": sr_serve, "sha256_batch": sr_batch}
        sr_ok = False

    rec = {
        "task": task, "study": short, "uid": uid,
        "seg": seg,
        "sr": sr,
        "paths": {
            "serve_out": str(Path(res_serve["seg"]).parent.parent),
            "batch_out": str(Path(res_batch["seg"]).parent.parent),
            "serve_seg": res_serve["seg"], "batch_seg": res_batch["seg"],
            "serve_sr": res_serve["sr"], "batch_sr": res_batch["sr"],
        },
        "wall_s": {"batch": res_batch["wall_s"], "serve": res_serve["wall_s"],
                   "serve_client_latency_ms": res_serve.get("client_latency_ms")},
        "pass": bool(seg_ok and sr_ok),
    }
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / f"{task}_{short}.json").write_text(json.dumps(rec, indent=2))
    _log(f"evidence: {evidence_dir / f'{task}_{short}.json'} "
         f"(seg_ok={seg_ok} sr_ok={sr_ok})")
    return rec


def _n_segments(seg_dcm: str) -> int:
    ds = pydicom.dcmread(str(seg_dcm), stop_before_pixels=True)
    try:
        return len(ds.SegmentSequence)
    except Exception:  # noqa: BLE001
        return None


# -------------------------------------------------------------------- main --


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="serve-vs-batch pixel identity dev gate (VAL-01 dev half)")
    ap.add_argument("--gpu", type=int, default=DEFAULT_GPU,
                    help=f"GPU index (default {DEFAULT_GPU}; 4-7 hard-refused)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"daemon gRPC port (default {DEFAULT_PORT})")
    ap.add_argument("--task", choices=["total", "body", "both"], default="both",
                    help="which task(s) to run (default both)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    check_gpu(args.gpu)

    workroot = WORK_ROOT
    evidence_dir = workroot / "evidence"
    payloads_dir = workroot / "payloads"
    logs_dir = workroot / "logs"
    for d in (evidence_dir, payloads_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- preflight (record-first) ------------------------------------------
    marker = workroot / "plan-start-marker"
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    gpu_pre = nvidia_smi_mem()
    (workroot / "preflight-nvidia-smi.txt").write_text(nvidia_smi_full())
    (workroot / "preflight-shm.txt").write_text(shm_df())
    if gpu_pre.get(args.gpu, 10**9) > GPU_FREE_LIMIT_MB:
        sys.exit(f"ERROR: preflight — GPU {args.gpu} has "
                 f"{gpu_pre.get(args.gpu)} MiB used (limit {GPU_FREE_LIMIT_MB}).")
    shm_baseline = shm_study_dirs()
    protected_pre = protected_newer_count(marker)
    _log(f"preflight OK: GPU {args.gpu} = {gpu_pre.get(args.gpu)} MiB; "
         f"shm baseline study_* = {len(shm_baseline)}")

    p10_copy, p10_diff = (None, None)
    if args.task in ("total", "both"):
        p10_copy, p10_diff = make_p10_gpu1_copy(workroot, args.gpu)
        _log(f"p10 GPU-{args.gpu} copy at {p10_copy} (repo harness untouched)")

    pairs = identity_matrix(args.task)
    results = []
    daemon = None
    daemon_task = None

    for task, short in pairs:
        _log(f"=== {task}/{short} ===")
        # launch/reuse one daemon per task
        if daemon is None or daemon_task != task:
            if daemon is not None:
                rec = shutdown_daemon(daemon)
                _log(f"daemon ({daemon_task}) shutdown: {rec}")
                results[-1]["daemon_shutdown"] = rec
            daemon, dlog = launch_daemon(task, args.gpu, args.port,
                                         payloads_dir, logs_dir)
            daemon_task = task
            _log(f"daemon ({task}) launched pid={daemon.pid} log={dlog}; "
                 f"waiting for IDLE...")
            polls = wait_for_idle(args.port, DAEMON_IDLE_TIMEOUT_S, f"daemon {task}")
            _log(f"daemon ({task}) IDLE after {polls[-1]['elapsed_s']}s")
            (logs_dir / f"daemon-{task}-startup-polls.json").write_text(
                json.dumps(polls, indent=2))

        st = stage_study(task, short, payloads_dir)
        staged = Path(st["staged_dir"])
        out_batch = workroot / f"out-batch-{task}-{short}"
        # The daemon's egress/publish admits ONLY output paths under
        # MAP_PAYLOADS_ROOT (the 59-03 canary contract) — serve outputs must
        # live under the payloads root. Batch outputs have no such constraint.
        out_serve = payloads_dir / f"out-serve-{task}-{short}"
        for d in (out_batch, out_serve):
            if d.exists():
                shutil.rmtree(d)

        _log(f"batch {task}/{short}...")
        res_batch = run_batch(task, short, staged, out_batch, args.gpu, p10_copy)
        _log(f"  batch done in {res_batch['wall_s']}s")

        _log(f"serve {task}/{short}...")
        res_serve = run_serve(task, short, st["study_instance_uid"], staged,
                              out_serve, args.port)
        _log(f"  serve done in {res_serve['wall_s']}s "
             f"(client latency {res_serve.get('client_latency_ms')} ms)")

        rec = compare_pair(task, short, st["study_instance_uid"], res_serve,
                           res_batch, evidence_dir)
        rec["staging"] = st
        results.append(rec)
        print(verdict_line(task, short, rec["pass"]), flush=True)

    if daemon is not None:
        rec = shutdown_daemon(daemon)
        _log(f"daemon ({daemon_task}) shutdown: {rec}")
        results[-1]["daemon_shutdown"] = rec

    # --- post checks (record-first) ----------------------------------------
    gpu_post = nvidia_smi_mem()
    (workroot / "post-nvidia-smi.txt").write_text(nvidia_smi_full())
    (workroot / "post-shm.txt").write_text(shm_df())
    shm_after = shm_study_dirs()
    new_residue = sorted(shm_after - shm_baseline)
    protected_post = protected_newer_count(marker)
    vllm_identical = all(
        gpu_pre.get(g) == gpu_post.get(g) for g in VLLM_GPUS)

    verdict = final_verdict(results)
    report = {
        "verdict": verdict,
        "pairs": results,
        "gpu": {
            "pre_mib": gpu_pre, "post_mib": gpu_post,
            "vllm_gpus_4_7_byte_identical": vllm_identical,
            "gpu0_note": "foreign resident process untouched (no GPU-0 work)",
        },
        "shm": {
            "baseline_study_dirs": sorted(shm_baseline),
            "after_study_dirs": sorted(shm_after),
            "new_residue": new_residue,
            "residue_zero": new_residue == [],
        },
        "protected": {
            "newer_files": protected_post,
            "intact": all(v == 0 for v in protected_post.values())
                      and all(v == 0 for v in protected_pre.values()),
        },
        "p10_harness_copy": {
            "path": str(p10_copy) if p10_copy else None,
            "diff_vs_repo": p10_diff,
            # The copy is derived from the repo file at run time; the repo
            # harness is never written. The diff is the recorded proof that
            # the ONLY change is the CUDA line (58-relock pattern).
            "repo_harness_untouched": True,
        },
        "started_utc": marker.read_text().strip(),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report_path = workroot / "pixel-identity-report.json"
    report_path.write_text(json.dumps(report, indent=2))
    _log(f"report: {report_path}")
    print(verdict, flush=True)
    # Exit 0 iff every pair in the requested matrix passed (6/6 for a full run).
    return 0 if len(results) == len(pairs) and all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
