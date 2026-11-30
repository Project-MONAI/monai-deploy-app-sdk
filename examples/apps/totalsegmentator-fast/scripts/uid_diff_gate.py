#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""Phase 59-07 — 2-study UID-differential gate (Pitfall 14 / 32-04-dev-4
shape, cchmc 33-03 method), GPU 1, venv, no container.

Proves NO cross-study state leaks into outputs: run study A (staged copy 1,
uid P59A), then study B (staged copy 2, uid P59B) — the SAME source bytes
with DIFFERENT UIDs (header patch only: StudyInstanceUID / SeriesInstanceUID
/ per-instance SOPInstanceUID / FrameOfReferenceUID via pydicom; image bytes
untouched). Every VR=='UI' value in A's staged INPUTS (full recursive pydicom
walk incl. FileMetaInformation + input filenames) must be ABSENT from every
.dcm under B's output SEG/ + SR/. Prints UID-OVERLAP=0.

- FrameOfReferenceUID is patched too (cchmc 33-03 finding): an unpatched
  source-shared UID present in both copies would produce a FALSE-POSITIVE
  overlap (it is source identity, not leaked state).
- Standard registry UIDs (SOPClassUID, TransferSyntaxUID,
  ImplementationClassUID, MediaStorageSOPClassUID) are excluded from both
  sets: protocol constants present in every DICOM file, not study identity.
- SEQUENTIAL single-study ProcessStudy RPCs (the ts-fast serve contract is
  one study at a time; no multi-study batch call exists in this app).
- Staging is confined to /raid/tmp/v60-p59-crash/ (refused anywhere else);
  the PROTECTED tcia tree is READ-ONLY (copy2 + header patch on the copy).
- /dev/shm scratch for both studies must be purged (SCR-01 re-check under
  two studies, baseline-relative: pre-existing foreign study_* dirs from
  other work are recorded at preflight and excluded).

Record-first: everything lands under /raid/tmp/v60-p59-crash/ (evidence/,
logs/) and is never deleted by this script.

GPU policy: --gpu must be 1 (GPU 0 carries a ~20,303 MiB resident user
process; GPUs 4-7 run a persistent vLLM service and are NEVER touched).

Run (~8-15 min: one daemon boot + 2 full 44238 studies):
    cd examples/apps/totalsegmentator-fast
    /tmp/monai-env/.venv/bin/python scripts/uid_diff_gate.py --port 8767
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
SRC_STUDY = "06-20-2009-NA-CT-44238"  # the small (42-slice) tcia study

UID_A = "P59A"
UID_B = "P59B"
TASK = "total"

DAEMON_IDLE_TIMEOUT_S = 1500.0
POST_STUDY_IDLE_TIMEOUT_S = 300.0
PROCESS_DEADLINE_S = 900.0
GPU_FREE_LIMIT_MB = 512
VLLM_GPUS = (4, 5, 6, 7)

# Protocol-constant UIDs present in EVERY dicom file — not study identity.
STANDARD_UI_TAGS = frozenset({
    "SOPClassUID",
    "TransferSyntaxUID",
    "ImplementationClassUID",
    "MediaStorageSOPClassUID",
})


def _log(msg):
    print(f"[uid] {msg}", flush=True)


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
    try:
        return sorted(e.name for e in os.scandir("/dev/shm")
                      if e.name.startswith("study_"))
    except FileNotFoundError:
        return []


def preflight(gpu, port):
    for d in (EVIDENCE_DIR, LOG_DIR, PAYLOADS):
        d.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "preflight-uid-nvidia-smi.txt").write_text(sh(["nvidia-smi"]).stdout)
    (LOG_DIR / "preflight-uid-shm.txt").write_text(sh(["df", "-h", "/dev/shm"]).stdout)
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
    _log(f"preflight OK: GPU {gpu} free ({used} MiB), port {port} open, "
         f"baseline study_* entries={len(baseline)}")
    return pre, baseline


# ----------------------------------------------------------------- staging --

def read_source_series_uids():
    """Map source dcm -> its on-disk SeriesInstanceUID (to reproduce the
    series boundary when patching)."""
    src = SRC_ROOT / SRC_STUDY
    out = {}
    for f in sorted(src.rglob("*.dcm")):
        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        out[str(f.relative_to(src))] = str(getattr(ds, "SeriesInstanceUID", "") or "")
    return out


def stage_study_v2(uid: str) -> Path:
    """Correct series-boundary-aware patch: preserve the source's series
    structure (files of the same source series share one patched SIU)."""
    src = SRC_ROOT / SRC_STUDY
    dst = PAYLOADS / f"uid-{uid}"
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    src_series = read_source_series_uids()
    series_map = {}  # source SIU -> patched SIU
    sop_n = 0
    for f in sorted(src.rglob("*.dcm")):
        rel = str(f.relative_to(src))
        out_f = dst / rel
        out_f.parent.mkdir(parents=True, exist_ok=True)
        s = src_series[rel]
        if s not in series_map:
            series_map[s] = f"{uid}.S{len(series_map) + 1:02d}"
        ds = pydicom.dcmread(str(f))
        ds.StudyInstanceUID = uid
        ds.SeriesInstanceUID = series_map[s]
        ds.FrameOfReferenceUID = f"{uid}.F"
        sop_n += 1
        ds.SOPInstanceUID = f"{uid}.I{sop_n:05d}"
        ds.save_as(str(out_f))
    n = sum(1 for _ in dst.rglob("*.dcm"))
    _log(f"staged {uid}: {n} dcm, {len(series_map)} series (header-patch only)")
    return dst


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
        "HOLOSCAN_EMIT_NPY": "0",  # production writer path; scratch still used for SC temp
        "PYTHONPATH": str(APP_DIR),
    })
    return env


class Daemon:
    def __init__(self, gpu, port, payloads_dir, label):
        self.label = label
        self.log_path = LOG_DIR / f"daemon-uid-{label}.log"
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


# ------------------------------------------------------------- UID walking --

def walk_uis(path: Path) -> set:
    """Full pydicom walk: every VR=='UI' element in DataElements (recursing
    into sequences) + FileMetaInformation, minus standard registry UIDs."""
    out = set()
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    for el in ds.file_meta:
        if el.VR == "UI" and el.keyword not in STANDARD_UI_TAGS:
            v = str(el.value).strip()
            if v:
                out.add(v)

    def _rec(dset):
        for el in dset:
            if el.VR == "SQ":
                for item in (el.value or []):
                    _rec(item)
            elif el.VR == "UI" and el.keyword not in STANDARD_UI_TAGS:
                v = str(el.value).strip()
                if v:
                    out.add(v)

    _rec(ds)
    return out


def collect_dir_uis(d: Path, include_filenames: bool) -> set:
    out = set()
    for f in sorted(Path(d).rglob("*.dcm")):
        out |= walk_uis(f)
        if include_filenames:
            out.add(f.name)
    return out


# -------------------------------------------------------------------- gate --

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1,
                        help="GPU index (must be 1; GPU 0 busy, 4-7 = vLLM)")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()

    if args.gpu in VLLM_GPUS:
        sys.exit(f"ERROR: --gpu {args.gpu} refused — GPUs 4-7 run a persistent "
                 "vLLM service and are NEVER touched.")
    if args.gpu != 1:
        _log(f"WARNING: --gpu {args.gpu} is not the designated GPU 1.")
    if WORK_ROOT != Path("/raid/tmp/v60-p59-crash"):
        sys.exit("ERROR: work root changed — staging refused outside /raid/tmp/v60-p59-crash/")

    gpu_pre, baseline = preflight(args.gpu, args.port)

    # ---- stage two disjoint-uid copies of the SAME bytes ----
    in_a = stage_study_v2(UID_A)
    in_b = stage_study_v2(UID_B)
    out_a = PAYLOADS / f"out-uid-{UID_A}"
    out_b = PAYLOADS / f"out-uid-{UID_B}"
    for p in (out_a, out_b):
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    ev = {
        "gate": "uid_diff (59-07, cchmc 33-03 method)",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": args.gpu, "port": args.port,
        "uid_a": UID_A, "uid_b": UID_B,
        "source": str(SRC_ROOT / SRC_STUDY),
        "staging": {"a": str(in_a), "b": str(in_b)},
        "note": "same source bytes, header-patched UIDs (SIU/patched-SIU per "
                "series/SOP/FrameOfReference); standard registry UIDs excluded",
    }

    d = Daemon(args.gpu, args.port, PAYLOADS, "uid")
    passed = False
    try:
        d.wait_idle(args.port)

        # ---- (a) study A ----
        rA = client_process(UID_A, in_a, out_a, args.port)
        jA = rA["json"] or {}
        _log(f"study A ({UID_A}): rc={rA['rc']} ok={jA.get('ok')} "
             f"status={jA.get('status')} {jA.get('latency_ms')} ms")
        if rA["rc"] != 0 or jA.get("ok") is not True or jA.get("status") != "OK":
            raise RuntimeError(f"study A not OK — gate INCONCLUSIVE: {jA}")

        # ---- (b) UID_SET_A: full walk of A's staged inputs + filenames ----
        set_a = collect_dir_uis(in_a, include_filenames=True)
        _log(f"UID_SET_A size = {len(set_a)}")

        # ---- (c) study B ----
        rB = client_process(UID_B, in_b, out_b, args.port)
        jB = rB["json"] or {}
        _log(f"study B ({UID_B}): rc={rB['rc']} ok={jB.get('ok')} "
             f"status={jB.get('status')} {jB.get('latency_ms')} ms")
        if rB["rc"] != 0 or jB.get("ok") is not True or jB.get("status") != "OK":
            raise RuntimeError(f"study B not OK — gate INCONCLUSIVE: {jB}")

        time.sleep(0.5)
        residue = scan_residue()
        new_residue = sorted(set(residue) - set(baseline))

        # ---- (d) UID_SET_B_OUT: every .dcm under B's SEG/ + SR/ ----
        set_b_out = set()
        for sub in ("SEG", "SR"):
            set_b_out |= collect_dir_uis(out_b / sub, include_filenames=True)
        _log(f"UID_SET_B_OUT size = {len(set_b_out)}")

        # ---- (e) real set-intersection assert ----
        overlap = set_a & set_b_out
        seg_files = sorted((out_b / "SEG").glob("*.dcm"))
        if not seg_files:
            raise RuntimeError("no SEG output for study B — gate INCONCLUSIVE")
        b_seg_study_uid = str(pydicom.dcmread(str(seg_files[0]),
                                              stop_before_pixels=True).StudyInstanceUID).strip()
        n_seg = len(seg_files)
        n_sr = len(list((out_b / "SR").glob("*.dcm")))
        asserts = {
            "a_ok": True,
            "b_ok": True,
            "overlap_empty": len(overlap) == 0,
            "b_seg_study_uid_is_P59B": b_seg_study_uid == UID_B,
            "b_seg_complete": n_seg >= 1,
            "b_sr_complete": n_sr >= 1,
            "new_residue_zero": new_residue == [],
        }
        ev.update({
            "studies": {"A": rA, "B": rB},
            "uid_set_a_size": len(set_a),
            "uid_set_b_out_size": len(set_b_out),
            "uid_set_a": sorted(set_a),
            "uid_set_b_out": sorted(set_b_out),
            "overlap": sorted(overlap),
            "b_seg_study_instance_uid": b_seg_study_uid,
            "b_n_seg": n_seg, "b_n_sr": n_sr,
            "devshm_residue": residue, "new_residue": new_residue,
            "asserts": asserts,
            "pass": all(asserts.values()),
            "daemon_log": str(d.log_path),
        })
        passed = all(asserts.values())
        if passed:
            _log(f"UID-OVERLAP=0 (A uids={len(set_a)}, B-out uids={len(set_b_out)})")
        else:
            _log(f"UID-OVERLAP={len(overlap)} — FAIL: {sorted(overlap)[:10]}")
    except Exception as exc:
        traceback.print_exc()
        ev["error"] = f"{type(exc).__name__}: {exc}"
        ev["pass"] = False
    finally:
        d.shutdown(term_first=False)  # SIGKILL on exit (deterministic)
        _log(f"daemon {d.label} stopped")

    gpu_post = nvidia_smi()
    (LOG_DIR / "post-uid-nvidia-smi.txt").write_text(sh(["nvidia-smi"]).stdout)
    ev["gpu_pre"] = gpu_pre
    ev["gpu_post"] = gpu_post
    ev["gpus47_unchanged"] = all(gpu_post.get(g) == gpu_pre.get(g) for g in VLLM_GPUS)
    ev["df_devshm_post"] = sh(["df", "-h", "/dev/shm"]).stdout.strip()
    ev_path = EVIDENCE_DIR / "uid_diff_gate.json"
    ev_path.write_text(json.dumps(ev, indent=2))
    _log(f"evidence: {ev_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
