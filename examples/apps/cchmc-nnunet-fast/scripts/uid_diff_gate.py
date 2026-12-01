#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
#
"""Phase 33-03 — 2-study UID-differential dev gate (SCR-03, GPU 1, venv, no container).

Proves NO cross-study state leaks into outputs: run study A (staged copy 1),
then study B (staged copy 2, disjoint UIDs); every VR=='UI' value in study A's
staged INPUTS (full pydicom walk: DataElements + sequences + FileMetaInformation,
plus input filenames) must be ABSENT from every .dcm under study B's
SEG/SR/SC outputs. Prints UID-OVERLAP=0 and writes evidence JSON.

Design notes:
- A and B are the SAME source study (repo testdata/airway_input) staged twice
  via scripts/stage_study.py with different uids (P33A / P33B): the gate tests
  UID leakage, not shape. stage_study.py patches StudyID/StudyInstanceUID to
  the new uid and regenerates SeriesInstanceUID / per-instance SOPInstanceUID
  / FrameOfReferenceUID, so the two staged copies are fully UID-disjoint
  (without the FrameOfReferenceUID patch, a source-shared UID would produce a
  false-positive overlap — see stage_study.py docstring).
- Standard registry UIDs (SOPClassUID, TransferSyntaxUID,
  ImplementationClassUID, MediaStorageSOPClassUID) are excluded from both
  sets: they are protocol constants present in every DICOM file, not study
  identity.
- SEQUENTIAL single-study ProcessStudy RPCs only — NEVER a multi-study batch
  call (32-gate CountCondition finding 4.2: the multi-study cascade is
  known-broken on study 2+).
- /dev/shm scratch for both studies must be purged after the run (SCR-01
  re-check under 2 studies).
- Evidence recorded first to /raid/tmp/33-gate/ (record-first; nothing under
  /raid/tmp is ever deleted by this script). df /dev/shm + nvidia-smi
  pre/post.

Daemon launch: `python -m my_app serve` with the 32-gate env contract
(CUDA_VISIBLE_DEVICES, MAP_PAYLOADS_ROOT, MAP_GRPC_PORT,
MAP_GRPC_QUEUE_DEPTH=2, HOLOSCAN_MODEL_PATH). Startup IDLE wait bounded 600 s.

GPU policy: --gpu must be 0-3. GPUs 4-7 run a persistent vLLM service and
must NEVER be touched. Daemon SIGKILLed on exit (deterministic).

Exit 0 iff both studies OK, overlap empty, B's SEG StudyInstanceUID == P33B,
and /dev/shm residue == 0.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pydicom

APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parents[2]
CORPUS = REPO_ROOT / "testdata" / "airway_input"
CLIENT = Path(__file__).resolve().parent / "serve_client.py"
STAGE = Path(__file__).resolve().parent / "stage_study.py"
VENV_PY = "/tmp/monai-env/.venv/bin/python"
WORK_ROOT = Path("/raid/tmp/33-gate")
EVIDENCE_DIR = WORK_ROOT / "evidence"
PAYLOADS_DEFAULT = WORK_ROOT / "payloads"

UID_A = "P33A"
UID_B = "P33B"

DAEMON_IDLE_TIMEOUT_S = 600.0
PROCESS_TIMEOUT_S = 700.0  # client deadline 600 + margin

# Protocol-constant UIDs present in EVERY dicom file — not study identity.
STANDARD_UI_TAGS = frozenset({
    "SOPClassUID",
    "TransferSyntaxUID",
    "ImplementationClassUID",
    "MediaStorageSOPClassUID",
})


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
    env.pop("MAP_GRPC_FAULT_INJECT", None)
    env.pop("MAP_SCRATCH_REQUIRED_MB", None)
    if extra_env:
        env.update(extra_env)
    return env


class Daemon:
    def __init__(self, gpu, port, payloads, label, extra_env=None):
        self.label = label
        self.log_path = WORK_ROOT / f"daemon-uid-{label}.log"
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


def run_stage(src, dest, uid):
    r = subprocess.run(
        [VENV_PY, str(STAGE), str(src), str(dest), uid,
         "--modality", "MR", "--thickness", "1.0"],
        capture_output=True, text=True, timeout=600)
    tail = (r.stdout.strip().splitlines() or ["<no output>"])[-3:]
    if r.returncode != 0:
        raise RuntimeError(f"stage_study failed rc={r.returncode}: {' | '.join(tail)}\n"
                           f"{r.stderr.strip()[-2000:]}")
    return tail[-1]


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
    """Union of walk_uis over every .dcm under d (+ filenames if requested)."""
    out = set()
    for f in sorted(Path(d).rglob("*.dcm")):
        out |= walk_uis(f)
        if include_filenames:
            out.add(f.name)
    return out


# ------------------------------------------------------------------- gate --

def run_gate(ev, d, args):
    """Gate body; raises on any hard failure (caught by main, recorded)."""
    polls = d.wait_for_idle(args.port)
    n_init = sum(1 for p in polls if p["status"] == "INITIALIZING")
    print(f"[uid-gate] daemon IDLE after {polls[-1]['elapsed_s']}s ({n_init} INITIALIZING polls)")

    # ---- (a) study A ----
    rA = client_process(UID_A, args.payloads / "uid_a", args.payloads / "out_uid_a", args.port)
    jA = rA["json"] or {}
    if rA["rc"] != 0 or jA.get("ok") is not True or jA.get("status") != "OK":
        raise RuntimeError(f"study A not OK — gate INCONCLUSIVE: {jA}")
    print(f"[uid-gate] study A ({UID_A}): OK {jA.get('latency_ms')} ms")

    # ---- (b) UID_SET_A: full walk of A's staged inputs + filenames ----
    set_a = collect_dir_uis(args.payloads / "uid_a", include_filenames=True)
    print(f"[uid-gate] UID_SET_A size = {len(set_a)}")

    # ---- (c) study B ----
    rB = client_process(UID_B, args.payloads / "uid_b", args.payloads / "out_uid_b", args.port)
    jB = rB["json"] or {}
    if rB["rc"] != 0 or jB.get("ok") is not True or jB.get("status") != "OK":
        raise RuntimeError(f"study B not OK — gate INCONCLUSIVE: {jB}")
    print(f"[uid-gate] study B ({UID_B}): OK {jB.get('latency_ms')} ms")

    # scratch for both studies must be purged (SCR-01 under 2 studies)
    residue = [e.name for e in os.scandir("/dev/shm") if e.name.startswith("study_")]
    print(f"[uid-gate] /dev/shm study_* residue after both studies: {residue or '[]'}")

    # ---- (d) UID_SET_B_OUT: every .dcm under B's SEG/SR/SC ----
    out_b = args.payloads / "out_uid_b"
    set_b_out = set()
    for sub in ("SEG", "SR", "SC"):
        set_b_out |= collect_dir_uis(out_b / sub, include_filenames=True)
    print(f"[uid-gate] UID_SET_B_OUT size = {len(set_b_out)}")

    # ---- (e) real set-intersection assert ----
    overlap = set_a & set_b_out
    seg_files = sorted((out_b / "SEG").glob("*.dcm"))
    if not seg_files:
        raise RuntimeError("no SEG output for study B — gate INCONCLUSIVE")
    b_seg_study_uid = str(pydicom.dcmread(seg_files[0], stop_before_pixels=True).StudyInstanceUID).strip()
    asserts = {
        "a_ok": True,
        "b_ok": True,
        "overlap_empty": len(overlap) == 0,
        "b_seg_study_uid_is_P33B": b_seg_study_uid == UID_B,
        "residue_zero": len(residue) == 0,
    }
    ev.update({
        "studies": {"A": rA, "B": rB},
        "uid_set_a_size": len(set_a),
        "uid_set_b_out_size": len(set_b_out),
        "uid_set_a": sorted(set_a),
        "uid_set_b_out": sorted(set_b_out),
        "overlap": sorted(overlap),
        "b_seg_study_instance_uid": b_seg_study_uid,
        "devshm_residue": residue,
        "asserts": asserts,
        "pass": all(asserts.values()),
        "daemon_log": str(d.log_path),
    })
    ev["df_devshm_post"] = subprocess.run(
        ["df", "-h", "/dev/shm"], capture_output=True, text=True).stdout.strip()
    (WORK_ROOT / "post-uid-nvidia-smi.txt").write_text(
        subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=1, help="GPU index 0-3 (4-7 = vLLM, refused)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--payloads", type=Path, default=PAYLOADS_DEFAULT)
    args = parser.parse_args()

    _refuse_vllm_gpus(args.gpu)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_ROOT / "preflight-uid-nvidia-smi.txt").write_text(
        subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

    ev = {
        "gate": "uid_diff (33-03)",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": args.gpu,
        "port": args.port,
        "uid_a": UID_A, "uid_b": UID_B,
        "note": "same source study staged twice with disjoint UIDs; "
                "standard registry UIDs (SOPClass/TransferSyntax/Implementation) excluded",
        "commands": {
            "stage_a": f"{VENV_PY} scripts/stage_study.py {CORPUS} {args.payloads}/uid_a {UID_A}",
            "stage_b": f"{VENV_PY} scripts/stage_study.py {CORPUS} {args.payloads}/uid_b {UID_B}",
            "daemon": f"python -m my_app serve (32-gate env, CUDA_VISIBLE_DEVICES={args.gpu})",
        },
    }
    ev["df_devshm_pre"] = subprocess.run(
        ["df", "-h", "/dev/shm"], capture_output=True, text=True).stdout.strip()

    # ---- stage two disjoint copies ----
    print(run_stage(CORPUS, args.payloads / "uid_a", UID_A))
    print(run_stage(CORPUS, args.payloads / "uid_b", UID_B))
    ev["staging"] = {"uid_a": str(args.payloads / "uid_a"), "uid_b": str(args.payloads / "uid_b")}

    # ---- daemon ----
    d = Daemon(args.gpu, args.port, args.payloads, "uid")
    try:
        run_gate(ev, d, args)
    except Exception as exc:  # noqa: BLE001 — record evidence, then fail
        ev["error"] = f"{type(exc).__name__}: {exc}"
        ev["pass"] = False
        (EVIDENCE_DIR / "uid_diff_gate.json").write_text(json.dumps(ev, indent=2))
        print(f"[uid-gate] FAIL: {exc}", file=sys.stderr)
    finally:
        d.shutdown(term_first=False)  # SIGKILL on exit (deterministic)
    print(f"[uid-gate] daemon {d.label} SIGKILLed")

    try:
        ev["df_devshm_post"] = subprocess.run(
            ["df", "-h", "/dev/shm"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    (EVIDENCE_DIR / "uid_diff_gate.json").write_text(json.dumps(ev, indent=2))
    print(f"[uid-gate] evidence -> {EVIDENCE_DIR / 'uid_diff_gate.json'}")

    if ev.get("pass"):
        print(f"UID-OVERLAP=0 (A uids={ev['uid_set_a_size']}, B-out uids={ev['uid_set_b_out_size']})")
        return 0
    print(f"UID-OVERLAP={len(ev.get('overlap', []) or [])} — FAIL: {(ev.get('overlap') or [])[:10]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
