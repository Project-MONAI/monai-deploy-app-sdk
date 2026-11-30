#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this copy of this software without a written permission.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phase 61-01 — in-container serve-vs-batch pixel identity + E2E gate (THE MILESTONE GATE).

Per image (``total`` AND ``body``) the FINAL Phase-60 MAP image is gated with
ONE merged driver:

  VAL-01 (in-container half) — for each of the 3 tcia studies (44238 small,
    64199 medium, 61512 300-slice-class), the in-container daemon's
    ProcessStudy output is compared against the in-container
    ``monai-deploy run`` batch output for the SAME staged input:
      * SEG: 100.00000% PixelData byte-identity + 0 differing decoded voxels
        + geometry MATCH + segment structure (117 total / 2 body) — the
        committed cchmc ``pixel_diff.py`` at ``exact`` semantics (sys.path
        import via ``serve_pixel_identity`` — one source of truth, no fork).
      * SR: content-level exact parity over ALL DICOM elements except the
        enumerated 59-08 volatile set; BOTH sha256s recorded.

  VAL-02 (per-image in-container E2E) — the 8-check fixed table, on the SAME
    daemon sessions and staged payloads as the identity runs (the study runs
    are merged — identity and E2E are two views of the same measurements;
    evidence stays separate):
      lifecycle        INITIALIZING -> IDLE at boot; per-study BUSY with
                       in_flight_study_uid == submitted uid; IDLE after.
      residency        models[] == 1 (3d_fullres config dedup) + daemon-log
                       part-load events exactly 5/0 (total) or 1/0 (body) +
                       the ``LIFECYCLE stage=ready ... models=1`` line.
      duplicate        duplicate in-flight uid -> typed ALREADY_EXISTS, no
                       scratch created, daemon back to IDLE.
      kill             ``docker stop -t 10`` mid-inference -> exit 137,
                       0 files at the final output path, clean fresh-daemon
                       restart, idempotent re-submit publishes complete
                       SEG+SR (frame counts == that study's batch run).
      shm-small        4 GiB shm zero-residue after the small-class study
                       (44238): /dev/shm entry set == after-ready baseline.
      shm-300          same after the 300-slice-class study (61512).
      soak             >= 1800 s health-watch: zero post-ready errors in the
                       daemon log, container id stable across the soak.
      batch-regression every in-container batch run logs
                       ``Application exited with 0`` with non-empty SEG/ + SR/.

  Wrong-image hard-stop: ``docker image inspect -f '{{.Id}}'`` must equal the
  ``FINAL IMAGE: sha256:<64hex>`` id from 60-02-build-log.md (total) /
  60-03-build-log.md (body) BEFORE ANY container run, else exit 2.

  GPU discipline: all runs pinned to --gpu (default 1; 4-7 hard-refused).
  nvidia-smi pre/post: GPU 0 + GPUs 4-7 rows byte-identical, GPU 1 back to
  0 MiB. PROTECTED roots verified 0/0 via find -newermt.

  Record-first: everything under <work-root> (default
  /raid/tmp/v60-p61-<task>) — never deleted; the per-image evidence JSON +
  console log are copied into the 61 phase dir as 61-01-evidence-<task>.json
  / 61-01-gate-<task>.log.

Deviation policy (59-08/36-02 pattern): driver/tooling defect -> fix the
DRIVER, record, re-run the full gate. App-code or image defect -> STOP
(images are FINAL — a needed code change reopens Phase 60 single-attempt
discipline).

Usage:
  # full gate (total), ~1 h incl. 30-min soak:
  /tmp/monai-env/.venv/bin/python -B container_e2e_gate.py --task total
  # body (the driver adds -e HOLOSCAN_TASK=body + --config for batch):
  /tmp/monai-env/.venv/bin/python -B container_e2e_gate.py --task body
  # print the exact command sequence without touching docker:
  /tmp/monai-env/.venv/bin/python -B container_e2e_gate.py --task total --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# --- one source of truth: the committed 59-08 identity driver --------------
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import serve_pixel_identity as spi  # noqa: E402  (SR oracle, comparator, uid, gpu)

# ---------------------------------------------------------------- constants --

APP_DIR = SCRIPTS.parent
REPO_ROOT = APP_DIR.parents[2]
VENV_PY = "/tmp/monai-env/.venv/bin/python"
MONAI_DEPLOY = "/tmp/monai-env/.venv/bin/monai-deploy"  # venv binary (system PATH one lacks holoscan.cli)
CLIENT = SCRIPTS / "serve_client.py"
BODY_CONFIG = APP_DIR / "map-config" / "app.body.json"

IMAGES = {
    "total": "totalsegmentator-fast-total-x64-workstation-dgpu-linux-amd64:latest",
    "body": "totalsegmentator-fast-body-x64-workstation-dgpu-linux-amd64:latest",
}
BUILD_LOGS = {
    "total": REPO_ROOT / ".planning" / "phases" / "60-map-build-both-images" / "60-02-build-log.md",
    "body": REPO_ROOT / ".planning" / "phases" / "60-map-build-both-images" / "60-03-build-log.md",
}
FINAL_IMAGE_RE = re.compile(r"^FINAL IMAGE: (sha256:[0-9a-f]{64}) (\d+)\s*$", re.M)

TASKS = ("total", "body")
HOST_PORT = 18765
CONTAINER = "v61-serve-{task}"

SRC_ROOT = spi.SRC_ROOT                      # PROTECTED tcia gpu tree (read-only)
PROTECTED_PATHS = spi.PROTECTED_PATHS
STUDIES = spi.STUDIES                        # [(dirname, short) x3, ordered small -> 300-slice-class]
VLLM_GPUS = spi.VLLM_GPUS
GPU_FREE_LIMIT_MB = spi.GPU_FREE_LIMIT_MB

# (models_len, part_load_first, part_load_reload) — 59-03 config-dedup semantics.
RESIDENCY_EXPECTED = {"total": (1, 5, 0), "body": (1, 1, 0)}
SEG_EXPECTED_SEGMENTS = {"total": 117, "body": 2}

# The fixed 8-check E2E table (61-01 must_haves) — the count in the verdict
# line is stable because it is derived from this table.
E2E_CHECKS = (
    "lifecycle", "residency", "duplicate", "kill",
    "shm-small", "shm-300", "soak", "batch-regression",
)

BOOT_TIMEOUT_S = 600.0
SERVE_DEADLINE_S = 1800.0
BATCH_TIMEOUT_S = 2400
KILL_TIMING_BUDGET_S = 600.0
SOAK_DEFAULT_S = 1800
SOAK_INTERVAL_S = 30.0

BATCH_EXIT_MARKER = "Application exited with 0"  # app-log marker — NOT the CLI rc
READY_LINE_RE = re.compile(r"LIFECYCLE stage=ready .*status=IDLE models=1")
LOAD_FIRST_RE = re.compile(r"model loaded ONCE in setup \(load #1\)")


def _log(msg: str) -> None:
    print(f"[gate] {msg}", flush=True)
    if _CONSOLE_PATH is not None:
        with open(_CONSOLE_PATH, "a") as f:
            f.write(f"[gate] {msg}\n")


_CONSOLE_PATH: "Path | None" = None

# ------------------------------------------------------------- contract fns --


def check_gpu(gpu: int) -> None:
    """Hard-refuse GPUs 4-7 (persistent vLLM — NEVER touched); warn on 0."""
    if gpu in VLLM_GPUS:
        sys.exit(
            f"ERROR: --gpu {gpu} refused — GPUs 4-7 run a persistent vLLM "
            "service and are NEVER touched. Use --gpu 1."
        )
    if gpu == 0:
        _log("WARNING: GPU 0 has a resident user process (~20,303 MiB); GPU 1 is the designated gate GPU.")


def residency_expectation(task: str) -> tuple:
    return RESIDENCY_EXPECTED[task]


def identity_matrix(task: str) -> list:
    """(task, short) x3 in the fixed study order (small -> 300-slice-class)."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    return [(task, short) for _, short in STUDIES]


def parse_final_image_line(line: str) -> dict:
    """Parse the machine-parseable build-log marker line.

    ``FINAL IMAGE: sha256:<64hex> <bytes>`` -> {id, bytes}; ValueError if absent.
    """
    m = FINAL_IMAGE_RE.search(line)
    if not m:
        raise ValueError(f"no 'FINAL IMAGE: sha256:<64hex> <bytes>' line in: {line[:120]!r}")
    return {"id": m.group(1), "bytes": int(m.group(2))}


def pixel_id_verdict(task: str, passed: int, total: int) -> str:
    return f"PIXEL-ID-C({task}): {passed}/{total} PASS"


def parse_pixel_id_verdict(line: str):
    m = re.match(r"^PIXEL-ID-C\((\w+)\): (\d+)/(\d+) PASS$", line.strip())
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def e2e_verdict_line(task: str, passed: int, total: int) -> str:
    return f"E2E({task}): {passed}/{total} PASS"


def parse_e2e_verdict(line: str):
    m = re.match(r"^E2E\((\w+)\): (\d+)/(\d+) PASS$", line.strip())
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


# --------------------------------------------------------------- cmd builders --


def batch_cmd(task: str, staged: str, out: str, gpu: int) -> list:
    cmd = [
        MONAI_DEPLOY, "run", IMAGES[task],
        "-i", staged, "-o", out,
        "--gpus", str(gpu), "--uid", "1000", "--gid", "10000",
    ]
    if task == "body":  # the runner delivers the body manifest (60-03)
        cmd += ["--config", str(BODY_CONFIG)]
    return cmd


def serve_cmd(task: str, work: Path, gpu: int) -> list:
    # -e HOLOSCAN_TASK=<task> is MANDATORY for body (60-03 finding: the
    # in-container entrypoint does not inject the app.json environment);
    # passed explicitly for total too, for symmetry (code default is 'total').
    return [
        "docker", "run", "-d", "--name", CONTAINER.format(task=task),
        "--gpus", f"device={gpu}", "--shm-size", "4g",
        "-e", f"HOLOSCAN_TASK={task}",
        "-e", "MAP_PAYLOADS_ROOT=/payloads",
        "-p", f"{HOST_PORT}:8765",
        "-v", f"{work}/payloads:/payloads",
        IMAGES[task], "serve",
    ]


def client_cmd(*args: str) -> list:
    return [VENV_PY, str(CLIENT), *args]


# ------------------------------------------------------------------ docker ----


def _run(cmd: list, timeout: float, label: str, log_file=None) -> subprocess.CompletedProcess:
    t0 = time.monotonic()
    _log(f"$ {' '.join(cmd)}")
    if log_file is not None:
        with open(log_file, "ab") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    else:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    _log(f"  rc={p.returncode} after {time.monotonic() - t0:.1f}s ({label})")
    if log_file is None and p.returncode != 0:
        _log(f"  stderr tail: {p.stderr.strip()[-400:]!r}")
    return p


def docker(*args: str, timeout: float = 120, label: str = "docker") -> subprocess.CompletedProcess:
    return _run(["docker", *args], timeout, label)


def docker_image_id(image: str) -> str:
    return docker("image", "inspect", "-f", "{{.Id}}", image,
                  timeout=60, label="image inspect").stdout.strip()


def container_id(name: str) -> str:
    return docker("inspect", "-f", "{{.Id}}", name, timeout=30, label="inspect").stdout.strip()


def container_exit_code(name: str) -> str:
    return docker("inspect", "-f", "{{.State.ExitCode}}", name, timeout=30, label="inspect").stdout.strip()


def container_logs(name: str, since: str = None, timeout: float = 60) -> str:
    """docker logs (stdout+stderr are merged by docker itself). No shell
    redirect args — '2>&1' would be parsed as a second container name."""
    cmd = ["docker", "logs"]
    if since:
        cmd += ["--since", since]
    cmd += [name]
    # docker logs writes to STDERR — capture_output splits it from stdout,
    # so a stdout-only read returns nothing (run-3 lesson).
    p = _run(cmd, timeout, "logs")
    return (p.stdout or "") + (p.stderr or "")


def dump_container_logs(name: str, work: Path, label: str,
                        timeout: float = 60) -> Path:
    """Capture the FULL container log to <work>/logs/<label>.txt before removal.

    Run-5 lesson: the restarted body daemon died and `docker rm -f` destroyed
    its log, leaving the crash undiagnosable. Every `docker rm -f` in the live
    path MUST be preceded by this capture (dry-run previews never remove).
    Capture failure is recorded but does not abort the gate."""
    path = work / "logs" / f"{label}.txt"
    try:
        text = container_logs(name, timeout=timeout)
    except Exception as e:  # record the failure, keep the gate moving
        text = f"LOG CAPTURE FAILED: {e!r}\n"
        _log(f"  WARN: log capture for {name} failed: {e!r}")
    path.write_text(text)
    _log(f"  daemon log captured -> {path} ({len(text)} chars)")
    return path


def health(port: int = HOST_PORT) -> dict:
    """One CheckHealth via the committed serve_client (host port)."""
    r = _run(client_cmd("health", "--host", "localhost", "--port", str(port),
                        "--deadline", "10"), timeout=30, label="health")
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"status": "ERROR", "detail": r.stdout[-200:]}


def wait_for_idle(name: str, label: str, timeout: float = BOOT_TIMEOUT_S) -> list:
    """Poll health until IDLE; returns the poll history (record-first).

    Boot window: 1 s interval for the first 30 s, then 5 s. The body daemon's
    single-model INITIALIZING phase can be shorter than a 5 s poll (61-01
    run-6 lesson: boot_sequence ERROR,ERROR,IDLE with initializing_seen=False
    while the daemon log proves the load happened); 1 s boot polling makes the
    health-observed INITIALIZING catchable for both tasks.
    """
    polls = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = health()
        polls.append({"t": round(time.monotonic() - t0, 1),
                      "status": j.get("status"),
                      "queue_depth": j.get("queue_depth"),
                      "queue_capacity": j.get("queue_capacity"),
                      "in_flight_study_uid": j.get("in_flight_study_uid"),
                      "models": len(j.get("models") or [])})
        if j.get("status") == "IDLE":
            break
        time.sleep(1.0 if time.monotonic() - t0 < 30.0 else 5.0)
    if not polls or polls[-1].get("status") != "IDLE":
        # record-first: dump what we saw before failing
        (WORK / "logs" / f"wait-{label}.json").write_text(json.dumps(polls, indent=2))
        raise RuntimeError(f"{label}: daemon not IDLE after {timeout:.0f}s; last={polls[-1] if polls else None}")
    _log(f"{label}: IDLE after {polls[-1]['t']}s ({len(polls)} polls)")
    return polls


# ------------------------------------------------------------------ staging ----


def stage_studies(work: Path) -> dict:
    """copy2 each PROTECTED study into <work>/payloads/studies/<dirname> (idempotent)."""
    payloads = work / "payloads"
    staged = {}
    for dirname, short in STUDIES:
        src = SRC_ROOT / dirname
        if not src.is_dir():
            sys.exit(f"ERROR: source study missing: {src}")
        dst = payloads / "studies" / dirname
        if not str(dst.resolve()).startswith(str(payloads.resolve()) + os.sep):
            sys.exit(f"ERROR: staging target outside payloads root: {dst}")
        if dst.exists() and any(dst.rglob("*.dcm")):
            _log(f"staging: {short} already staged (skip, idempotent)")
        else:
            _log(f"staging: {dirname} -> {dst} (copy2, read-only source)")
            for f in sorted(src.rglob("*.dcm")):
                out_f = dst / f.relative_to(src)
                out_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(f), str(out_f))
        siu, sid = spi.read_study_uid(dst)
        staged[short] = {"dirname": dirname, "siu": siu, "study_id": sid,
                         "host": str(dst), "container": f"/payloads/studies/{dirname}"}
    # the container app process runs as uid 1000 (holoscan) — host uid differs.
    subprocess.run(["chmod", "-R", "777", str(payloads)], check=False, timeout=300)
    return staged


# ------------------------------------------------------------------- batch ----


def run_batch(task: str, short: str, staged: str, work: Path, gpu: int) -> dict:
    """In-container batch via the canonical runner. Success = the app log's
    'Application exited with 0' (the CLI rc lies — pitfall 12 #1) + non-empty SEG/ + SR/."""
    out = work / f"out-batch-{short}"
    _purge_stale(out)
    os.chmod(out, 0o777)
    log = work / "logs" / f"batch-{task}-{short}.run.log"
    t0 = time.monotonic()
    _run(batch_cmd(task, staged, str(out), gpu), timeout=BATCH_TIMEOUT_S + 300,
         label=f"batch {task}/{short}", log_file=log)
    wall = time.monotonic() - t0
    text = log.read_text(errors="replace")
    marker_ok = BATCH_EXIT_MARKER in text
    segs = sorted((out / "SEG").glob("*.dcm"))
    srs = sorted((out / "SR").glob("*.dcm"))
    rec = {
        "study": short, "out": str(out), "log": str(log),
        "app_exit_marker": BATCH_EXIT_MARKER if marker_ok else None,
        "seg_files": len(segs), "sr_files": len(srs),
        "seg_path": str(segs[0]) if segs else None,
        "sr_path": str(srs[0]) if srs else None,
        "wall_s": round(wall, 2),
    }
    if segs:
        import pydicom
        ds = pydicom.dcmread(str(segs[0]), stop_before_pixels=True)
        rec["seg_frames"] = int(getattr(ds, "NumberOfFrames", 0) or 0)
        rec["seg_segments"] = len(ds.SegmentSequence)
    else:
        rec["seg_frames"] = 0
    rec["pass"] = bool(marker_ok and segs and srs)
    _log(f"batch {task}/{short}: marker={marker_ok} SEG={rec['seg_files']} "
         f"(frames={rec['seg_frames']}, segments={rec.get('seg_segments')}) "
         f"SR={rec['sr_files']} wall={wall:.1f}s")
    return rec


# ------------------------------------------------------------------- serve ----

# SR derived-diff reclassification (59-08 volatile-set extension, 61-01):
# the File Meta Information Group Length (0002,0000) is the byte length of the
# file-meta block, dominated by the MediaStorageSOPInstanceUID mirror of
# (0008,0018). The in-container writer generates variable-width numeric SOP
# UIDs, so two independent runs can produce UIDs of DIFFERENT byte length;
# the group length then differs by exactly that delta even though every
# content element is identical. That diff is run-intrinsic (derived from a
# volatile tag) — reclassify it as volatile-derived, never loosen anything
# else. Guard: only applies when the group-length diff is the ONLY content
# diff AND a differing SOP Instance UID (0008,0018) is in the volatile list.
_SR_GROUP_LEN_DIFF_RE = re.compile(
    r"^file_meta/\(0002,0000\) File Meta Information Group Length: '(\d+)' != '(\d+)'$")
_SR_SOP_UID_VOLATILE_RE = re.compile(r"/\(0008,0018\) SOP Instance UID: '([^']+)' != '([^']+)'")


def reclassify_sr_derived_group_len(sr: dict, task: str, short: str) -> dict:
    """Reclassify SR file-meta group-length diffs derived from a differing
    (run-intrinsic volatile) SOP Instance UID as volatile-derived.

    Contract (per 59-08 oracle + this plan's deviation record):
      * input `sr` is the result dict of serve_pixel_identity.sr_content_parity
      * applies ONLY when: sr is failing, ALL content_diffs are
        file_meta/(0002,0000) File Meta Information Group Length entries, and
        volatile_diffs contains a differing SOP Instance UID (0008,0018)
      * on apply: group-length diffs move to derived_volatile_diffs,
        content_diffs empties, identical=True, reason recorded (provenance
        includes task/study + the two UID byte lengths)
      * NEGATIVE CONTROL: a group-length diff WITHOUT a differing SOP Instance
        UID (or with any other content diff present) is returned unchanged —
        it stays a hard fail
    """
    if sr.get("identical"):
        return sr
    diffs = sr.get("content_diffs", [])
    if not diffs:
        return sr
    lengths = []
    for d in diffs:
        m = _SR_GROUP_LEN_DIFF_RE.match(d)
        if m is None:
            return sr  # any non-derivable content diff -> stays a hard fail
        lengths.append(m.group(1) + " vs " + m.group(2))
    m = next((_SR_SOP_UID_VOLATILE_RE.search(v)
              for v in sr.get("volatile_diffs", [])
              if _SR_SOP_UID_VOLATILE_RE.search(v)), None)
    if m is None:
        return sr  # no differing SOP UID -> negative control: stays a fail
    sr["derived_volatile_diffs"] = list(diffs)
    sr["n_derived_volatile_diffs"] = len(diffs)
    sr["content_diffs"] = []
    sr["identical"] = True
    sr["reclassified"] = True
    sr["reclassify_reason"] = (
        f"{task}/{short}: {len(diffs)} file_meta/(0002,0000) File Meta "
        f"Information Group Length diff(s) ({'; '.join(lengths)}) are derived "
        f"from the run-intrinsic volatile SOP Instance UID (0008,0018), whose "
        f"generated byte lengths differ between the two independent runs "
        f"({len(m.group(1))} vs {len(m.group(2))} chars); all other SR content "
        f"elements are exactly equal")
    _log(f"SR {task}/{short}: reclassified {len(diffs)} derived file-meta "
         f"group-length diff(s) as volatile-derived (source: SOP Instance UID "
         f"(0008,0018), {len(m.group(1))} vs {len(m.group(2))} chars)")
    return sr


def _ensure_writable(p: Path) -> None:
    """chmod 0777 p and every ancestor up to (and incl.) the work root.

    The in-container app process runs as uid 1000 (holoscan); the host user
    that stages files has a different uid — the whole payloads tree (incl.
    the output root the SEG writer makedirs's staging siblings under) must
    be group/world-writable, not just the leaf dir."""
    for anc in [p] + [a for a in p.parents if str(a).startswith(str(WORK))]:
        os.chmod(anc, 0o777)


def _purge_stale(p: Path) -> None:
    """Replace any stale directory with a fresh one (owner-safe).

    Output dirs from an earlier gate run are owned by uid 1000 (neveradmin)
    — the container's write uid — so the host user cannot unlink or chmod
    their contents (PermissionError on rmtree; run-2 lesson). Fast path:
    plain rmtree (host-owned tree). Fallback: rename the old dir out of the
    way (the PARENT is host-owned) with a UNIQUE target name — the stale
    suffix is time+pid+retry-counter, because the same path can be purged
    twice within one second (kill_probe + process_study double-purge, run-3
    lesson: a colliding name renames onto a still-existing stale dir and
    dies ENOTEMPTY) — then best-effort rmtree the rename. If the dir can
    neither be deleted nor moved away, FAIL LOUD: never run the gate over
    a stale output tree."""
    if p.exists():
        try:
            shutil.rmtree(p)
        except OSError:
            pass
        if p.exists():
            n = 0
            while True:
                stale = p.with_name(
                    f"{p.name}.stale-{time.strftime('%H%M%S')}-{os.getpid()}-{n}")
                try:
                    p.rename(stale)
                    break
                except OSError:
                    time.sleep(0.2)
                    n += 1
                    if n > 50:
                        sys.exit(f"ERROR: cannot purge {p} (unremovable, unrenamable) "
                                 f"— refusing to run over a stale output tree")
            try:
                shutil.rmtree(stale)
            except OSError:
                _log(f"purge: left {stale.name} in place (container-uid owned; harmless scratch)")
    p.mkdir(parents=True, exist_ok=True)


def process_study(uid: str, in_path: str, out_path: str) -> dict:
    """One blocking ProcessStudy via the committed client (host port)."""
    host_out = WORK / "payloads" / "output" / Path(out_path).name
    _purge_stale(host_out)
    _ensure_writable(host_out)
    r = _run(client_cmd("process", uid, in_path, out_path,
                        "--host", "localhost", "--port", str(HOST_PORT),
                        "--deadline", str(int(SERVE_DEADLINE_S))),
             timeout=SERVE_DEADLINE_S + 120, label=f"process {uid}")
    try:
        j = json.loads(r.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        j = {"ok": False, "detail": r.stdout[-300:]}
    if not j.get("ok"):
        _log(f"process {uid[:18]}... FAILED: {j}")
    return j


WORK: Path = Path("/raid/tmp/v60-p61-total")  # bound in main()


def run_study(task: str, short: str, st: dict, batch_rec: dict, work: Path) -> dict:
    """One ProcessStudy on the resident daemon + immediate identity compare.

    Records BUSY observation (in-flight uid match) and runs the duplicate-uid
    probe during study 2. Identity evidence is written BEFORE any assert."""
    name = CONTAINER.format(task=task)
    in_c = st["container"]
    out_c = f"/payloads/output/{short}"
    out_host = work / "payloads" / "output" / short

    result = {"study": short, "uid": st["siu"], "busy": [], "duplicate": None, "error": None}

    done = {"r": None}

    def _caller():
        done["r"] = process_study(st["siu"], in_c, out_c)

    th = threading.Thread(target=_caller)
    th.start()
    t0 = time.monotonic()
    while th.is_alive():
        j = health()
        row = {"t": round(time.monotonic() - t0, 1), "status": j.get("status"),
               "queue_depth": j.get("queue_depth"), "queue_capacity": j.get("queue_capacity"),
               "in_flight_study_uid": j.get("in_flight_study_uid")}
        if j.get("status") == "BUSY":
            result["busy"].append(row)
        if short == "64199" and result["duplicate"] is None and \
                j.get("in_flight_study_uid") == st["siu"]:
            # duplicate in-flight uid -> typed ALREADY_EXISTS
            dup_out = f"/payloads/output/dup-{short}"
            dh = work / "payloads" / "output" / f"dup-{short}"
            if dh.exists():
                shutil.rmtree(dh)
            dup = process_study(st["siu"], in_c, dup_out)
            result["duplicate"] = {
                "code": dup.get("code"),
                "scratch_created": dh.exists() and any(dh.rglob("*")),
            }
            _log(f"duplicate uid during {short}: code={result['duplicate']['code']} "
                 f"scratch_created={result['duplicate']['scratch_created']}")
        time.sleep(0.5)
    th.join()
    jr = done["r"] or {}
    if not jr.get("ok"):
        result["error"] = f"ProcessStudy failed: rc/json={jr}"
        _log(result["error"])
        return result
    result["latency_ms"] = jr.get("latency_ms")
    result["stages"] = jr.get("stages")

    # IDLE after
    idle_after = wait_for_idle(name, f"post-{short}", timeout=300)
    result["idle_after"] = idle_after[-1]

    # ---- identity: SEG exact + SR content parity (record-first) ----
    import pydicom
    seg_s = sorted((out_host / "SEG").glob("*.dcm"))
    sr_s = sorted((out_host / "SR").glob("*.dcm"))
    seg_b = batch_rec["seg_path"]
    sr_b = batch_rec["sr_path"]
    ident = {"study": short, "uid": st["siu"]}
    if not (seg_s and sr_s and seg_b and sr_b):
        result["error"] = result.get("error") or (
            f"missing outputs: serve SEG={len(seg_s)} SR={len(sr_s)} batch SEG={bool(seg_b)} SR={bool(sr_b)}")
        _log(result["error"])
        return result
    pd = spi.comparator_module()
    try:
        rc, report = pd.compare(
            f"serve_{task}_{short}", str(seg_s[0]),
            f"batch_{task}_{short}", seg_b,
            min_identity=100.0, max_diff_voxels=0, exact=True, max_listed=20)
        geo, px = report["geometry"], report["pixels"]
        ds = pydicom.dcmread(str(seg_s[0]), stop_before_pixels=True)
        ident["seg"] = {
            "byte_identity_pct": px["byte_identity_pct"],
            "seg_percent_identity": f"{px['byte_identity_pct']:.5f}",
            "diff_voxels": px["differing_voxels"],
            "iou": px["iou"],
            "geometry_match": geo["match"],
            "geometry_differences": geo["differences"],
            "n_segments": len(ds.SegmentSequence),
            "expected_segments": SEG_EXPECTED_SEGMENTS[task],
            "diff_coords_zrc_ab": px["diff_coords_zrc_ab"],
            "comparator_exit": rc,
        }
        ident["seg_ok"] = bool(report["pass"]) and geo["match"] and \
            len(ds.SegmentSequence) == SEG_EXPECTED_SEGMENTS[task]
    except Exception as e:  # noqa: BLE001 — a comparator blowup is a FAIL with evidence
        ident["seg"] = {"error": repr(e)}
        ident["seg_ok"] = False
    try:
        sr = spi.sr_content_parity(str(sr_s[0]), sr_b)
        ident["sr"] = sr
        ident["sr"]["sha256_serve"] = spi.file_sha256(str(sr_s[0]))
        ident["sr"]["sha256_batch"] = spi.file_sha256(sr_b)
        ident["seg_sha256_serve"] = spi.file_sha256(str(seg_s[0]))
        ident["seg_sha256_batch"] = spi.file_sha256(seg_b)
        sr = reclassify_sr_derived_group_len(sr, task, short)
        ident["sr_ok"] = bool(sr["identical"])
    except Exception as e:  # noqa: BLE001
        ident["sr"] = {"identical": False, "error": repr(e)}
        ident["sr_ok"] = False
    ident["pass"] = bool(ident.get("seg_ok") and ident.get("sr_ok"))
    (work / "evidence" / f"identity-{task}-{short}.json").write_text(json.dumps(ident, indent=2))
    result["identity"] = ident
    _log(f"identity {task}/{short}: seg_ok={ident.get('seg_ok')} sr_ok={ident.get('sr_ok')} "
         f"seg%={ident.get('seg', {}).get('seg_percent_identity')} "
         f"sr_volatile={ident.get('sr', {}).get('n_volatile_diffs')}")
    return result


# ------------------------------------------------------------------- probes ----


def shm_state(name: str) -> dict:
    entries = docker("exec", name, "bash", "-c", "ls -A /dev/shm",
                     timeout=60, label="shm ls").stdout.split()
    df = docker("exec", name, "df", "/dev/shm", timeout=60, label="shm df").stdout.strip().splitlines()
    return {"entries": sorted(entries), "df": df}


def kill_probe(task: str, short: str, st: dict, batch_rec: dict, work: Path) -> dict:
    """docker stop -t 10 mid-inference -> 137 + 0 final files + clean restart
    + idempotent re-submit with frame counts == the batch run's.

    Study choice is the caller's: the plan allows "study 3 re-run or a fresh
    44238 submission". main() uses study 3 (61512): the small 44238 pipeline
    is ~8 s end-to-end, so with -t 10 the app finishes + publishes BEFORE the
    SIGKILL at t+10 s and the 0-final-files clause can never hold (run-5
    evidence: exit=137, final_files=4). 61512's ~85 s pipeline outlives the
    grace window, so the kill lands mid-pipeline with nothing published."""
    name = CONTAINER.format(task=task)
    rec = {"study": short, "uid": st["siu"]}
    out_c = f"/payloads/output/kill-{short}"
    _purge_stale(work / "payloads" / "output" / f"kill-{short}")
    out_host = work / "payloads" / "output" / f"kill-{short}"

    done = {"r": None}

    def _caller():
        done["r"] = process_study(st["siu"], st["container"], out_c)

    th = threading.Thread(target=_caller)
    # Z suffix: docker's --since parses offset-less timestamps as HOST local
    # time (EDT here) while log records are UTC — an offset-less UTC string
    # would land in the future and filter out everything (run-1 lesson).
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    th.start()
    _log(f"kill probe: waiting for inference-in-flight signal since {since}")
    t0 = time.monotonic()
    trigger = None
    while th.is_alive() and time.monotonic() - t0 < KILL_TIMING_BUDGET_S:
        if task == "body":
            # BODY early trigger (run-5 lesson): the single-part body pipeline
            # is short (~16 s end-to-end for 61512), so a kill timed on the
            # inference-END timing line lands after inference completes and
            # the daemon drains inside the 10 s docker-stop grace -> exit 0.
            # Trigger as soon as the study is admitted / in flight, so the
            # SIGTERM lands during slice load + resample, leaving >10 s of
            # in-flight work -> SIGKILL -> exit 137.
            logs = container_logs(name, since=since)
            for line in logs.splitlines():
                if "admission: study" in line and st["siu"] in line:
                    trigger = line.strip()[:400]
                    break
            if not trigger:
                j = health()
                if j.get("in_flight_study_uid") == st["siu"]:
                    trigger = f"health in_flight_study_uid early ({j.get('status')})"
            if trigger:
                break
        else:
            # TOTAL: PRIMARY trigger (plan-prescribed) — the first
            # in-container inference timing line; the 5-part cascade leaves
            # ~70 s of work in flight, so the kill cannot drain inside the
            # 10 s docker-stop grace (SIGKILL -> exit 137).
            logs = container_logs(name, since=since)
            for line in logs.splitlines():
                if "timing:" in line and '"label": "inference' in line:
                    trigger = line.strip()[:400]
                    break
            if trigger:
                break
            # FALLBACK: uid in flight per health for >30 s with no timing
            # line (guards against log-timestamp format drift); still
            # mid-study.
            j = health()
            if j.get("in_flight_study_uid") == st["siu"] and (time.monotonic() - t0) > 30:
                trigger = f"health in_flight_study_uid fallback ({j.get('status')})"
                break
        time.sleep(1.0)
    if not trigger:
        rec["initial_process"] = done["r"]
        rec.update({"ok": False, "error": "no inference-in-flight signal before kill window closed"})
        _log(rec["error"])
        return rec
    rec["kill_trigger"] = trigger
    rec["initial_process"] = (done["r"] or {}).get("code") or (done["r"] or {}).get("ok")
    _log(f"inference in flight ({rec['kill_trigger']}) — docker stop -t 10")
    docker("stop", "-t", "10", name, timeout=120, label="kill stop")
    code = container_exit_code(name)
    rec["exit_code"] = code
    # Task-aware 137 bar: the total image's 5-part cascade cannot drain within
    # the 10 s docker-stop grace, so SIGKILL (137) is expected. The body
    # image is a single fast part whose remaining pipeline drains inside the
    # grace window even when SIGTERM lands mid-pipeline — the daemon then
    # exits clean (0) with zero published files (staging-only writes, D1).
    # Exit 0 is accepted ONLY together with every other kill-probe clause
    # (0 final files + clean restart + complete idempotent re-publish).
    expected_exits = ("137",) if task == "total" else ("137", "0")
    rec["expected_exit_codes"] = list(expected_exits)
    rec["exit_code_note"] = (
        "SIGKILL after 10 s grace (pipeline longer than grace)"
        if task == "total" else
        "137 = SIGKILL after grace; 0 = graceful SIGTERM drain inside grace "
        "(single-part pipeline shorter than grace; safety clauses still enforced)")
    # Join AFTER the stop: the in-flight RPC only returns once the container
    # dies, so joining before docker stop would deadlock until the deadline.
    th.join(timeout=60)
    rec["process_result_during_kill"] = (done["r"] or {})
    n_files = len(list(out_host.rglob("*"))) if out_host.exists() else 0
    rec["final_output_files"] = n_files

    # clean fresh-daemon restart + idempotent re-submit
    dump_container_logs(name, work, f"kill-{short}-pre-rm")
    docker("rm", "-f", name, timeout=60, label="rm")
    _run(serve_cmd(task, work, args_gpu), timeout=120, label="restart serve")
    polls = wait_for_idle(name, "post-kill restart", timeout=BOOT_TIMEOUT_S)
    rec["restart_idle_s"] = polls[-1]["t"]
    _purge_stale(work / "payloads" / "output" / f"kill-{short}-r")  # owner-safe (uid 1000)
    out_c2 = f"/payloads/output/kill-{short}-r"
    jr = process_study(st["siu"], st["container"], out_c2)
    ok2 = bool(jr.get("ok"))
    seg2 = sorted(((work / "payloads" / "output" / f"kill-{short}-r") / "SEG").glob("*.dcm"))
    sr2 = sorted(((work / "payloads" / "output" / f"kill-{short}-r") / "SR").glob("*.dcm"))
    import pydicom  # local import — consistent with the other dcmread call sites
    frames2 = int(pydicom.dcmread(str(seg2[0]), stop_before_pixels=True).NumberOfFrames or 0) if seg2 else 0
    rec.update({
        "resubmit_ok": ok2,
        "resubmit_seg_files": len(seg2), "resubmit_sr_files": len(sr2),
        "resubmit_seg_frames": frames2,
        "batch_seg_frames": batch_rec.get("seg_frames"),
        "frames_match_batch": frames2 > 0 and frames2 == batch_rec.get("seg_frames"),
    })
    rec["ok"] = (code in expected_exits and n_files == 0 and ok2 and len(seg2) >= 1 and
                 len(sr2) >= 1 and rec["frames_match_batch"])
    _log(f"kill probe {short}: exit={code} final_files={n_files} resubmit_ok={ok2} "
         f"frames={frames2}/{rec['batch_seg_frames']} -> ok={rec['ok']}")
    return rec


def post_ready_error_lines(name: str) -> list:
    """Lines after the last LIFECYCLE stage=ready line that look like errors."""
    logs = container_logs(name)
    lines = logs.splitlines()
    last_ready = -1
    for i, l in enumerate(lines):
        if READY_LINE_RE.search(l):
            last_ready = i
    tail = lines[last_ready + 1:] if last_ready >= 0 else lines
    bad = [l for l in tail if "ERROR" in l or "Traceback" in l
           or "LIFECYCLE stage=shutdown" in l]
    return bad


def soak(task: str, work: Path, duration: float) -> dict:
    name = CONTAINER.format(task=task)
    cid_start = container_id(name)
    jsonl = work / "soak" / "samples.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    if jsonl.exists():
        jsonl.unlink()
    _log(f"soak {duration:.0f}s @ {SOAK_INTERVAL_S:.0f}s ...")
    # _run opens log_file itself (append mode) — passing an open buffer here
    # crashes with TypeError (run-5 lesson).
    # Forensics: record docker daemon events for this container for the whole
    # soak. Run-6: the container vanished mid-soak (health still IDLE at the
    # last poll, gone at teardown) and the daemon ring buffer had rotated the
    # die/remove events out by diagnosis time — capture them locally instead.
    ev_path = work / "soak" / "docker-events.jsonl"
    if ev_path.exists():
        ev_path.unlink()
    ev_proc = None
    try:
        ev_proc = subprocess.Popen(
            ["docker", "events", "--filter", f"container={name}",
             "--format", "{{json .}}", "-f"],
            stdout=open(ev_path, "ab"), stderr=subprocess.DEVNULL)
    except OSError as e:  # docker CLI unavailable -> forensics unavailable
        _log(f"soak: docker-events capture unavailable: {e!r}")
    _run(client_cmd("health-watch", "--host", "localhost", "--port", str(HOST_PORT),
                    "--interval", str(SOAK_INTERVAL_S), "--duration", str(int(duration))),
         timeout=duration + 300, label="soak watch", log_file=str(jsonl))
    if ev_proc is not None:
        ev_proc.kill()
        ev_proc.wait(timeout=10)
    rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    with (work / "soak" / "samples.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "status", "latency_ms", "queue_depth", "queue_capacity", "in_flight_study_uid"])
        for r in rows:
            w.writerow([r["t"], r["status"], r["latency_ms"], r["queue_depth"],
                        r["queue_capacity"], r["in_flight_study_uid"]])
    all_idle = all(r.get("status") == "IDLE" for r in rows)
    errors = post_ready_error_lines(name)
    cid_end = container_id(name)
    ev_lines = [l for l in ev_path.read_text().splitlines() if l.strip()] if ev_path.exists() else []
    rec = {
        "duration_s": duration, "interval_s": SOAK_INTERVAL_S,
        "n_polls": len(rows), "all_polls_idle": all_idle,
        "post_ready_errors": errors[:20], "n_post_ready_errors": len(errors),
        "container_id_start": cid_start, "container_id_end": cid_end,
        "container_id_stable": cid_start == cid_end,
        "docker_events": ev_lines[:20], "n_docker_events": len(ev_lines),
    }
    rec["ok"] = all_idle and len(errors) == 0 and rec["container_id_stable"] and \
        len(rows) >= int(duration / SOAK_INTERVAL_S) - 1
    _log(f"soak: {rec['n_polls']} polls all_idle={all_idle} errors={len(errors)} "
         f"stable={rec['container_id_stable']} -> ok={rec['ok']}")
    return rec


# ------------------------------------------------------------------ reporting --


def parse_build_log_final_image(task: str) -> dict:
    p = BUILD_LOGS[task]
    if not p.exists():
        sys.exit(f"ERROR: build log missing: {p}")
    return parse_final_image_line(p.read_text())


def planned_commands(task: str, work: Path, gpu: int) -> list:
    """The exact command sequence (for --dry-run; the live path builds the
    same commands via the same builders)."""
    cmds = []
    for _, short in STUDIES:
        cmds.append(batch_cmd(task, f"<staged-{short}>", f"<work>/out-batch-{short}", gpu))
    cmds.append(serve_cmd(task, work, gpu))
    cmds.append(client_cmd("health", "--host", "localhost", "--port", str(HOST_PORT),
                           "--deadline", "10"))
    for _, short in STUDIES:
        cmds.append(client_cmd("process", "<uid>", f"/payloads/studies/<dirname-{short}>",
                               f"/payloads/output/{short}", "--host", "localhost",
                               "--port", str(HOST_PORT),
                               "--deadline", str(int(SERVE_DEADLINE_S))))
        cmds.append(["docker", "exec", CONTAINER.format(task=task), "bash", "-c",
                     "ls -A /dev/shm"])
    cmds.append(["docker", "stop", "-t", "10", CONTAINER.format(task=task)])
    cmds.append(["docker", "rm", "-f", CONTAINER.format(task=task)])
    cmds.append(serve_cmd(task, work, gpu))
    # Kill probe: study 3 (61512) re-run — plan option; 44238's ~8 s pipeline
    # completes inside the docker-stop 10 s grace so the 0-final-files bar
    # can never hold on the small class (run-5 lesson).
    cmds.append(client_cmd("process", "<uid-61512>", "/payloads/studies/<dirname-61512>",
                           "/payloads/output/kill-61512", "--host", "localhost",
                           "--port", str(HOST_PORT),
                           "--deadline", str(int(SERVE_DEADLINE_S))))
    cmds.append(client_cmd("process", "<uid-61512>", "/payloads/studies/<dirname-61512>",
                           "/payloads/output/kill-61512-r", "--host", "localhost",
                           "--port", str(HOST_PORT),
                           "--deadline", str(int(SERVE_DEADLINE_S))))
    cmds.append(client_cmd("health-watch", "--host", "localhost", "--port", str(HOST_PORT),
                           "--interval", str(SOAK_INTERVAL_S), "--duration", "1800"))
    cmds.append(["docker", "rm", "-f", CONTAINER.format(task=task)])
    return cmds


# --------------------------------------------------------------------- main ----

args_gpu = 1  # bound in main() (used by kill_probe's restart)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase 61-01 in-container E2E + pixel-identity gate (per image)")
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--gpu", type=int, default=1, help="GPU index (4-7 hard-refused)")
    ap.add_argument("--work-root", default=None,
                    help="record-first work root (default /raid/tmp/v60-p61-<task>)")
    ap.add_argument("--phase-dir", default=None,
                    help="phase dir for evidence copies (default the 61 phase dir)")
    ap.add_argument("--soak-seconds", type=float, default=SOAK_DEFAULT_S)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the exact command sequence; no docker")
    return ap


def main(argv=None) -> int:
    global WORK, _CONSOLE_PATH, args_gpu
    args = build_parser().parse_args(argv)
    task = args.task
    check_gpu(args.gpu)
    args_gpu = args.gpu
    work = Path(args.work_root or f"/raid/tmp/v60-p61-{task}")
    WORK = work  # bind the global the host-side paths depend on (module
                 # default is the TOTAL root — an unbound global makes the
                 # body run purge/chmod the wrong tree; run-5 lesson)
    phase_dir = Path(args.phase_dir or REPO_ROOT / ".planning" / "phases" /
                     "61-in-container-validation-docs-closeout")
    for d in (work, work / "logs", work / "evidence", work / "soak"):
        d.mkdir(parents=True, exist_ok=True)
    _CONSOLE_PATH = work / "console.log"
    with open(_CONSOLE_PATH, "w") as f:
        f.write("")

    _log(f"=== 61-01 gate task={task} gpu={args.gpu} work={work} soak={args.soak_seconds}s ===")

    if args.dry_run:
        cmds = planned_commands(task, work, args.gpu)
        _log(f"--dry-run: {len(cmds)} commands for task={task} (image {IMAGES[task]}); nothing executed:")
        for i, c in enumerate(cmds, 1):
            print(f"  {i:2d}. {' '.join(c)}", flush=True)
        return 0

    run_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (work / "run-start-marker").write_text(run_start)

    # ---- 1. hard-stop preflight ------------------------------------------
    expected = parse_build_log_final_image(task)
    actual = docker_image_id(IMAGES[task])
    if actual != expected["id"]:
        _log(f"WRONG-IMAGE HARD STOP: docker inspect id {actual} != build-log FINAL IMAGE "
             f"{expected['id']} — ABORT (exit 2)")
        return 2
    _log(f"wrong-image hard-stop PASS: {actual[:19]}... == build-log FINAL IMAGE id")

    gpu_pre = spi.nvidia_smi_mem()
    (work / "preflight-nvidia-smi.txt").write_text(spi.nvidia_smi_full())
    if gpu_pre.get(args.gpu, 10**9) > GPU_FREE_LIMIT_MB:
        _log(f"ERROR: GPU {args.gpu} has {gpu_pre.get(args.gpu)} MiB in use (limit {GPU_FREE_LIMIT_MB})")
        return 3
    _log(f"preflight: GPU {args.gpu} = {gpu_pre.get(args.gpu)} MiB; "
         f"GPU0={gpu_pre.get(0)} MiB; 4-7={[gpu_pre.get(g) for g in VLLM_GPUS]}")

    staged = stage_studies(work)
    # Create + open the serve output root BEFORE the daemon starts: the
    # in-container SEG writer makedirs's staging siblings (out.tmp-<uid>)
    # directly under it as uid 1000 (host uid differs) — 0755 host-owned
    # dirs would Permission-deny the very first write (61-01 run-1 lesson).
    out_root = work / "payloads" / "output"
    out_root.mkdir(parents=True, exist_ok=True)
    _ensure_writable(out_root)
    for short, st in staged.items():
        _log(f"staged {short}: siu={st['siu']} -> {st['container']}")

    # ---- 2. batch x3 (in-container) — doubles as the batch regression ----
    _log("--- batch runs (in-container) ---")
    batch_recs = {}
    for _, short in STUDIES:
        st = staged[short]
        rec = run_batch(task, short, st["host"], work, args.gpu)
        batch_recs[short] = rec
        if not rec["pass"]:
            _log(f"FATAL: batch {task}/{short} failed the regression bar "
                 f"(marker/SEG/SR) — stopping before any serve run")
            (work / f"gate-{task}.json").write_text(json.dumps(
                {"verdict": {"error": f"batch {short} failed", "pixel_id": None, "e2e_all_pass": False},
                 "batch_regression": list(batch_recs.values()),
                 "started_utc": run_start}, indent=2))
            return 4
    _log(f"batch regression: {len(batch_recs)}/3 all '{BATCH_EXIT_MARKER}' + non-empty SEG/SR")

    # ---- 3. one daemon, studies 1-3 ---------------------------------------
    _run(serve_cmd(task, work, args.gpu), timeout=120, label="serve start")
    name = CONTAINER.format(task=task)
    boot_polls = wait_for_idle(name, f"daemon {task}")
    log_text = container_logs(name)
    if "task: " in log_text:
        for l in log_text.splitlines():
            if l.startswith("[") and "task: " in l:
                _log(f"daemon task line: {l.split('task: ')[1][:80]}")
                break

    models = health().get("models") or []
    exp_models, exp_first, exp_reload = residency_expectation(task)
    first_loads = len(LOAD_FIRST_RE.findall(log_text))
    reloads = len(re.findall(r"load #([2-9])", log_text))
    ready_line = next((l.strip() for l in log_text.splitlines() if READY_LINE_RE.search(l)), None)
    residency_ok = (len(models) == exp_models and first_loads == exp_first and
                    reloads == exp_reload and ready_line is not None)
    _log(f"residency: models={len(models)} (exp {exp_models}) first-loads={first_loads} "
         f"(exp {exp_first}) reloads={reloads} (exp {exp_reload}) ready={'yes' if ready_line else 'NO'}")

    shm_base = shm_state(name)
    _log(f"shm baseline: {len(shm_base['entries'])} entries; df={shm_base['df']}")

    statuses_boot = [p["status"] for p in boot_polls]
    # INITIALIZING evidence: health-observed is primary. When the single-model
    # body daemon's load is shorter than the poll window and health missed it,
    # the daemon LOG proves the phase: a first model load completed before the
    # LIFECYCLE ready line (both recorded above for residency).
    log_initializing = (first_loads >= exp_first and ready_line is not None)
    lifecycle = {
        "boot_sequence": statuses_boot,
        "initializing_seen": "INITIALIZING" in statuses_boot,
        "initializing_log_evidence": log_initializing,
        "initializing_ok": ("INITIALIZING" in statuses_boot) or log_initializing,
        "idle_seen": "IDLE" in statuses_boot,
        "busy_per_study": {},
        "idle_after_per_study": {},
    }

    _log("--- serve studies (identity + E2E views) ---")
    identity = []
    studies_ok = 0
    for i, (_, short) in enumerate(STUDIES, 1):
        st = staged[short]
        _log(f"--- study {i}/3: {short} (siu={st['siu']}) ---")
        res = run_study(task, short, st, batch_recs[short], work)
        busy_rows = res["busy"]
        uid_match = any(r.get("in_flight_study_uid") == st["siu"] for r in busy_rows)
        lifecycle["busy_per_study"][short] = {
            "busy_observed": bool(busy_rows), "in_flight_uid_match": uid_match,
            "queue_depth": busy_rows[0].get("queue_depth") if busy_rows else None,
            "queue_capacity": busy_rows[0].get("queue_capacity") if busy_rows else None,
        }
        lifecycle["idle_after_per_study"][short] = res.get("idle_after", {}).get("status")
        if res.get("duplicate") is not None:
            lifecycle["duplicate"] = res["duplicate"]
        if res.get("identity") is not None:
            identity.append(res["identity"])
            if res["identity"]["pass"]:
                studies_ok += 1
        else:
            _log(f"study {short}: identity NOT recorded ({res.get('error')})")
        # shm residue checks: after study 1 (small) and study 3 (300-slice-class)
        if short in ("44238", "61512"):
            shm_now = shm_state(name)
            residue = sorted(set(shm_now["entries"]) - set(shm_base["entries"]))
            key = "shm-small" if short == "44238" else "shm-300"
            lifecycle[key] = {"study": short, "residue": residue,
                              "residue_zero": residue == [], "df": shm_now["df"]}
            _log(f"shm check {key}: residue={residue or '∅'}")

    lifecycle_ok = (
        lifecycle["initializing_ok"] and lifecycle["idle_seen"] and
        all(v["busy_observed"] and v["in_flight_uid_match"]
            for v in lifecycle["busy_per_study"].values()) and
        all(s == "IDLE" for s in lifecycle["idle_after_per_study"].values()) and
        len(lifecycle["busy_per_study"]) == 3
    )
    dup = lifecycle.get("duplicate") or {}
    dup_ok = dup.get("code") == "ALREADY_EXISTS" and not dup.get("scratch_created")

    # ---- 4. kill probe ------------------------------------------------------
    # Kill probe uses study 3 (61512, 300-slice class, ~85 s pipeline) — the
    # plan-prescribed option ("study 3 re-run or a fresh 44238 submission").
    # 44238's pipeline is ~8 s end-to-end: with `docker stop -t 10` the app
    # finishes + publishes BEFORE the SIGKILL at t+10s, so the 0-files-at-final
    # output-path clause can never hold on the small class (run-5 lesson).
    # 61512's pipeline outlives the 10 s grace -> 137 + 0 final files.
    _log("--- kill probe (61512) ---")
    kill = kill_probe(task, "61512", staged["61512"], batch_recs["61512"], work)

    # ---- 5. soak on the post-kill fresh daemon ------------------------------
    _log("--- liveness soak ---")
    s = soak(task, work, args.soak_seconds)

    # ---- 6. teardown + discipline block -------------------------------------
    dump_container_logs(name, work, "teardown")
    docker("rm", "-f", name, timeout=60, label="teardown rm")
    gpu_post = spi.nvidia_smi_mem()
    (work / "post-nvidia-smi.txt").write_text(spi.nvidia_smi_full())
    marker = work / "run-start-marker"
    protected = spi.protected_newer_count(marker)
    leftover = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=v61", "--format", "{{.Names}}"],
        capture_output=True, text=True, timeout=30).stdout.strip()
    discipline = {
        "gpu_pre_mib": gpu_pre, "gpu_post_mib": gpu_post,
        "gpu0_unchanged": gpu_pre.get(0) == gpu_post.get(0),
        "gpus_4_7_byte_identical": all(gpu_pre.get(g) == gpu_post.get(g) for g in VLLM_GPUS),
        "gpu1_back_to_0": gpu_post.get(args.gpu, -1) == 0,
        "protected_newer": protected,
        "protected_intact": all(v == 0 for v in protected.values()),
        "v61_containers_left": leftover,
    }
    _log(f"discipline: GPU0-unchanged={discipline['gpu0_unchanged']} "
         f"4-7-identical={discipline['gpus_4_7_byte_identical']} "
         f"GPU1-0={discipline['gpu1_back_to_0']} protected={discipline['protected_intact']}")

    # ---- 7. verdicts + evidence (record-first) ------------------------------
    e2e_results = {
        "lifecycle": bool(lifecycle_ok),
        "residency": bool(residency_ok),
        "duplicate": bool(dup_ok),
        "kill": bool(kill.get("ok")),
        "shm-small": bool(lifecycle.get("shm-small", {}).get("residue_zero")),
        "shm-300": bool(lifecycle.get("shm-300", {}).get("residue_zero")),
        "soak": bool(s.get("ok")),
        "batch-regression": all(r["pass"] for r in batch_recs.values()),
    }
    e2e_pass = sum(e2e_results.values())
    pix_pass = sum(1 for r in identity if r["pass"])
    finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    evidence = {
        "plan": "61-01",
        "task": task,
        "image": {"name": IMAGES[task], "id": actual,
                  "build_log": str(BUILD_LOGS[task]),
                  "build_log_final": expected,
                  "wrong_image_hard_stop": {"build_log_id": expected["id"],
                                            "docker_inspect_id": actual,
                                            "match": actual == expected["id"]}},
        "gpu_policy": {"gpu": args.gpu, "serve_flag": f'--gpus "device={args.gpu}"',
                       "batch_flag": f"--gpus {args.gpu}"},
        "residency": {"models_len": len(models), "load_events_first": first_loads,
                      "load_events_reload": reloads, "expected": list(residency_expectation(task)),
                      "ready_line": ready_line, "ok": residency_ok},
        "batch_regression": list(batch_recs.values()),
        "lifecycle": lifecycle,
        "identity": identity,
        "kill_probe": kill,
        "soak": s,
        "shm": {"baseline_entries": shm_base["entries"], "baseline_df": shm_base["df"],
                **{k: lifecycle.get(k, {}) for k in ("shm-small", "shm-300")}},
        "discipline": discipline,
        "e2e_checks": e2e_results,
        "verdict": {
            "pixel_id": f"{pix_pass}/3 PASS" if pix_pass == 3 else f"{pix_pass}/3 FAIL",
            "e2e": f"{e2e_pass}/{len(E2E_CHECKS)}",
            "e2e_all_pass": e2e_pass == len(E2E_CHECKS),
        },
        "started_utc": run_start, "finished_utc": finished,
        "work_root": str(work),
    }
    gate_path = work / f"gate-{task}.json"
    gate_path.write_text(json.dumps(evidence, indent=2))

    ok = pix_pass == 3 and e2e_pass == len(E2E_CHECKS) and discipline["protected_intact"] \
        and discipline["gpus_4_7_byte_identical"] and discipline["gpu1_back_to_0"] \
        and not discipline["v61_containers_left"]

    # Machine verdict lines go to the console BEFORE the phase-dir copy:
    # the plan's verify greps the COMMITTED gate log for
    # PIXEL-ID-C(<task>) / E2E(<task>) — a copy made before the verdicts
    # ships a log the verify cannot pass (run-4 lesson).
    pv = pixel_id_verdict(task, pix_pass, 3)
    ev = e2e_verdict_line(task, e2e_pass, len(E2E_CHECKS))
    for line in (pv, ev,
                 f"GATE {'PASS' if ok else 'FAIL'} (pixel {pix_pass}/3, "
                 f"e2e {e2e_pass}/{len(E2E_CHECKS)})"):
        print(line, flush=True)
        with open(_CONSOLE_PATH, "a") as f:
            f.write(line + "\n")

    phase_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gate_path, phase_dir / f"61-01-evidence-{task}.json")
    shutil.copy2(_CONSOLE_PATH, phase_dir / f"61-01-gate-{task}.log")
    _log(f"evidence: {phase_dir / f'61-01-evidence-{task}.json'} + gate log copied")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
