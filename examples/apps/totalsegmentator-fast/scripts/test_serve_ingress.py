#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""58-02 Task 3 — headless CPU unit suite for ts-fast GrpcIngressOperator (DAG-02).

Exercises the ts-fast port of the cchmc in-graph gRPC ingress operator.
The servicer methods are driven DIRECTLY (no client connect) against a
BareIngress stand-in that reuses the REAL unbound ``_validate`` — the
operator's C++ constructor (Fragment/graph, gRPC bind, admitter thread)
is the compose-time concern of Phase 59 and is not needed to prove the
admission/reject/typed-error contract.

Cases:
  I1 admit tcia          — on-disk StudyID='' + StudyInstanceUID=<uid> is
                           ACCEPTED (Phase-57 uid_matches_on_disk fallback)
                           and the matched field is LOGGED.
  I2 admit studyid       — non-empty on-disk StudyID=<uid> accepted via
                           StudyID (precedence path logged).
  I3 reject mismatch     — uid matches neither field -> INVALID_ARGUMENT
                           with the mismatch detail.
  I4 reject traversal    — input_path OR output_path escaping
                           MAP_PAYLOADS_ROOT -> INVALID_ARGUMENT.
  I5 in-flight guard     — second ProcessStudy(same uid) while the first is
                           queued/timed-out -> ALREADY_EXISTS.
  I6 budget reject       — headroom-tiny / huge plan estimate ->
                           RESOURCE_EXHAUSTED and the reject-after-create
                           scratch dir is PURGED.
  I7 D-57-2 model_parts  — HOLOSCAN_MODEL_PARTS set under serve -> loud
                           unsupported warning at construction (helper is
                           called from __init__, proven by source check);
                           daemon proceeds (no raise); env unset -> silent.

Acceptance (I1/I2) is observed as: validation passes, the per-study scratch
dir is created, the uid is enqueued/pending, and the RPC then times out
DEADLINE_EXCEEDED (MAP_GRPC_STUDY_TIMEOUT=0.2 — no graph is attached, so
nothing will ever finalize; the timeout path keeps the uid pending, which
is exactly the drain-window behavior under test for I5).

CPU-only: no gRPC client/server traffic (the C++ operator is never
constructed; the servicer is pure Python + pydicom + mem_budget arithmetic).
pynvml (NVML, no CUDA context) is exercised for the I6 free-VRAM probe —
this host has GPUs 0-1; I6 fails loudly if NVML is unavailable rather than
silently skipping (the machine contract of this suite is GPU-present).

House gate conventions: machine lines
    SERVE-INGRESS: <name> — PASS/FAIL
    SERVE-INGRESS: ALL CHECKS PASS — VERDICT: SAFE
flush=True, exit 0 all-pass / 1 failure / 2 watchdog (120 s).
"""

import logging
import os
import py_compile
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import queue as pyqueue

# Per-study RPC timeout: small so accepted studies (no graph attached)
# time out quickly into the drain window instead of blocking 900 s.
os.environ["MAP_GRPC_STUDY_TIMEOUT"] = "0.2"

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback
_PROTO_DIR = os.path.join(APP_DIR, "my_app", "proto")
if _PROTO_DIR not in sys.path:
    sys.path.insert(0, _PROTO_DIR)

HARD_WATCHDOG_S = 120.0
RESULTS = []
BASE = Path("/raid/tmp/v60-p58-02/ingress")
SCRATCH_ROOT = BASE / "scratch"
PAYLOADS_ROOT = BASE / "payloads"


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond)})
    print(f"SERVE-INGRESS: {name} — {'PASS' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    print("SERVE-INGRESS: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def lines(self):
        return [r.getMessage() for r in self.records]


class FakeGrpcContext:
    """Mimics grpcio 1.83.1: abort() stores the typed code/details, then
    raises a BARE Exception (which the servicer must not re-wrap)."""

    def __init__(self):
        self.aborted: Optional[Tuple[object, str]] = None

    def abort(self, code, details):
        self.aborted = (code, details)
        raise Exception()


def write_study(dirpath: Path, study_id: str, siu: str) -> Path:
    """One minimal real .dcm (header-only) — the ingress reads with
    dcmread(stop_before_pixels=True), exactly as in production."""
    import pydicom

    dirpath.mkdir(parents=True, exist_ok=True)
    d = pydicom.Dataset()
    d.StudyInstanceUID = siu
    if study_id:
        d.StudyID = study_id
    else:
        d.StudyID = ""  # tcia corpus: 359/359 studies carry StudyID=''
    d.PatientID = "PT-1"
    d.SOPInstanceUID = "1.2.3.99"
    d.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    d.Modality = "CT"
    d.file_meta = pydicom.Dataset()
    d.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    d.file_meta.MediaStorageSOPInstanceUID = "1.2.3.99"
    d.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    p = dirpath / "im1.dcm"
    d.save_as(str(p), write_like_original=False)
    return dirpath  # the INPUT PATH is the study dir (the dcm lives inside it)


def main():
    threading.Thread(target=watchdog, daemon=True).start()

    if BASE.exists():
        shutil.rmtree(BASE, ignore_errors=True)
    SCRATCH_ROOT.mkdir(parents=True)
    PAYLOADS_ROOT.mkdir(parents=True)
    os.environ["MAP_SCRATCH_ROOT"] = str(SCRATCH_ROOT)
    os.environ["MAP_PAYLOADS_ROOT"] = str(PAYLOADS_ROOT)
    os.environ.pop("MAP_GRPC_FAULT_INJECT", None)

    # Static checks first (module may not exist in RED state).
    mod_path = Path(APP_DIR) / "my_app" / "operators" / "grpc_ingress_operator.py"
    src = mod_path.read_text() if mod_path.exists() else ""
    comp_ok = False
    if src:
        try:
            py_compile.compile(str(mod_path), doraise=True)
            comp_ok = True
        except Exception:
            comp_ok = False
    check("static.compiles", comp_ok)
    check("static.uses_serve_admission", "uid_matches_on_disk" in src,
          "_validate must call serve_admission.uid_matches_on_disk")
    # 59-04 upgrade of the former "no_cchmc_budget" guard (which asserted the
    # ingress had NO shape-aware estimator — true pre-59-04; superseded): the
    # shape-aware path MUST call ts-fast's OWN my_app.study_vram, the flat
    # mem_budget fallback must stay, and no import line may reference cchmc.
    import_lines = [l for l in src.splitlines() if l.strip().startswith(("import ", "from "))]
    check("static.uses_ts_fast_study_vram",
          "estimate_study_peak_mib" in src and "check_study_budget" in src
          and "compute_memory_budget" in src
          and "cchmc.study_vram" not in src
          and not any("cchmc" in l for l in import_lines),
          "59-04: shape-aware path uses ts-fast's own study_vram; flat fallback preserved; no cchmc import")
    check("static.d57_2_warning", "HOLOSCAN_MODEL_PARTS" in src and "D-57-2" in src)

    if not mod_path.exists():
        check("import.my_app.operators.grpc_ingress_operator", False,
              "module missing (RED state)")
        print("SERVE-INGRESS: VERDICT: UNSAFE", flush=True)
        os._exit(1)

    import grpc
    import map_service_pb2 as map_service_pb2
    from my_app.operators.grpc_ingress_operator import (
        _MapServiceServicer,
        _check_model_parts_env,
        GrpcIngressOperator,
    )
    from my_app.serve_state import STATE

    # Fresh process: STATE starts INITIALIZING; ProcessStudy fail-fasts
    # while initializing. In production _compose_serve flips it to IDLE.
    STATE.mark_ready()

    class BareIngress:
        """Stand-in carrying only the attributes the servicer touches;
        _validate is the REAL unbound method, so admission logic under test
        is production code, not a copy."""

        _validate = GrpcIngressOperator._validate

        def __init__(self, budget_cfgs=None, budget_headroom_mib=None, budget_part_plans=None):
            self._logger = logging.getLogger("test.ingress")
            self._logger.setLevel(logging.DEBUG)
            self.payloads_root = PAYLOADS_ROOT
            self._lock = threading.Lock()
            self._pending_uids = set()
            self._entries: Dict[str, Any] = {}
            self.queue: "pyqueue.Queue" = pyqueue.Queue(maxsize=4)
            self.budget_cfgs = budget_cfgs
            self.budget_model_path = None
            self.budget_run_list = None
            self.budget_part_plans = budget_part_plans  # 59-04: None -> shape path inert (flat fallback)
            self.budget_headroom_mib = budget_headroom_mib
            self._shape_budget_inactive_logged = False

        def add_entry(self, uid, entry):
            self._entries[uid] = entry
            self._pending_uids.add(uid)

        def release_uid(self, uid):
            self._entries.pop(uid, None)
            self._pending_uids.discard(uid)

    cap = LogCapture()
    logging.getLogger("test.ingress").addHandler(cap)

    def req(study_uid, input_path, output_path):
        return map_service_pb2.StudyRequest(
            study_uid=study_uid,
            input_path=str(input_path),
            output_path=str(output_path),
        )

    def call(svc, r):
        ctx = FakeGrpcContext()
        try:
            svc.ProcessStudy(r, ctx)
        except Exception:
            pass  # abort raises a bare Exception by grpcio design
        return ctx

    # I5's first (accepted, queued) study — background thread.
    i5_uid = "1.2.3.i5"
    i5_dir = write_study(PAYLOADS_ROOT / "studies" / i5_uid, "", i5_uid)

    # ---------------- I1: tcia admission (StudyID='' + SIU) ----------------
    i1_uid = "1.2.840.113619.2.55.1"
    i1_dir = write_study(PAYLOADS_ROOT / "studies" / "i1", "", i1_uid)
    bi1 = BareIngress()
    svc1 = _MapServiceServicer(bi1)
    cap.records.clear()
    c1 = call(svc1, req(i1_uid, i1_dir, PAYLOADS_ROOT / "out" / i1_uid))
    i1_accepted = c1.aborted is not None and c1.aborted[0] == grpc.StatusCode.DEADLINE_EXCEEDED
    i1_scratch = (SCRATCH_ROOT / f"study_{i1_uid}").is_dir()
    i1_pending = i1_uid in bi1._pending_uids
    i1_logged = any("matched via StudyInstanceUID" in ln for ln in cap.lines())
    check("I1.admit_tcia_siu",
          i1_accepted and i1_scratch and i1_pending and i1_logged,
          f"aborted={c1.aborted} scratch={i1_scratch} pending={i1_pending} logged={i1_logged}")
    bi1.release_uid(i1_uid)

    # ---------------- I2: StudyID admission (precedence) -------------------
    i2_uid = "1.2.3.i2"
    i2_dir = write_study(PAYLOADS_ROOT / "studies" / "i2", i2_uid, "9.9.9.other")
    bi2 = BareIngress()
    svc2 = _MapServiceServicer(bi2)
    cap.records.clear()
    c2 = call(svc2, req(i2_uid, i2_dir, PAYLOADS_ROOT / "out" / i2_uid))
    i2_accepted = c2.aborted is not None and c2.aborted[0] == grpc.StatusCode.DEADLINE_EXCEEDED
    i2_logged = any("matched via StudyID" in ln for ln in cap.lines())
    check("I2.admit_studyid", i2_accepted and i2_logged,
          f"aborted={c2.aborted} logged={i2_logged}")
    bi2.release_uid(i2_uid)

    # ---------------- I3: uid matches neither field ------------------------
    bi3 = BareIngress()
    svc3 = _MapServiceServicer(bi3)
    c3 = call(svc3, req("9.8.7.nobody", i1_dir, PAYLOADS_ROOT / "out" / "x"))
    i3 = (c3.aborted is not None
          and c3.aborted[0] == grpc.StatusCode.INVALID_ARGUMENT
          and "mismatch" in c3.aborted[1])
    check("I3.reject_mismatch", i3, f"aborted={c3.aborted}")

    # ---------------- I4: path traversal (both sides) ----------------------
    outside_in = PAYLOADS_ROOT.parent / "outside"
    outside_in.mkdir(parents=True, exist_ok=True)
    bi4 = BareIngress()
    svc4 = _MapServiceServicer(bi4)
    c4a = call(svc4, req(i1_uid, outside_in, PAYLOADS_ROOT / "out" / "a"))
    c4b = call(svc4, req(i1_uid, i1_dir, PAYLOADS_ROOT.parent / "outside_out"))
    i4 = (c4a.aborted is not None and c4a.aborted[0] == grpc.StatusCode.INVALID_ARGUMENT
          and c4b.aborted is not None and c4b.aborted[0] == grpc.StatusCode.INVALID_ARGUMENT)
    check("I4.reject_traversal", i4,
          f"in={c4a.aborted} out={c4b.aborted}")

    # ---------------- I5: in-flight/queued guard ---------------------------
    bi5 = BareIngress()
    svc5 = _MapServiceServicer(bi5)
    first = FakeGrpcContext()

    def first_call():
        try:
            svc5.ProcessStudy(req(i5_uid, i5_dir, PAYLOADS_ROOT / "out" / i5_uid), first)
        except Exception:
            pass

    t = threading.Thread(target=first_call)
    t.start()
    time.sleep(0.1)  # first call has validated + enqueued; uid pending
    c5 = call(svc5, req(i5_uid, i5_dir, PAYLOADS_ROOT / "out" / i5_uid))
    t.join(timeout=5)
    i5 = (c5.aborted is not None
          and c5.aborted[0] == grpc.StatusCode.ALREADY_EXISTS
          and i5_uid in bi5._pending_uids)
    check("I5.inflight_guard", i5, f"aborted={c5.aborted}")
    bi5.release_uid(i5_uid)

    # ---------------- I6: budget reject + scratch purge --------------------
    try:
        import pynvml
        pynvml.nvmlInit()
        nvml_ok = True
    except Exception as exc:  # noqa: BLE001
        nvml_ok = False
        print(f"SERVE-INGRESS: nvml unavailable: {exc}", flush=True)
    check("I6.precondition_nvml", nvml_ok, "I6 requires the free-VRAM probe (NVML)")
    if nvml_ok:
        i6_uid = "1.2.3.i6"
        # Deliberately absurd plan: (6.4e10 + 117*1.5625e10 + 117*6.4e10) * 4B
        # * 1.15 ~= 5.3e14 bytes — exceeds any 40 GB card's free VRAM.
        huge_cfg = [{
            "config_name": "3d_fullres",
            "num_input_channels": 1,
            "num_segmentation_heads": 117,
            "preprocessed_shape": (1, 4000, 4000, 4000),
            "cropped_shape": (1, 2500, 2500, 2500),
        }]
        bi6 = BareIngress(budget_cfgs=huge_cfg, budget_headroom_mib=0)
        svc6 = _MapServiceServicer(bi6)
        # _reject_budget logs on the SERVICER logger (verbatim cchmc port) —
        # capture it alongside the ingress logger.
        cap6 = LogCapture()
        svc6._logger.setLevel(logging.DEBUG)
        svc6._logger.addHandler(cap6)
        i6_dir = write_study(PAYLOADS_ROOT / "studies" / i6_uid, "", i6_uid)
        cap.records.clear()
        c6 = call(svc6, req(i6_uid, i6_dir, PAYLOADS_ROOT / "out" / i6_uid))
        i6_reject = (c6.aborted is not None
                     and c6.aborted[0] == grpc.StatusCode.RESOURCE_EXHAUSTED
                     and "budget" in c6.aborted[1].lower())
        i6_purged = not (SCRATCH_ROOT / f"study_{i6_uid}").exists()
        i6_not_pending = i6_uid not in bi6._pending_uids
        i6_logged = any("budget_check REJECT" in ln for ln in cap.lines() + cap6.lines())
        check("I6.budget_reject_purge",
              i6_reject and i6_purged and i6_not_pending and i6_logged,
              f"aborted={c6.aborted} purged={i6_purged} pending={not i6_not_pending}")
    else:
        check("I6.budget_reject_purge", False, "skipped — NVML unavailable")

    # ---------------- I7: D-57-2 HOLOSCAN_MODEL_PARTS loud log -------------
    i7logger = logging.getLogger("test.d572")
    i7cap = LogCapture()
    i7logger.addHandler(i7cap)
    os.environ["HOLOSCAN_MODEL_PARTS"] = "organs,vertebrae"
    try:
        _check_model_parts_env(i7logger)  # must NOT raise (proceed, not crash)
        i7_warn = any("unsupported under serve" in ln and "D-57-2" in ln
                      for ln in i7cap.lines())
    finally:
        del os.environ["HOLOSCAN_MODEL_PARTS"]
    os.environ["HOLOSCAN_MODEL_PARTS"] = ""  # empty counts as unset? no — set-but-empty; spec: 'is set'
    i7cap.records.clear()
    _check_model_parts_env(i7logger)
    i7_silent = len(i7cap.lines()) == 0
    del os.environ["HOLOSCAN_MODEL_PARTS"]
    i7_wired = "_check_model_parts_env(self._logger)" in src
    check("I7.d57_2_model_parts", i7_warn and i7_silent and i7_wired,
          f"warn={i7_warn} silent={i7_silent} wired_in_init={i7_wired}")

    # cleanup residual accepted-study scratch dirs (drain-window residue)
    for leftover in SCRATCH_ROOT.glob("study_*"):
        shutil.rmtree(leftover, ignore_errors=True)

    all_pass = all(r["pass"] for r in RESULTS)
    if all_pass:
        print("SERVE-INGRESS: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
        os._exit(0)
    failed = [r["name"] for r in RESULTS if not r["pass"]]
    print(f"SERVE-INGRESS: {len(failed)} CHECK(S) FAILED: {failed}", flush=True)
    print("SERVE-INGRESS: VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        check("unhandled_exception", False, f"{type(exc).__name__}: {exc}")
        print("SERVE-INGRESS: VERDICT: UNSAFE", flush=True)
        os._exit(1)
