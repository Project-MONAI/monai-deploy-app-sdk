#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""57-04 SC4 — headless CPU unit suite for the ts-fast serve admission
fallback `uid_matches_on_disk` (my_app.serve_admission).

The verbatim cchmc ingress validation (grpc_ingress_operator._validate)
REJECTS any study whose on-disk StudyID != requested uid. That is a fatal
rule for the ts-fast gate corpus: PITFALL #2 (v6.0 research) — the tcia-dcm
census is 359/359 studies with StudyID='' and only StudyInstanceUID set, so
verbatim cchmc admission rejects 100% of gate studies.

The ts-fast rule (this module): accept iff the requested uid matches a
NON-EMPTY on-disk StudyID OR a non-empty StudyInstanceUID. StudyID has
precedence (a study with a real StudyID is matched there); the matched
field is RETURNED so the Phase-58 ingress can log which one matched
(ROADMAP SC4). An empty on-disk field can never match: '' is not equal to
any non-empty uid (empty==empty is not a match).

CPU-only, no GPU, no models. pydicom in-memory Datasets + one real
write/read-back via `pydicom.dcmread(path, stop_before_pixels=True)` —
exactly the read path the Phase-58 ingress will use (the ingress keeps
owning the dcmread; this function is pure over the Dataset).

Proves:
  1. admit.studyid_empty_siu_match    — THE tcia case: StudyID='' +
                                        StudyInstanceUID match
  2. admit.studyid_nonempty_match     — normal StudyID match (precedence)
  3. reject.no_match                  — neither field matches
  4. reject.empty_fields_never_match  — ''/'' never matches any uid
  5. match.strip_whitespace           — both fields matched after strip()
  6. file.readback_via_dcmread        — real minimal file, ingress read path

Run:
    cd examples/apps/totalsegmentator-fast && /tmp/monai-env/.venv/bin/python scripts/test_serve_admission.py

Machine-parseable lines:
    ADMISSION: <name> — PASS/FAIL
    ADMISSION: ALL CHECKS PASS — VERDICT: SAFE
Exit 0 iff every check passes; exit 1 on any failure; exit 2 on 120 s watchdog.
"""

import os
import sys
import tempfile
import threading
import time

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback

try:
    from my_app.serve_admission import uid_matches_on_disk  # noqa: E402
except ImportError:  # flat fallback, mirrors app.py import idiom
    from serve_admission import uid_matches_on_disk  # noqa: E402

HARD_WATCHDOG_S = 120.0
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond)})
    print(f"ADMISSION: {name} — {'PASS' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (120 s hard limit)", flush=True)
    print("ADMISSION: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


def ds(study_id, siu):
    import pydicom
    d = pydicom.Dataset()
    d.StudyID = study_id
    d.StudyInstanceUID = siu
    return d


def main():
    threading.Thread(target=watchdog, daemon=True).start()

    try:
        # ---- 1. THE tcia case: StudyID empty, StudyInstanceUID matches -----
        got = uid_matches_on_disk("1.2.840.113619.2.55.3",
                                  ds("", "1.2.840.113619.2.55.3"))
        check("admit.studyid_empty_siu_match", got == (True, "StudyInstanceUID"),
              f"got={got!r}")

        # ---- 2. StudyID non-empty match (precedence over SIU) --------------
        got = uid_matches_on_disk("1.2.3", ds("1.2.3", "9.9.9"))
        check("admit.studyid_nonempty_match", got == (True, "StudyID"),
              f"got={got!r}")

        # ---- 3. no field matches --------------------------------------------
        got = uid_matches_on_disk("1.2.3", ds("9.9.9", "1.2.8"))
        check("reject.no_match", got == (False, None), f"got={got!r}")

        # ---- 4. empty fields NEVER match (empty==empty is not a match) -----
        got = uid_matches_on_disk("anything", ds("", ""))
        check("reject.empty_fields_never_match", got == (False, None),
              f"got={got!r}")

        # ---- 5. whitespace stripping on both fields -------------------------
        got_sid = uid_matches_on_disk("1.2.3", ds(" 1.2.3 ", ""))
        got_siu = uid_matches_on_disk("1.2.8", ds("", " 1.2.8 "))
        check("match.strip_whitespace",
              got_sid == (True, "StudyID") and got_siu == (True, "StudyInstanceUID"),
              f"sid={got_sid!r} siu={got_siu!r}")

        # ---- 6. real file, ingress read path (dcmread stop_before_pixels) ---
        import pydicom
        with tempfile.TemporaryDirectory(prefix="adm_dcm_") as td:
            p = os.path.join(td, "im1.dcm")
            d = ds("", "1.2.355")
            d.file_meta = pydicom.Dataset()
            d.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
            d.file_meta.MediaStorageSOPInstanceUID = "1.2.355.1"
            d.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            d.save_as(p, write_like_original=False)
            rb = pydicom.dcmread(p, stop_before_pixels=True)
            got = uid_matches_on_disk("1.2.355", rb)
        check("file.readback_via_dcmread", got == (True, "StudyInstanceUID"),
              f"got={got!r}")
    except Exception as exc:
        check("unhandled_exception", False, f"{type(exc).__name__}: {exc}")

    all_pass = all(r["pass"] for r in RESULTS)
    if all_pass:
        print("ADMISSION: ALL CHECKS PASS — VERDICT: SAFE", flush=True)
        os._exit(0)
    else:
        failed = [r["name"] for r in RESULTS if not r["pass"]]
        print(f"ADMISSION: {len(failed)} CHECK(S) FAILED: {failed}", flush=True)
        print("ADMISSION: VERDICT: UNSAFE", flush=True)
        os._exit(1)


if __name__ == "__main__":
    main()
