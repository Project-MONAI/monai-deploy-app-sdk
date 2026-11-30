#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
#
"""ENT-01 (57-03) — RMM-first import-order pin for the serve path.

Proves, in FRESH subprocesses (import order only makes sense per process),
that ``import serve_daemon`` first-sees ``rmm`` before ``holoscan``
(gpu_bootstrap must stay the first ML import of the app chain). A second
subprocess is the NEGATIVE CONTROL: ``import holoscan`` before ``import rmm``
must raise the documented hazard ImportError (``undefined symbol:
__cxa_call_terminate``). If the control ever passes, the positive test is
vacuous — the test fails loudly instead of passing silently.

No GPU compute (imports only). The import chain itself, however, executes
``gpu_bootstrap``'s module-level ``rmm.reinitialize`` (4 GiB pool, freed on
process exit), so a CUDA device MUST be visible — an empty
CUDA_VISIBLE_DEVICES crashes rmm at reinitialize (verified 2026-09-11).
The test therefore auto-selects the least-loaded free GPU from 0-1
(ts-fast house rule: GPUs 0-1 only; GPUs 4-7 run a vLLM service and are
NEVER touched).

Machine lines + VERDICT + os._exit (house test convention).

Run: cd examples/apps/totalsegmentator-fast && /tmp/monai-env/.venv/bin/python scripts/test_import_order.py
"""

import os
import subprocess
import sys

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
VENV_PY = "/tmp/monai-env/.venv/bin/python"

# Positive: import the serve entry exactly as `python -m my_app serve`
# resolves it (package-style: my_app.serve_daemon); an audit hook records
# FIRST-seen top-level modules; rmm must precede holoscan.
HOOK_OK = (
    "import sys\n"
    "seen = []\n"
    "def _h(ev, arg):\n"
    "    if ev == 'import':\n"
    "        t = arg[0].split('.')[0]\n"
    "        if t in ('rmm', 'holoscan') and t not in seen:\n"
    "            seen.append(t)\n"
    "sys.addaudithook(_h)\n"
    "import my_app.serve_daemon\n"
    "assert seen and 'holoscan' in seen, 'import chain incomplete: %r' % (seen,)\n"
    "assert seen[0] == 'rmm', 'RMM-first violated: %r' % (seen,)\n"
    "print('IMPORT_ORDER_OK first=%s seen=%s' % (seen[0], seen))\n"
)

# Negative control (test sensitivity): holoscan BEFORE rmm must raise the
# known hazard ImportError — if this passes, the positive test is vacuous.
HOOK_BAD = (
    "import sys\n"
    "import holoscan\n"
    "import rmm\n"
    "print('NO_HAZARD (unexpected)')\n"
)


def pick_free_gpu():
    """Least-used free GPU among 0-1 (ts-fast house rule; 4-7 are vLLM, never touched)."""
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        ).stdout
        best, best_used = 1, None
        for line in out.splitlines():
            idx_s, used_s = [s.strip() for s in line.split(",")]
            idx = int(idx_s)
            if idx not in (0, 1):
                continue
            if best_used is None or int(used_s) < best_used:
                best, best_used = idx, int(used_s)
        return best
    except Exception:
        return 1


def run_case(code, gpu, timeout):
    """Run snippet in a fresh subprocess; return (rc, stdout, stderr)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = APP_DIR
    # Import chain allocates a 4 GiB RMM pool (gpu_bootstrap) — needs a
    # visible device. No inference is run; pool frees on process exit.
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    p = subprocess.run(
        [VENV_PY, "-c", code],
        capture_output=True, text=True, cwd=APP_DIR, env=env, timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


def main():
    gpu = pick_free_gpu()
    print(f"IMPORT-ORDER: using CUDA_VISIBLE_DEVICES={gpu} "
          f"(import chain allocates 4 GiB RMM pool; no compute)")

    ok_all = True

    # Case 1: positive — rmm before holoscan in the serve_daemon chain.
    try:
        rc, out, err = run_case(HOOK_OK, gpu, timeout=600)
    except subprocess.TimeoutExpired:
        rc, out, err = -1, "", "TIMEOUT (600s)"
    pos_ok = rc == 0 and "IMPORT_ORDER_OK first=rmm" in out
    print(f"IMPORT-ORDER: serve_path_rmm_first — "
          f"{'ok' if pos_ok else 'FAIL'} (rc={rc})")
    marker_lines = [l for l in out.strip().splitlines() if "IMPORT_ORDER" in l]
    if marker_lines:
        print("  stdout: " + " | ".join(marker_lines))
    if not pos_ok:
        err_lines = err.strip().splitlines()
        if err_lines:
            print("  stderr tail: " + err_lines[-1])
        else:
            print("  stderr: (empty)")
    ok_all = ok_all and pos_ok

    # Case 2: negative control — the documented hazard must still fire.
    try:
        rc2, out2, err2 = run_case(HOOK_BAD, gpu, timeout=300)
    except subprocess.TimeoutExpired:
        rc2, out2, err2 = -1, "", "TIMEOUT (300s)"
    neg_ok = (rc2 != 0
              and "undefined symbol" in err2
              and "NO_HAZARD" not in out2)
    print(f"IMPORT-ORDER: negative_control_hazard_raises — "
          f"{'ok' if neg_ok else 'FAIL'} (rc={rc2})")
    sym_line = next((l for l in err2.splitlines() if "undefined symbol" in l), None)
    if sym_line:
        print("  hazard: " + sym_line.strip())
    if not neg_ok:
        print(f"  (rc={rc2}; undefined_symbol_in_stderr={'undefined symbol' in err2}; "
              f"no_hazard_printed={'NO_HAZARD' in out2})")
        if rc2 != 0 and "undefined symbol" not in err2:
            print("  NOTE: hazard shape changed — re-derive assertion from observed "
                  "stderr (deviation to record). stderr tail:")
            for l in err2.strip().splitlines()[-5:]:
                print("    " + l)
    ok_all = ok_all and neg_ok

    if ok_all:
        print("IMPORT-ORDER: RMM-FIRST PRESERVED — VERDICT: SAFE")
        sys.stdout.flush()
        os._exit(0)
    print("IMPORT-ORDER: RMM-FIRST NOT PRESERVED — VERDICT: FAIL")
    sys.stdout.flush()
    os._exit(1)


if __name__ == "__main__":
    main()
