#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""57-03 ENT-01 — adversarial-arg router test battery (totalsegmentator-fast).

CPU-only, no GPU, no models. Proves the dual-mode argv router (my_app/__main__.py)
handles every edge case correctly:

  Unit: route() and main() called directly (no subprocess).
  Subprocess: end-to-end `python -m my_app ...` with exact exit codes + stderr.

The heavy `--bogus` subprocess case imports the full batch app (rmm module-level
reinitialize) and therefore needs a CUDA device visible — subprocesses run with
CUDA_VISIBLE_DEVICES=<least-loaded of GPUs 0-1> (ts-fast house rule; GPUs 4-7
are vLLM, never touched). Import-only; no inference, no models.

Run:
    cd examples/apps/totalsegmentator-fast
    /tmp/monai-env/.venv/bin/python scripts/test_main_router.py

Machine-parseable lines:
    MAIN-ROUTER: <name> — <detail>
    MAIN-ROUTER: ALL ROUTING CASES PASS — VERDICT: SAFE
Exit 0 iff every case passes; exit 1 on any failure; exit 2 on 600 s watchdog.
"""

import contextlib
import importlib.util
import io
import logging
import os
import subprocess
import sys
import threading
import time

logging.disable(logging.INFO)  # keep machine lines clean

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, APP_DIR)  # package-style: my_app.*
sys.path.insert(0, os.path.join(APP_DIR, "my_app"))  # flat fallback

VENV_PY = "/tmp/monai-env/.venv/bin/python"
HARD_WATCHDOG_S = 600.0  # case 14 imports full batch app (~1-2 min)

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"name": name, "pass": bool(cond), "detail": detail})
    print(f"MAIN-ROUTER: {name} — {'PASS' if cond else 'FAIL'} {detail}", flush=True)
    return bool(cond)


def watchdog():
    time.sleep(HARD_WATCHDOG_S)
    print("WATCHDOG-TRIPPED (600 s hard limit)", flush=True)
    print("MAIN-ROUTER: VERDICT: UNDECIDED — watchdog", flush=True)
    os._exit(2)


def pick_least_loaded_gpu() -> str:
    """Least-loaded of GPUs 0-1 (ts-fast house rule: GPUs 0-1 only, never 4-7).

    nvidia-smi query at test start; import-only workloads (rmm reinitialize).
    Falls back to GPU 1 if the query fails (1 was the 0-MiB device in this phase).
    """
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        best_idx, best_mem = None, None
        for line in proc.stdout.splitlines():
            idx_s, mem_s = line.strip().split(",")
            idx, mem = int(idx_s), int(mem_s.strip())
            if idx in (0, 1) and (best_mem is None or mem < best_mem):
                best_idx, best_mem = idx, mem
        if best_idx is not None:
            return str(best_idx)
    except Exception:
        pass
    return "1"


def load_router_module():
    """Load my_app/__main__.py as a standalone module (ts_fast_main)."""
    spec = importlib.util.spec_from_file_location(
        "ts_fast_main", os.path.join(APP_DIR, "my_app", "__main__.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_subprocess(argv, timeout=300, cuda_dev=None):
    """Run `python -m my_app <argv>` from APP_DIR with PYTHONPATH + CUDA set."""
    env = os.environ.copy()
    env["PYTHONPATH"] = APP_DIR
    if cuda_dev is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_dev
    cmd = [VENV_PY, "-m", "my_app"] + argv
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=APP_DIR,
            env=env,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    m = load_router_module()
    cuda_dev = pick_least_loaded_gpu()

    # ---- Unit: route() -------------------------------------------------------
    check("route.empty_argv_batch", m.route([]) == "batch", "route([]) == 'batch'")
    check("route.serve_exact", m.route(["serve"]) == "serve", "route(['serve']) == 'serve'")

    try:
        m.route(["serve", "-i", "/x"])
        check("route.serve_with_conflicting_i_raises", False, "no exception raised")
    except m.RouterError as e:
        check(
            "route.serve_with_conflicting_i_raises",
            "'serve' takes no arguments" in str(e),
            f"msg={str(e)[:80]}",
        )

    try:
        m.route(["serve", "extra"])
        check("route.serve_with_extra_positional_raises", False, "no exception raised")
    except m.RouterError as e:
        check(
            "route.serve_with_extra_positional_raises",
            "'serve' takes no arguments" in str(e),
            f"msg={str(e)[:80]}",
        )

    check(
        "route.batch_flags",
        m.route(["-i", "/in", "-o", "/out"]) == "batch",
        "route(['-i','/in','-o','/out']) == 'batch'",
    )
    check(
        "route.unknown_dash_flag_batch",
        m.route(["--bogus"]) == "batch",
        "route(['--bogus']) == 'batch' (SDK parser owns dashed args)",
    )
    check(
        "route.path_containing_serve_substring_batch",
        m.route(["-i", "/data/servedir/airway", "-o", "/out"]) == "batch",
        "Pitfall 9: path with 'serve' substring routes to batch",
    )

    try:
        # Adversarial: a bare positional PATH that CONTAINS 'serve' — a bare
        # positional is never the exact token 'serve', so this MUST raise.
        m.route(["/data/studies/serve_x"])
        check("route.bare_unknown_positional_raises", False, "no exception raised")
    except m.RouterError as e:
        check(
            "route.bare_unknown_positional_raises",
            "unrecognized argument '/data/studies/serve_x'" in str(e),
            f"msg={str(e)[:80]}",
        )

    try:
        m.route(["SERVE"])
        check("route.uppercase_serve_raises", False, "no exception raised")
    except m.RouterError as e:
        check(
            "route.uppercase_serve_raises",
            True,
            "case-sensitive: 'SERVE' != 'serve' -> RouterError",
        )

    # ---- Unit: main() ---------------------------------------------------------
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        rc = m.main(["serve", "-i", "/x"])
    err = buf.getvalue()
    check(
        "main.serve_extra_exit_2",
        rc == 2 and "'serve' takes no arguments" in err and "usage: python -m my_app serve" in err,
        f"rc={rc}",
    )

    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        rc = m.main(["serves"])
    err = buf.getvalue()
    check(
        "main.unknown_arg_exit_2",
        rc == 2 and "unrecognized argument 'serves'" in err,
        f"rc={rc}",
    )

    # ---- Subprocess end-to-end ------------------------------------------------
    rc, out, err = run_subprocess(["serves"])
    check(
        "subproc.unknown_positional_exit_2",
        rc == 2 and "unrecognized argument 'serves'" in err,
        f"rc={rc}",
    )

    rc, out, err = run_subprocess(["serve", "-i", "/tmp/x"])
    check(
        "subproc.serve_with_args_exit_2",
        rc == 2 and "'serve' takes no arguments" in err,
        f"rc={rc}",
    )

    # Adversarial: subprocess form of the serve-containing path — exit 2,
    # named in stderr, NOT misrouted to the daemon.
    rc, out, err = run_subprocess(["/data/studies/serve_x"])
    check(
        "subproc.serve_path_positional_exit_2",
        rc == 2 and "unrecognized argument '/data/studies/serve_x'" in err,
        f"rc={rc}",
    )

    # Case 14: dashed unknown flag delegates to SDK batch parser (heavy import).
    rc, out, err = run_subprocess(["--bogus"], timeout=300, cuda_dev=cuda_dev)
    combined = out + err
    not_serve = (
        "serve_daemon: starting persistent gRPC daemon" not in combined
        and "route_serve" not in combined
    )
    check(
        "subproc.bogus_flag_not_misrouted",
        rc != 0 and not_serve,
        f"rc={rc} serve_absent={not_serve} (SDK argparse rejects --bogus; GPU {cuda_dev})",
    )

    # ---- Verdict ---------------------------------------------------------------
    n_fail = sum(1 for r in RESULTS if not r["pass"])
    if n_fail == 0:
        print("MAIN-ROUTER: ALL ROUTING CASES PASS — VERDICT: SAFE", flush=True)
        os._exit(0)
    print(f"MAIN-ROUTER: {n_fail}/{len(RESULTS)} FAILED — VERDICT: UNSAFE", flush=True)
    os._exit(1)


if __name__ == "__main__":
    main()
