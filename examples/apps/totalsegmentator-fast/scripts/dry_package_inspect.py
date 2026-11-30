#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""Phase 60-01 — dry `monai-deploy package` inspection gate for ts-fast (MAP-01, SC3).

Task-parameterized port of the cchmc-nnunet-fast 35-02 gate (that script is
untouched). Drives the REAL holoscan_cli 4.2.0 packager code path (the same
code `monai-deploy package` runs) all the way up to the docker build, then
STOPS BEFORE IT. No docker is invoked, no image is built, no GPU is touched.
It asserts the staged build context each bake (60-02 total / 60-03 body)
will consume carries the whole persistent contract:

  1  manifests_exist            — map/app.json + map/pkg.json written by the
                                  real _create_app_manifest /
                                  _create_package_manifest parse as JSON
  2  pkg_json_shared_memory     — pkg.json resources carry sharedMemory "4Gi"
                                  verbatim from 60-01's app.yaml lever, with
                                  the other four resources intact (SC1 live
                                  proof through the real packager)
  3  merged_requirements_pins   — staged pip/requirements.txt (what the image
                                  pip-installs) carries torch==2.13.0+cu130,
                                  monai==1.5.2, nnunetv2==2.8.1,
                                  grpcio==1.83.1, protobuf>=6.30,<7
  4  staged_app_stubs           — staged app/proto carries BOTH committed pb2
                                  stubs + codegen.py + the .proto (the
                                  `COPY ./app` payload; no protoc in-image)
  5  codegen_check_in_context   — codegen.py --check passes FROM the staged
                                  copy: rc 0 AND PBCHECK-CLEAN (SC3: the
                                  exact bytes the image would COPY)
  6  dockerfile_copy_app        — generated Dockerfile: COPY ./app/* /src
  7  dockerfile_copy_requirements — generated Dockerfile: COPY
                                  ./pip/requirements.txt /tmp/requirements.txt
  8  dockerfile_entrypoint      — generated Dockerfile: ENTRYPOINT
                                  ["/var/holoscan/tools"]
  9  tools_argv_forwarding      — tools forwards ALL docker-run args
                                  verbatim (eval ${command} "$@") — proves
                                  `docker run ... serve` reaches the
                                  __main__.py argv router unmodified; NO
                                  entrypoint surgery
 10  app_json_facts             — app.json command gates on
                                  [python3, /opt/holoscan/app]; sdk,
                                  sdkVersion, readiness, liveness + the
                                  staged models inventory are RECORDED as
                                  FACT-* lines (expected: sdk
                                  monai-deploy, readiness/liveness null —
                                  the in-app CheckHealth on 8765 is the
                                  readiness signal)

Also records (FACT-BASEIMAGE line) the rendered Dockerfile's FIRST FROM
reference — the base image 60-02/60-03 will build on (prefetched in 60-01
Task 3 so the bakes cannot fail on a mid-build pull).

STOP POINT: the last packager call made is
PythonAppBuilder._write_dockerfile(). The packager's build() would next
run _build_internal() — the docker buildx build (~10-11 GB image). We never
call the builder's build entry point nor its _build_internal entry point,
and never import docker here.

Run:
    cd /raid/monai-deploy-app-sdk/examples/apps/totalsegmentator-fast
    /tmp/monai-env/.venv/bin/python scripts/dry_package_inspect.py total
    /tmp/monai-env/.venv/bin/python scripts/dry_package_inspect.py body

Staging dir: /raid/tmp/v60-p60-dry/<task>. If it already exists and is
non-empty the script fails fast and asks the operator to rm -rf it
(record-first: never silently delete). The staging dir is KEPT after a run
— the evidence JSON cites it.

Exit 0 only if all checks pass; prints
DRY-PACKAGE: ALL INSPECTION CHECKS PASS — VERDICT: SAFE on success.
"""

import glob
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
APP = APP_DIR / "my_app"
MODELS_ROOT = Path("/raid/monai-deploy-app-sdk/ct-totalsegmentator-map/models")
WHEEL_DIR = "/tmp/sdk-wheel"
CODEGEN_TIMEOUT_S = 300

EXPECTED_RESOURCES = {
    "cpu": 4,
    "gpu": 1,
    "memory": "8Gi",
    "gpuMemory": "20Gi",
    "sharedMemory": "4Gi",
}
REQUIRED_PINS = (
    "torch==2.13.0+cu130",
    "monai==1.5.2",
    "nnunetv2==2.8.1",
    "grpcio==1.83.1",
    "protobuf>=6.30,<7",
)

CHECKS = [
    "manifests_exist",
    "pkg_json_shared_memory",
    "merged_requirements_pins",
    "staged_app_stubs",
    "codegen_check_in_context",
    "dockerfile_copy_app",
    "dockerfile_copy_requirements",
    "dockerfile_entrypoint",
    "tools_argv_forwarding",
    "app_json_facts",
]

RESULTS = {}


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS[name] = "PASS" if ok else "FAIL"
    print(f"DRY-PACKAGE: {name} — {'PASS' if ok else 'FAIL'} — {detail}")


def _fail_fast(msg: str) -> int:
    sys.stderr.write(msg + "\n")
    return 1


def main() -> int:
    task = sys.argv[1] if len(sys.argv) > 1 else ""
    if task not in ("total", "body"):
        return _fail_fast(
            f"ERROR: task must be 'total' or 'body' (got {task!r}).\n"
            "Run: python scripts/dry_package_inspect.py total|body"
        )
    stage = Path(f"/raid/tmp/v60-p60-dry/{task}")
    weights = MODELS_ROOT / task

    if not weights.is_dir():
        return _fail_fast(f"ERROR: weights dir missing: {weights}")

    # --- staging dir preflight (record-first: fail fast, never silently delete)
    if stage.exists() and any(stage.iterdir()):
        return _fail_fast(
            f"ERROR: staging dir {stage} exists and is non-empty.\n"
            "Record-first rule: inspect it, then rm -rf it yourself, and re-run.\n"
            "This script never deletes its own staging output."
        )
    stage.mkdir(parents=True, exist_ok=True)

    # --- discover the single fresh SDK wheel (Task 2 gate input) ---
    wheels = sorted(glob.glob(os.path.join(WHEEL_DIR, "monai_deploy_app_sdk-*.whl")))
    if len(wheels) != 1:
        return _fail_fast(
            f"ERROR: expected exactly one wheel in {WHEEL_DIR}, found {len(wheels)}: {wheels}"
        )
    wheel = wheels[0]

    # --- drive the real packager code path up to the stop point (no docker) ---
    # parse_args derives the program name from sys.argv[0] for SDK detection
    # (detect_sdk would reject this script's own name) — set it FIRST.
    sys.argv = ["monai-deploy"]
    from holoscan_cli.__main__ import parse_args
    from holoscan_cli.packager.arguments import PackagingArguments
    from holoscan_cli.packager.container_builder import PythonAppBuilder
    from holoscan_cli.packager.packager import (
        _create_app_manifest,
        _create_package_manifest,
    )

    args = parse_args(
        [
            "monai-deploy", "package",
            f"{APP}/",
            "-c", f"{APP}/app.yaml",
            "-m", str(weights),
            "--platform", "x86_64",
            "--cuda", "13",
            "-t", f"totalsegmentator-fast-{task}:latest",
            "--monai-deploy-sdk-file", wheel,
            "-l", "WARN",
        ]
    )

    pa = PackagingArguments(args, str(stage))
    _create_app_manifest(pa.application_manifest, str(stage))
    _create_package_manifest(pa.package_manifest, str(stage))
    builder = PythonAppBuilder(pa.build_parameters, str(stage))
    builder._copy_supporting_files(pa.platforms[0])
    builder._write_dockerfile(pa.platforms[0])
    # STOP POINT: the next real-packager step would be the docker image build
    # (BuilderBase.build -> _build_internal -> buildx). We deliberately never
    # reach it — no docker invocation anywhere in Phase 60-01.

    try:
        stage_listing = sorted(os.listdir(stage))
    except OSError:
        stage_listing = []
    print(f"DRY-PACKAGE: {task} STAGE-LISTING — {stage_listing}")
    print(f"DRY-PACKAGE: {task} WHEEL — {wheel}")

    # --- base image reference (record; prefetched by the 60-01 Task 3 runner) ---
    try:
        dockerfile_text = (stage / "Dockerfile").read_text()
    except OSError:
        dockerfile_text = ""
    from_line = ""
    for ln in dockerfile_text.splitlines():
        if ln.startswith("FROM "):
            from_line = ln.strip()
            break
    base_ref = from_line.split("AS")[0].replace("FROM", "").strip() if from_line else ""
    print(f"DRY-PACKAGE: {task} FACT-BASEIMAGE — {from_line or '<no FROM line found>'}")

    # --- 1: manifests exist + parse ---
    try:
        app_json = json.loads((stage / "map" / "app.json").read_text())
        pkg_json = json.loads((stage / "map" / "pkg.json").read_text())
        check("manifests_exist", True, "map/app.json + map/pkg.json parse as JSON")
    except (OSError, json.JSONDecodeError) as e:
        check("manifests_exist", False, f"manifests missing or unparseable: {e}")
        return _finish(task)

    # --- 2: pkg.json sharedMemory "4Gi" verbatim + the other four intact ---
    res = pkg_json.get("resources", {})
    bad = {k: res.get(k) for k, v in EXPECTED_RESOURCES.items() if res.get(k) != v}
    check(
        "pkg_json_shared_memory", not bad,
        f"resources={json.dumps(res)}"
        + (f" MISMATCH={json.dumps(bad)}" if bad else " — SC1 lever propagated verbatim"),
    )

    # --- 3: merged pip requirements pins (what the image pip-installs) ---
    try:
        req_text = (stage / "pip" / "requirements.txt").read_text()
    except OSError as e:
        req_text = ""
        check("merged_requirements_pins", False, f"staged pip/requirements.txt unreadable: {e}")
    else:
        missing = [p for p in REQUIRED_PINS if p not in req_text]
        check(
            "merged_requirements_pins", not missing,
            "all five pins present: torch==2.13.0+cu130, monai==1.5.2, nnunetv2==2.8.1, "
            "grpcio==1.83.1, protobuf>=6.30,<7"
            if not missing else f"missing pins: {missing}",
        )

    # --- 4: staged app/proto carries both pb2 stubs + codegen + proto ---
    stub_files = [
        "map_service_pb2.py",
        "map_service_pb2_grpc.py",
        "codegen.py",
        "map_service.proto",
    ]
    missing = [f for f in stub_files if not (stage / "app" / "proto" / f).is_file()]
    check(
        "staged_app_stubs", not missing,
        "all four proto contract files staged under app/proto (COPY ./app payload)"
        if not missing else f"missing from staged app/proto: {missing}",
    )

    # --- 5: codegen --check from the staged copy (SC3 end-to-end) ---
    try:
        cp = subprocess.run(
            [sys.executable, f"{stage}/app/proto/codegen.py", "--check"],
            cwd=str(stage / "app"),
            capture_output=True, text=True, timeout=CODEGEN_TIMEOUT_S,
        )
        out = cp.stdout + cp.stderr
        clean = cp.returncode == 0 and "PBCHECK-CLEAN" in out
        check(
            "codegen_check_in_context", clean,
            f"rc={cp.returncode} PBCHECK-CLEAN={'yes' if 'PBCHECK-CLEAN' in out else 'no'} "
            "(staged context — the exact bytes the image would COPY)",
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        check("codegen_check_in_context", False, f"codegen --check did not complete: {e}")

    # --- 6-8: generated Dockerfile facts ---
    if not dockerfile_text:
        for name in ("dockerfile_copy_app", "dockerfile_copy_requirements",
                     "dockerfile_entrypoint"):
            check(name, False, "Dockerfile unreadable")
    else:
        # NOTE: the template line `COPY ./app/* /src` (Dockerfile.jinja2 line 30)
        # is CppCMake-only and never renders for Python apps. The Python-app
        # app-copy line is `COPY ./app /opt/holoscan/app` (matches cchmc 35-02 gate).
        want = {
            "dockerfile_copy_app": "COPY ./app /opt/holoscan/app",
            "dockerfile_copy_requirements": "COPY ./pip/requirements.txt /tmp/requirements.txt",
            "dockerfile_entrypoint": 'ENTRYPOINT ["/var/holoscan/tools"]',
        }
        for name, needle in want.items():
            ok = needle in dockerfile_text
            check(name, ok, f"line present: {needle}" if ok else f"line NOT found: {needle}")

    # --- 9: tools forwards all docker-run args verbatim ---
    try:
        tools = (stage / "tools").read_text()
        ok = 'eval ${command} "$@"' in tools
        check(
            "tools_argv_forwarding", ok,
            'tools: eval ${command} "$@" — ALL docker-run args forwarded '
            "(docker run ... serve reaches the __main__.py argv router; no "
            "entrypoint surgery)"
            if ok else 'tools missing `eval ${command} "$@"` argv forwarding',
        )
    except OSError as e:
        check("tools_argv_forwarding", False, f"staged tools script unreadable: {e}")

    # --- 10: app.json facts (command gated; the rest recorded) ---
    facts = {
        "command": app_json.get("command"),
        "sdk": app_json.get("sdk"),
        "sdkVersion": app_json.get("sdkVersion"),
        "readiness": app_json.get("readiness"),
        "liveness": app_json.get("liveness"),
    }
    for k, v in facts.items():
        print(f"DRY-PACKAGE: {task} FACT-APPJSON-{k} — {json.dumps(v)}")
    # command is rendered as a JSON-ENCODED STRING in app.json (e.g. '["python3", "/opt/holoscan/app"]');
    # accept both the decoded list and its string form, then compare the decoded value.
    cmd = facts["command"]
    if isinstance(cmd, str):
        try:
            cmd = json.loads(cmd)
        except (ValueError, TypeError):
            pass
    cmd_ok = cmd == ["python3", "/opt/holoscan/app"]
    cmd_raw = facts["command"]
    check(
        "app_json_facts", cmd_ok,
        f"command decodes to {json.dumps(['python3', '/opt/holoscan/app'])} (raw {json.dumps(cmd_raw)!r}); "
        f"sdk={facts['sdk']!r} sdkVersion={facts['sdkVersion']!r} readiness/liveness null for "
        "sdk=monai-deploy — in-app CheckHealth on port 8765 is the readiness signal; no grpc_health_probe",
    )

    # --- staged models inventory (gated: total = exactly the 5 part dirs;
    #     body = the body model dir; result folded into app_json_facts) ---
    models_dir = stage / "models"
    try:
        model_entries = sorted(e.name for e in models_dir.iterdir() if e.is_dir())
    except OSError:
        model_entries = []
    print(f"DRY-PACKAGE: {task} FACT-MODELS — {json.dumps(model_entries)}")
    if task == "total":
        inv_ok = model_entries == ["cardiac", "muscles", "organs", "ribs", "vertebrae"]
        inv_detail = ("exactly the 5 part dirs "
                      "(cardiac/muscles/organs/ribs/vertebrae)")
    else:
        inv_ok = model_entries == ["body"]
        inv_detail = "the body model dir"
    if not (inv_ok and cmd_ok):
        RESULTS["app_json_facts"] = "FAIL"
        print(f"DRY-PACKAGE: {task} FACT-MODELS-VERDICT — FAIL — "
              f"{inv_detail if inv_ok else f'unexpected inventory: {model_entries}'}; cmd_ok={cmd_ok}")
    else:
        print(f"DRY-PACKAGE: {task} FACT-MODELS-VERDICT — PASS — {inv_detail}")

    return _finish(task)


def _finish(task: str) -> int:
    n_pass = sum(1 for v in RESULTS.values() if v == "PASS")
    if n_pass == len(CHECKS):
        print(f"DRY-PACKAGE: {task} {n_pass}/{len(CHECKS)} checks pass")
        print("DRY-PACKAGE: ALL INSPECTION CHECKS PASS — VERDICT: SAFE")
        return 0
    failed = [n for n in CHECKS if RESULTS.get(n) != "PASS"]
    print(f"DRY-PACKAGE: {task} {n_pass}/{len(CHECKS)} checks pass — VERDICT: FAIL ({failed})")
    return 1


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        rc = 1
    # os._exit skips atexit/flush — flush stdio explicitly or all piped
    # output (tee'd evidence log) is lost.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
