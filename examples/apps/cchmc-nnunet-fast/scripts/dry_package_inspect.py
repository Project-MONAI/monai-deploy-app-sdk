#!/usr/bin/env python3
# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License").
"""Phase 35-02 — dry `monai-deploy package` inspection gate (BLD-01, SC4).

Drives the REAL holoscan_cli 4.2.0 packager code path (the same code
`monai-deploy package` runs) all the way up to the docker build, then
STOPS BEFORE IT. No docker is invoked, no image is built. It asserts the
staged build context the Phase-36 real build will consume carries the
whole persistent contract:

  1  manifests_exist            — map/app.json + map/pkg.json written by the
                                  real _create_app_manifest /
                                  _create_package_manifest and parse as JSON
  2  pkg_json_shared_memory     — pkg.json resources carry sharedMemory "4Gi"
                                  verbatim from 35-01's app.yaml lever, with
                                  the other four resources intact (SC3 live
                                  proof through the real packager)
  3  merged_requirements_pins   — staged pip/requirements.txt (what the image
                                  pip-installs) carries grpcio==1.83.1 +
                                  protobuf>=6.30,<7 (requirements merge fact)
  4  staged_app_stubs           — staged app/proto carries BOTH committed pb2
                                  stubs + codegen.py + the .proto (the
                                  `COPY ./app` payload; no protoc in-image)
  5  codegen_check_in_context   — codegen.py --check passes FROM the staged
                                  copy (SC1 end-to-end on the exact bytes the
                                  image would COPY)
  6  dockerfile_copy_app        — generated Dockerfile: COPY ./app /opt/holoscan/app
                                  (the Python-app app-copy line; the template's
                                  `COPY ./app/* /src` line is CppCMake-only and
                                  never renders for this app)
  7  dockerfile_copy_requirements — generated Dockerfile: COPY ./pip/requirements.txt
                                   /tmp/requirements.txt
  8  dockerfile_entrypoint      — generated Dockerfile: ENTRYPOINT
                                  ["/var/holoscan/tools"]
  9  tools_argv_forwarding      — tools.sh forwards ALL docker-run args
                                  verbatim (eval ${command} "$@") — proves
                                  `docker run ... serve` reaches the 34-01
                                  argv router unmodified; NO entrypoint surgery
 10  app_json_facts             — app.json command/sdk/sdkVersion/readiness/
                                  liveness recorded as FACT-APPJSON-* lines
                                  (record, not assert — Phase 36 consumes
                                  these facts; only command is gated)

STOP POINT: the last packager call made is
PythonAppBuilder._write_dockerfile(). The packager's build() would next
run _build_internal() — the docker buildx build (a ~12 GB image). We never
call the builder's build entry point nor its _build_internal entry point,
and never import docker here. Phase 36 is the single real build pass.

CLI mirror of the Phase-30 build (30-cchmc-build-log.md); local SDK wheel
supplied via --monai-deploy-sdk-file so no SDK-wheel download (the
artifact-manifest download from the default --source still happens, as in
all Phase-30 builds — an expected, sanctioned network access).

Run:
    cd /raid/monai-deploy-app-sdk/examples/apps/cchmc-nnunet-fast
    /tmp/monai-env/.venv/bin/python scripts/dry_package_inspect.py

Staging dir: $DRY_STAGE_DIR (default /raid/tmp/35-gate/dry-package). If it
already exists and is non-empty the script fails fast and asks the operator
to rm -rf it (record-first: never silently delete). The staging dir is
KEPT after a run — the evidence JSON cites it.

Exit 0 only if all checks pass; prints
DRY-PACKAGE: ALL INSPECTION CHECKS PASS — VERDICT: SAFE on success.
"""

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
STAGE = Path(os.environ.get("DRY_STAGE_DIR", "/raid/tmp/35-gate/dry-package"))
SDK_WHEEL = "/tmp/sdk-wheel/monai_deploy_app_sdk-1.0+20.g209452b-py3-none-any.whl"
CODEGEN_TIMEOUT_S = 300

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


def main() -> int:
    # --- staging dir preflight (record-first: fail fast, never silently delete) ---
    if STAGE.exists() and any(STAGE.iterdir()):
        sys.stderr.write(
            f"ERROR: staging dir {STAGE} exists and is non-empty.\n"
            "Record-first rule: inspect it, then rm -rf it yourself, and re-run.\n"
            "This script never deletes its own staging output.\n"
        )
        return 1
    STAGE.mkdir(parents=True, exist_ok=True)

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
            f"{APP_DIR}/my_app",
            "-c", f"{APP_DIR}/my_app/app.yaml",
            "-m", f"{APP_DIR}/models",
            "--platform", "x86_64",
            "--cuda", "13",
            "-t", "cchmc-nnunet-fast:latest",
            "--monai-deploy-sdk-file", SDK_WHEEL,
            "-l", "WARN",
        ]
    )

    pa = PackagingArguments(args, str(STAGE))
    _create_app_manifest(pa.application_manifest, str(STAGE))
    _create_package_manifest(pa.package_manifest, str(STAGE))
    builder = PythonAppBuilder(pa.build_parameters, str(STAGE))
    builder._copy_supporting_files(pa.platforms[0])
    builder._write_dockerfile(pa.platforms[0])
    # STOP POINT: the next real-packager step would be the docker image build
    # (BuilderBase.build -> _build_internal -> buildx). We deliberately never
    # reach it — no docker invocation anywhere in Phase 35.

    try:
        stage_listing = sorted(os.listdir(STAGE))
    except OSError:
        stage_listing = []
    print(f"DRY-PACKAGE: STAGE-LISTING — {stage_listing}")

    # --- 1: manifests exist + parse ---
    try:
        app_json = json.loads((STAGE / "map" / "app.json").read_text())
        pkg_json = json.loads((STAGE / "map" / "pkg.json").read_text())
        check("manifests_exist", True, "map/app.json + map/pkg.json parse as JSON")
    except (OSError, json.JSONDecodeError) as e:
        check("manifests_exist", False, f"manifests missing or unparseable: {e}")
        return _finish()

    # --- 2: pkg.json sharedMemory + the other four resources intact ---
    res = pkg_json.get("resources", {})
    expected = {"cpu": 4, "gpu": 1, "memory": "8Gi", "gpuMemory": "20Gi",
                "sharedMemory": "4Gi"}
    bad = {k: res.get(k) for k, v in expected.items() if res.get(k) != v}
    check("pkg_json_shared_memory", not bad,
          f"resources={json.dumps(res)}" + (f" MISMATCH={json.dumps(bad)}" if bad else ""))

    # --- 3: merged pip requirements pins (what the image pip-installs) ---
    try:
        req_text = (STAGE / "pip" / "requirements.txt").read_text()
    except OSError as e:
        req_text = ""
        check("merged_requirements_pins", False, f"staged pip/requirements.txt unreadable: {e}")
    else:
        missing = [p for p in ("grpcio==1.83.1", "protobuf>=6.30,<7") if p not in req_text]
        check("merged_requirements_pins", not missing,
              "grpcio==1.83.1 + protobuf>=6.30,<7 present" if not missing
              else f"missing pins: {missing}")

    # --- 4: staged app/proto carries both pb2 stubs + codegen + proto ---
    stub_files = [
        "map_service_pb2.py",
        "map_service_pb2_grpc.py",
        "codegen.py",
        "map_service.proto",
    ]
    missing = [f for f in stub_files if not (STAGE / "app" / "proto" / f).is_file()]
    check("staged_app_stubs", not missing,
          "all four proto contract files staged under app/proto" if not missing
          else f"missing from staged app/proto: {missing}")

    # --- 5: codegen --check from the staged copy (SC1 end-to-end) ---
    try:
        cp = subprocess.run(
            [sys.executable, f"{STAGE}/app/proto/codegen.py", "--check"],
            cwd=str(STAGE / "app"),
            capture_output=True, text=True, timeout=CODEGEN_TIMEOUT_S,
        )
        clean = cp.returncode == 0 and "PBCHECK-CLEAN" in (cp.stdout + cp.stderr)
        check("codegen_check_in_context", clean,
              f"rc={cp.returncode} PBCHECK-CLEAN={'yes' if 'PBCHECK-CLEAN' in cp.stdout + cp.stderr else 'no'}")
    except (subprocess.TimeoutExpired, OSError) as e:
        check("codegen_check_in_context", False, f"codegen --check did not complete: {e}")

    # --- 6-8: generated Dockerfile facts ---
    try:
        dockerfile = (STAGE / "Dockerfile").read_text()
    except OSError as e:
        dockerfile = ""
        for name in ("dockerfile_copy_app", "dockerfile_copy_requirements",
                     "dockerfile_entrypoint"):
            check(name, False, f"Dockerfile unreadable: {e}")
    else:
        want = {
            "dockerfile_copy_app": "COPY ./app /opt/holoscan/app",
            "dockerfile_copy_requirements": "COPY ./pip/requirements.txt /tmp/requirements.txt",
            "dockerfile_entrypoint": 'ENTRYPOINT ["/var/holoscan/tools"]',
        }
        for name, needle in want.items():
            ok = needle in dockerfile
            check(name, ok, f"line present: {needle}" if ok else f"line NOT found: {needle}")

    # --- 9: tools.sh forwards all docker-run args verbatim ---
    try:
        tools = (STAGE / "tools").read_text()
        ok = 'eval ${command} "$@"' in tools
        check("tools_argv_forwarding", ok,
              'tools.sh: eval ${command} "$@" — ALL docker-run args forwarded '
              "(docker run ... serve reaches the 34-01 argv router; no entrypoint surgery)"
              if ok else 'tools.sh missing `eval ${command} "$@"` argv forwarding')
    except OSError as e:
        check("tools_argv_forwarding", False, f"staged tools script unreadable: {e}")

    # --- 10: app.json facts (record; only command is gated) ---
    facts = {
        "command": app_json.get("command"),
        "sdk": app_json.get("sdk"),
        "sdkVersion": app_json.get("sdkVersion"),
        "readiness": app_json.get("readiness"),
        "liveness": app_json.get("liveness"),
    }
    for k, v in facts.items():
        print(f"DRY-PACKAGE: FACT-APPJSON-{k} — {json.dumps(v)}")
    cmd = facts["command"] or ""
    ok = (isinstance(cmd, str) and "/opt/holoscan/app" in cmd) or \
         (isinstance(cmd, list) and any("/opt/holoscan/app" in c for c in cmd))
    check("app_json_facts", bool(ok),
          f"command gates on /opt/holoscan/app (command={json.dumps(cmd)}; "
          "readiness/liveness null for sdk=monai-deploy — in-app CheckHealth on "
          "port 8765 is the readiness signal; no grpc_health_probe)")

    return _finish()


def _finish() -> int:
    n_pass = sum(1 for v in RESULTS.values() if v == "PASS")
    for name in CHECKS:
        if RESULTS.get(name) == "PASS":
            print(f"{name} PASS")
    if n_pass == len(CHECKS):
        print("DRY-PACKAGE: ALL INSPECTION CHECKS PASS — VERDICT: SAFE")
        return 0
    failed = [n for n in CHECKS if RESULTS.get(n) != "PASS"]
    print(f"DRY-PACKAGE: {n_pass}/{len(CHECKS)} checks pass — VERDICT: FAIL ({failed})")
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
