# CCHMC nnU-Net Fast App

A MONAI Deploy example app (`cchmc-nnunet-fast`) that replaces the nnU-Net
Python-wrapper approach in [`examples/apps/cchmc_nnunet_fifteen_ckpt_app`](../cchmc_nnunet_fifteen_ckpt_app)
with **Holoscan-native GPU operators** and **persistent gRPC serve mode** powered
by `monai.deploy.serve`: UTE-MRI DICOM in, 2-segment DICOM-SEG/SR/SC out, with
every intermediate step staying on the GPU.

> **Reference app:** [`cchmc_nnunet_fifteen_ckpt_app`](../cchmc_nnunet_fifteen_ckpt_app)
> is the original Python-wrapper reference MAP for this 15-checkpoint pediatric
> airway/lung model. `cchmc-nnunet-fast` preserves its model semantics and output
> contract while adding the Holoscan-native GPU optimizations and persistent serve
> mode summarized below.

### Key Optimizations & Serve Mode

- **Zero-copy GPU pipeline:** CuPy transpose/crop/z-score normalization, GPU
  resampling (`gpu_zoom.py`), sliding-window PyTorch inference with TTA, GPU
  ensembling, and CuPy 6-connectivity connected-components postprocessing — with
  a single host-to-device transfer at ingress and a single `.cpu()` boundary at
  the DICOM writers.
- **Concurrent multi-config Holoscan Subgraphs:** each nnU-Net config
  (`3d_fullres`, `3d_lowres`, `3d_cascade_fullres`) runs as an independent
  `Subgraph` with its own `CudaStreamPool` under `EventBasedScheduler`; the
  cascade handoff (`lowres_seg`) stays on GPU with zero disk I/O.
- **RMM unified pool & shape-keyed buffer cache:** `gpu_bootstrap.py` installs
  RMM as PyTorch's pluggable CUDA allocator before Holoscan initializes, and
  `buffer_cache.py` reuses GPU buffers across studies.
- **Persistent gRPC serve mode (`monai.deploy.serve`):** `python -m my_app serve`
  keeps models resident in VRAM across studies using the core SDK's optional
  `monai.deploy.serve` runtime (`pip install "monai-deploy-app-sdk[serve]"`),
  with `CheckHealth` / `ProcessStudy` RPCs, NVML VRAM admission budgeting,
  `0700` per-study scratch isolation, symlink-safe atomic publish, and bounded
  in-process crash recovery.
- **Opt-in debug timing (`MAP_DEBUG_TIMING=1`):** NVTX ranges and per-stage
  JSON timing logs are disabled by default so production runs incur zero
  instrumentation overhead; set `MAP_DEBUG_TIMING=1` for profiling/debugging.

> **NOT FOR CLINICAL USE.** Research prototype. Validated on a 5-study
> benchmark from a **single Philips UTE-MRI acquisition protocol** (NICU-PULM
> corpus, CCHMC). Do not extrapolate performance to other scanners,
> protocols, or populations.

**Modality note:** the input is **UTE (ultra-short-echo-time) MRI**. Lung and
airway are **bright** in this reconstruction — window accordingly (or invert
in your viewer).

## Model

- Source: [`cchmc/ute_pulmonary_seg_nnunet`](https://github.com/cchmc/ute_pulmonary_seg_nnunet)
  (published nnU-Net training + inference pipeline).
- Dataset: `Dataset001_NICU` — 3D nnU-Net, **3 configs × 5 folds = 15
  checkpoints** (`3d_fullres`, `3d_lowres`, `3d_cascade_fullres`).
- Labels: `{0: background, 1: airway, 2: lung}`.
- Inference runs the **default bundle semantics**: fullres + lowres + cascade,
  **ensemble = fullres + cascade_fullres** (lowres is the cascade producer
  only), all 5 folds, TTA on (mirror axes (0,1,2)), followed by the published
  post-processing: keep the top-3 airway and top-2 lung connected components
  (GPU 6-connectivity), only when a label's component count exceeds k.

The model bundle is git-ignored and lives in `models/` (see [Running](#running)
for layout). It is produced by a committed, idempotent, sha256-verified
converter that swaps the whole bundle from the source repo's
`model/Dataset001_NICU` tree.

## Pipeline

```
DICOMSeriesToVolume ──► Preprocess (GPU: CuPy transpose/crop/normalize,
                      │    GPU resample via stock CuPy, single H2D)
                      │
   one Subgraph per model config (HOLOSCAN_MODEL_LIST):
      └─► SlideWindow (GPU inference, TTA, one-shot model load)
            └─► PostResample (GPU resample; cascade configs also emit
                 lowres_seg for the next fragment — zero disk I/O)
                      │
                      ▼
            EnsembleAverage (GPU, list-order reconstruction)
                      │
                      ▼
            Postprocess (CuPy connected components, revert crop/transpose)
                      │
                      ▼
            DICOM-SEG / SR / SC writers (exactly one .cpu() boundary)
```

- **Multi-fragment DAG**: each model config is its own `Subgraph` built by a
  config-generic factory; fragments run **concurrently** under
  `EventBasedScheduler` (independent fragments overlap on separate worker
  threads; per-config `CudaStreamPool`s).
- **Cascade** (`3d_cascade_fullres`): the lowres fragment emits
  `lowres_seg` (argmax, uint8, original orientation) → one-hot float →
  2-channel cascade input. No disk I/O.
- **Memory**: RMM is the torch allocator (imported before holoscan in
  `gpu_bootstrap.py`), initial pool pinned to 4 GiB; shape-keyed buffer caches
  (`buffer_cache.py`) reuse GPU buffers across studies (zero extra cudaMalloc
  on repeat studies); `3d_lowres` weights are freed after the aux fragment
  finishes.
- **Observability (opt-in):** set `MAP_DEBUG_TIMING=1` to enable per-config
  NVTX ranges (`preprocess_<cfg>`, `inference_<cfg>`, `postresample_<cfg>`) and
  structured per-stage timing logs (`study_timing_summary`); default OFF in
  production.

## Supported model configurations

Selected with `HOLOSCAN_MODEL_LIST` (comma-separated). Semantics replicate the
reference `NNUnetSegOperator` exactly (model-list filtering, lowres-before-cascade
reorder, ensemble = run minus `3d_lowres`, and the reference `ValueError` on an
empty ensemble — with a documented self-ensemble fallback for a single
non-auxiliary model).

| `HOLOSCAN_MODEL_LIST` | Behavior |
| --- | --- |
| *(unset)* | Reference default bundle: fullres + lowres + cascade ensembled (15 checkpoints) |
| `3d_fullres` | single fullres model, self-ensemble |
| `3d_lowres` | single lowres model, self-ensemble fallback |
| `3d_cascade_fullres` | auto-expands to `3d_lowres,3d_cascade_fullres` (previous-stage auto-insertion) |
| `3d_fullres,3d_lowres,3d_cascade_fullres` | explicit bundle |

The 2d config wiring is config-generic but **blocked on a real 2d model**
(none in the bundle); 2d entries are filtered from the run list, matching the
reference. Do not point a 2d bundle at this app — the pipeline is 3D-only.

## Running

```bash
source activate-env.sh          # activates the project virtualenv
cd examples/apps/cchmc-nnunet-fast
ulimit -s unlimited             # Holoscan 4.x wants a large thread stack

python my_app \
    -i <input_dicom_folder> \
    -m <models_dir>             # a bundle root in the layout shown above
    -o <output_folder>
```

Input: a single-study DICOM series directory (one `.dcm` per slice). The app's
series-selector rule picks the thin-slice MR series.

Output: `SEG/` (DICOM-SEG, **solid 2-segment mask**: `#1 Airway`, `#2 Lung`),
`SR/` (measurements, e.g. lung volume), `SC/` (per-slice 2D contour + alpha
overlay).

Geometry handling: the app declares `input_array_layout="whd"` on the SDK
`DICOMSegmentationWriterOperator` — for square-in-plane/cubic series the
writer's legacy shape heuristic mis-fires and would swap the in-plane axes;
the explicit layout is exact. The preprocess also corrects non-unit
image-orientation-matrix corpora (no-op for standard-conformant DICOM).

### Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `HOLOSCAN_MODEL_LIST` | unset = reference bundle | Comma-separated model configs to run (table above) |
| `HOLOSCAN_CONCURRENT_FRAGMENTS` | `1` (ON) | `EventBasedScheduler` (worker_thread_number=5); `0` = serial GreedyScheduler fallback |
| `HOLOSCAN_GPU_RESAMPLE` | `1` (ON) | GPU resampling via stock `cupyx.scipy.ndimage`; `0` = scipy CPU path |
| `HOLOSCAN_KEEP_LOWRES_WEIGHTS` | unset (release) | `1` = keep `3d_lowres` weights after the aux fragment |
| `CUDA_VISIBLE_DEVICES` | — | Pin the GPU |

## Performance (5-study benchmark, A100-40GB)

Single 40 GB GPU, fresh process per study, TTA on, FP16.

| study (shape) | ref app (s) | fast batch (s) | speedup | fast serve (s) |
| --- | ---: | ---: | ---: | ---: |
| P101_C4_F0_I1 (256³) | 164 | 141.6 | 1.16× | 97.0 |
| P104_C4_F0_I1 (256³) | 166 | 110 | 1.51× | — |
| P105_C2_F0_I1 (256³) | 166 | 105 | 1.58× | — |
| P109_C2_F0_I1 (384³) | 562 | 337 | 1.67× | — |
| P109_C2_F4_I2 (384³) | 561 | 336 | 1.67× | — |

5/5 exit 0 on both apps (SEG/SR/SC for every study). Mean speedup **1.51×**
batch (1.42× on 256³, 1.67× on 384³); serve P101 1.69×.

**Correctness:** this app's 2-segment output matches the reference app at
voxel agreement 0.9999987–0.9999996 on all 5 studies, and both match the live
published-pipeline oracle at per-class IoU ≥ 0.99966 (residual = FP32
run-to-run jitter).

## Building a MAP

The app ships as a Linux x86_64 CUDA-13 MAP container with the model baked in
at build time.

### Build

From the app dir (`examples/apps/cchmc-nnunet-fast/`), with the bundle copy
made world-readable (`chmod -R a+rX <models dir>`):

```bash
monai-deploy package my_app -c my_app/app.yaml \
    -m <abs path to models dir> \
    --monai-deploy-sdk-file <local SDK wheel, clean PEP 440 name> \
    -t cchmc-nnunet-fast:latest \
    --platform x86_64 --cuda 13
# the packager appends the platform suffix ->
#   cchmc-nnunet-fast-x64-workstation-dgpu-linux-amd64:latest
```

CLI pitfalls:

- **Short `-t` tag** — the packager appends `-x64-workstation-dgpu-linux-amd64`;
  passing the full long tag doubles the suffix.
- **`--monai-deploy-sdk-file`** — the wheel filename must be a clean PEP 440
  name; a wheel with extra markers is rejected by the in-image pip.
- **`-c my_app/app.yaml`** — the CLI resolves `-c` against the app dir; the
  bare `app.yaml` form does not work.

**Runtime nnunetv2 comes from the PyPI pin `nnunetv2==2.8.1` in
`my_app/requirements.txt` — there is NO `--add` bake of any kind.** What gets
baked: the `-m` dir's contents land at `/opt/holoscan/models/` —
`/opt/holoscan/models/{3d_fullres,3d_lowres,3d_cascade_fullres,jsonpkls}/`
(15 `final_model.pt` + jsonpkls).

### Run (batch)

```bash
monai-deploy run cchmc-nnunet-fast-x64-workstation-dgpu-linux-amd64:latest \
    -i <input-dicom-dir> \
    -o <output-dir> \
    --gpus <N> \
    --uid 1000 --gid 10000
```

`--uid 1000 --gid 10000` are **required**: the in-image `holoscan` user (the
app's packages live in its user-site) plus the `/data` group — the CLI default
host uid fails at import and on permissions. The host output dir must be
writable by uid 1000 (`chmod 0777` it).

**Caveat:** `monai-deploy run` returns 0 **even on app failure** (holoscan-cli
4.2) — the true signal is the app-log line `Application exited with N`.

### Persistent serve mode

The MAP also ships a **persistent serve mode** (`python -m my_app serve`, the
container's default command): one long-lived container that loads all three
nnUNet configs **once at startup** and then serves an unbounded sequence of
unary `ProcessStudy` gRPC calls. The models never reload between studies —
measured in-container, two back-to-back studies show exactly 3 `model loaded`
lines (one per config) and study 2 runs ~10 s faster than study 1 with no cold
start. Batch mode (`-i/-o`) is untouched and 100% backward compatible.

**RPC contract** (`monai/deploy/serve/proto/map_service.proto`; installed via `monai-deploy-app-sdk[serve]`, grpcio 1.83.1, protobuf
>=6.33,<7). Default port **8765** (`MAP_GRPC_PORT` overrides):

| RPC | Contract |
| --- | --- |
| `CheckHealth(HealthRequest) → HealthResponse` | `status` ∈ `INITIALIZING \| IDLE \| BUSY`; `models` (per-config `config`/`trainer`/`folds`/`patch_size`, empty while INITIALIZING); `queue_depth` / `queue_capacity`; `in_flight_study_uid` ("" when idle). Must answer fast even while BUSY (measured <0.4 s during a running study). |
| `ProcessStudy(StudyRequest{study_uid, input_path, output_path}) → StudyResponse` | Long unary RPC (10–120 s). Success: `status="OK"`, `latency_ms` (admission → egress), per-stage `stages[]` timings. `study_uid` **must** equal the on-disk DICOM StudyID; both paths **must** be under the payloads mount (`MAP_PAYLOADS_ROOT`, default `/payloads`). |

Typed failure semantics (fail-fast, before enqueue where possible):
`INVALID_ARGUMENT` (bad request: missing/paths-not-under-mount/uid mismatch),
`ALREADY_EXISTS` (duplicate in-flight or queued `study_uid`),
`RESOURCE_EXHAUSTED` (queue full, or study rejected by the shape-aware memory
budget gate), `INTERNAL` (pipeline failure — `stage_at_failure` + `detail` set;
the study's partial output is purged), `DEADLINE_EXCEEDED` (study timeout).

| Env variable | Default | Effect |
| --- | --- | --- |
| `MAP_GRPC_PORT` | `8765` | gRPC listen port |
| `MAP_PAYLOADS_ROOT` | `/payloads` | Only paths under this mount are accepted |
| `MAP_GRPC_QUEUE_DEPTH` | `4` | Bounded FIFO queue; full → `RESOURCE_EXHAUSTED` |
| `MAP_GRPC_STUDY_TIMEOUT` | `900` (s) | Per-study budget; overrun → `DEADLINE_EXCEEDED`, scratch purged |
| `MAP_SCRATCH_ROOT` | private `0700` tempdir | Per-study scratch root (`study_<slug>` dirs); set to `/dev/shm` with `--shm-size 4g` for RAM-backed scratch |
| `MAP_SCRATCH_REQUIRED_MB` | `512` | Free-space guard threshold for scratch admission |
| `MAP_DEBUG_TIMING` | *(off)* | Set to `1` to enable NVTX ranges and per-stage timing logs (default off in production) |

**Launch** (the manifest `resources.sharedMemory: "4Gi"` in `my_app/app.yaml`
propagates to `pkg.json` and `--shm-size config` consumes it):

```bash
monai-deploy run <map> --shm-size config serve \
    --gpus <N> --uid 1000 --gid 10000 \
    -e MAP_PAYLOADS_ROOT=/payloads -v <host-payloads-dir>:/payloads
```

docker-equivalent (what the packager forwards via its `tools.sh` argv
forwarding):

```bash
docker run --gpus '"device=<N>"' --shm-size 4g \
    -v <host-payloads-dir>:/payloads \
    -p <host-port>:8765 \
    <image> serve
```

> **Warning — never a bare `docker run` without shm.** With no `--shm-size`
> and no `--ipc` flag, docker's default is `--ipc=host`: the container would
> silently use the **host** `/dev/shm` (unbounded, shared with everything
> else on the box) instead of its private 4 GiB scratch volume. The per-study
> scratch (`/dev/shm/study_<uid>`) depends on the container seeing exactly its
> own 4 GiB (`df -h /dev/shm` inside must read `4.0G`).

**Shutdown + partial-output purge semantics:**

- PID-1 is the stock `tools.sh` and installs **no signal trap**: `SIGTERM` is
  ignored, so `docker stop -t 10` ends in SIGKILL at the 10 s grace deadline
  (container exit code **137**, measured stop wall ≈11 s).
- A killed run can **never** leave a partial tree at the final output path:
  outputs are staged in `<output_path>.tmp-<study_uid>` and published by
  atomic per-subdir `os.rename` only after the pipeline completes. A kill
  mid-inference leaves **0 files** at the final path (measured).
- A stale stage from a killed run is **purged at admission** of the next
  study, and **re-submitting the same `study_uid` after a kill succeeds**
  (measured: full SEG/SR/SC tree published). Startup also sweeps stale
  scratch (`lifecycle: startup scratch sweep purged=<N>` log line).
- `/dev/shm` shows **zero `study_*` residue** after any mix of
  success/failure (purge on every exit path).

**Client deadline guidance:** use a client deadline of **≥ 10 min (600 s)**
for the 10–120 s study range (the reference client `scripts/serve_client.py`
defaults to 600 s). An in-flight RPC abandoned on the client side is bounded
server-side by `MAP_GRPC_STUDY_TIMEOUT`.

**Deployment pattern:** keep one MAP alive and post work to it — stage a study
into the shared `/payloads` volume, then call
`ProcessStudy(study_uid, /payloads/<in>, /payloads/<out>)` over gRPC. Do not
launch a container per run: the whole point of persistence is that the 15
checkpoints (3 configs × 5 folds) load once at startup and every subsequent
study pays zero model-load cost. `CheckHealth` is the liveness/readiness probe
(INITIALIZING while models load, IDLE when ready, BUSY while a study runs) —
poll it, then dispatch.

**Anti-features (by design — not planned for):**

- **No TLS, no auth**: plain gRPC, intended for a trusted single-tenant
  network; put it behind the platform's own network isolation.
- **No client-side auto-retry of `ProcessStudy`**: the RPC is long-running and
  not idempotency-tokened; a client that times out or is killed must
  re-submit explicitly (which is safe — see purge semantics above).
- **No multi-study parallelism**: exactly one study in flight; the bounded
  queue (default depth 4) accepts ahead of time and overflows with
  `RESOURCE_EXHAUSTED`. Throughput scales by running more MAPs on more GPUs,
  not by parallel studies in one MAP.

## Layout

```
my_app/
  app.py                     # DAG composition, multi-fragment factory, scheduler
  gpu_bootstrap.py           # RMM-first bootstrap (MUST import before holoscan)
  mem_budget.py              # memory budget calculator (BudgetPlan)
  operators/
    preprocess_operator.py   # GPU preprocess (CuPy + GPU resample flag)
    slidewindow_operator.py  # one-shot model load, TTA, shape cache, release()
    postresample_operator.py # GPU resample, lowres_seg emit, release_fn hook
    ensemble_average_operator.py
    postprocess_operator.py  # CuPy connected components, exactly-once D2H
    buffer_cache.py          # shape-keyed GPU buffer caches
    gpu_zoom.py              # (provenance) discarded custom RawKernel zoom
    gpu_util.py              # app-keyed timing/NVTX helpers
  config/__init__.py         # resolve_run_model_list (reference semantics)
scripts/                     # gates + headless test suites
```

## Dependencies & environment

- Python >= 3.10 · `monai-deploy-app-sdk` · `nnunetv2` (vendored, editable —
  do **not** install from PyPI)
- Run with the project virtualenv (`source activate-env.sh`)
- GPU: NVIDIA GPU with a CUDA 13-capable driver (R580 or newer); older
  drivers fail with `cudaErrorInsufficientDriver`

| Package | Pin | Notes |
| --- | --- | --- |
| `holoscan-cu13` | `>=4.0.0,<4.3.0` | Bundles the GXF 4.x runtime (below) |
| `holoscan-cli` | `>=4.0.0,<4.3.0` | `holoscan` / `monai-deploy` CLIs |
| `cupy-cuda13x` | `>=13.6.0` | `cupy-cuda12x` must NOT coexist |
| `rmm-cu13` | `>=25.10.0` | GPU pool allocator |
| `torch` | cu130 build | CUDA 13 runtime |
| `pydicom` | `>=3.0.0` | SDK code uses the pydicom 3.x API |
| `highdicom` | `>=0.24.0` | 0.22.x is incompatible with pydicom 3.x |

The native GXF runtime that `holoscan.flow_graphs` links against
(`libgxf_rmm.so`, `libgxf_std.so`, …) is **bundled inside the `holoscan-cu13`
wheel** under `holoscan/lib/`. If you see
`ImportError: libgxf_*.so: cannot open shared object file`, the wheel
installation is incomplete — repair:

```bash
uv pip install --python <venv>/bin/python \
    --force-reinstall --no-deps "holoscan-cu13==4.2.0"
```

Runtime note: Holoscan 4.x wants a large thread stack — `ulimit -s unlimited`
(or `--ulimit stack=33554432` in Docker).

## Known limitations

- **Philips UTE-MRI validation only** — 5 studies, single acquisition
  protocol. No multi-scanner evidence exists.
- Airway is a thin 1–2 voxel structure: single-voxel boundary wobble between
  implementations is normal; judge airway quality visually, not by voxel
  counts alone.
- **2d config**: blocked on a real 2d model (wiring is generic; the pipeline
  is 3D-only).
- NOT FOR CLINICAL USE.
