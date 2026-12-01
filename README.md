<p align="center">
<img src="https://raw.githubusercontent.com/Project-MONAI/MONAI/dev/docs/images/MONAI-logo-color.png" width="50%" alt="project-monai">
</p>

> New to MONAI Deploy? Start with the [MONAI Deploy](https://github.com/Project-MONAI/monai-deploy) main repository for the overall vision, architecture, and guidelines.

# MONAI Deploy App SDK

[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

MONAI Deploy App SDK provides a Pythonic framework and CLI tools to design, verify, and package AI-driven medical imaging applications into portable **MONAI Application Packages (MAPs)**.

## Features

- **Pythonic DAG API:** Build medical imaging inference pipelines as programmable Directed Acyclic Graphs (DAGs) powered by NVIDIA Holoscan.
- **DICOM & MONAI Ready:** Built-in operators for DICOM ingestion, series selection, volume conversion, and DICOM SEG / SR / SC output, alongside MONAI pre- and post-transforms.
- **Flexible Inference:** Out-of-the-box support for in-process PyTorch inference and remote inference via Triton Inference Server.
- **Single-Command Packaging:** Package applications into portable Docker MAP images with `monai-deploy package`, and run or debug locally with `monai-deploy run`.
- **Optional Persistent Serve Mode (`monai.deploy.serve`):** Keep models and GPU memory pools warm in VRAM behind a gRPC daemon (`CheckHealth` / `ProcessStudy`) to eliminate per-study cold-start overhead — while preserving standard batch mode in the same container image.

## Installation

Install the SDK from [PyPI](https://pypi.org/project/monai-deploy-app-sdk/):

```bash
# Default: standard batch (ephemeral) mode — no gRPC dependencies installed
pip install monai-deploy-app-sdk

# Optional: include the persistent gRPC serve runtime (monai.deploy.serve)
pip install "monai-deploy-app-sdk[serve]"
```

### Prerequisites

- **OS & Python:** Linux (Ubuntu 22.04+ / glibc 2.35+), Python 3.10–3.13.
- **GPU & CUDA:** [CUDA 13.0+](https://developer.nvidia.com/cuda-downloads) with a supported NVIDIA GPU (≥ 8 GB VRAM recommended). Built on [NVIDIA Holoscan SDK (CUDA 13)](https://pypi.org/project/holoscan-cu13/) (`holoscan-cu13` / `holoscan-cli` 4.2+ compatible) and [nvidia-nvimgcodec](https://pypi.org/project/nvidia-nvimgcodec-cu13/) for GPU-accelerated DICOM decoding.
- **CPU-only / no-GPU environments:** [CUDA 13 runtime](https://pypi.org/project/nvidia-cuda-runtime/) is still required by Holoscan; ensure its shared libraries are on `LD_LIBRARY_PATH` (e.g., `export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH`).

## Execution Modes: Batch (Ephemeral) vs. Serve (Persistent)

MAPs support two deployment models. **Batch (ephemeral) mode** is the default; **serve (persistent) mode** is opt-in for high-throughput workloads.

| | Batch (Ephemeral) Mode — Default | Serve (Persistent) Mode — Optional |
|---|---|---|
| **How it runs** | Fresh container per study: start → load weights → infer → write outputs → exit | Long-lived gRPC daemon: models & GPU pools stay warm in VRAM across studies |
| **Best for** | One-off studies, strict per-study container isolation, standard workflows | High-throughput pipelines with large models (e.g., 5-fold nnU-Net, multi-part TotalSegmentator) where cold-starts add 20–30+ s per study |
| **Install extra** | None (`monai-deploy-app-sdk`) | `[serve]` (`monai-deploy-app-sdk[serve]`) |
| **Container compatibility** | Batch only | **Dual-mode:** the same MAP image runs in both batch (`-i`/`-o`) and serve (`serve`) modes |

### What Serve Mode Adds (`monai.deploy.serve`)

- **Zero reload overhead:** Models load once at daemon boot; subsequent studies pay inference time only.
- **Standardized gRPC interface:** `CheckHealth` (liveness/readiness + loaded model metadata, fast even while busy) and `ProcessStudy` (paths-only unary RPC with typed error codes).
- **Production safety built in:** Serial one-study-at-a-time admission with a bounded FIFO queue, private `0700` per-study scratch directories, atomic same-filesystem output publishing (killed runs never leave partial outputs), and bounded in-process crash recovery.

## Getting Started

See the full [User Guide](https://project-monai.github.io/deploy.html) and [Getting Started](https://project-monai.github.io/deploy.html#getting-started) docs, or run an example MAP locally in a few commands:

```bash
git clone https://github.com/Project-MONAI/monai-deploy-app-sdk.git
cd monai-deploy-app-sdk

# Run an example locally (batch mode)
pip install matplotlib Pillow scikit-image
python examples/apps/simple_imaging_app/app.py \
  -i examples/apps/simple_imaging_app/input/brain_mr_input.jpg -o output

# Package into a MAP container image (platform/GPU suffix is appended to the tag)
monai-deploy package examples/apps/simple_imaging_app \
  -c examples/apps/simple_imaging_app/app.yaml \
  -t simple_app:latest --platform x86_64

# Run the packaged MAP
mkdir -p input && cp examples/apps/simple_imaging_app/input/brain_mr_input.jpg input/
monai-deploy run simple_app-x64-workstation-dgpu-linux-amd64:latest -i input -o output
```

For dual-mode (batch + serve) MAPs, launch the same image with `serve` to start the gRPC daemon (see each example's README for full build, batch, and serve test instructions).

## Examples & Tutorials

Browse all examples in [`examples/apps`](examples/apps) (or the [Examples docs](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/examples.html)):

**Batch (ephemeral) MAPs:**
- [`simple_imaging_app`](examples/apps/simple_imaging_app) — minimal image-processing pipeline
- [`mednist_classifier_monaideploy`](examples/apps/mednist_classifier_monaideploy) — MedNIST classification
- [`ai_spleen_seg_app`](examples/apps/ai_spleen_seg_app), [`ai_livertumor_seg_app`](examples/apps/ai_livertumor_seg_app), [`ai_unetr_seg_app`](examples/apps/ai_unetr_seg_app) — 3D CT segmentation
- [`dicom_series_to_image_app`](examples/apps/dicom_series_to_image_app), [`ai_remote_infer_app`](examples/apps/ai_remote_infer_app) — DICOM loading & Triton remote inference
- [`cchmc_nnunet_fifteen_ckpt_app`](examples/apps/cchmc_nnunet_fifteen_ckpt_app) — reference Python-wrapper 15-checkpoint nnU-Net MAP

**Dual-mode (batch + persistent serve) MAPs:**
- [`cchmc-tcv-fast`](examples/apps/cchmc-tcv-fast) — Thoracic CT cardiac + lung nnU-Net MAP (DICOM SEG, SR, SC)
- [`totalsegmentator-fast`](examples/apps/totalsegmentator-fast) — Multi-part TotalSegmentator CT MAP (DICOM SEG, SR)
- [`cchmc-nnunet-fast`](examples/apps/cchmc-nnunet-fast) — Holoscan-native GPU-accelerated UTE-MRI pulmonary 15-checkpoint nnU-Net MAP (DICOM SEG, SR, SC)

**Tutorials:**
1. [Creating a simple image processing app](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/simple_app.html)
2. [Creating a MedNIST Classifier app](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/mednist_app.html) ([video](https://www.youtube.com/watch?v=WwjilJFHuU4))
3. [Creating a Segmentation app](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/segmentation_app.html)
4. [Creating a Segmentation app with Clara Viz](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/segmentation_clara-viz_app.html)
5. [Creating a Segmentation app consuming a MONAI Bundle](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/monai_bundle_app.html)

## Citation

If you use MONAI in your research, please cite our paper: [arXiv:2212.14177](https://arxiv.org/abs/2212.14177).

## Contributing & Community

- **Contributing:** See the [contributing guidelines](https://github.com/Project-MONAI/monai-deploy/blob/main/CONTRIBUTING.md).
- **Meetings:** Join the weekly MONAI Deploy App SDK meetings ([calendar](https://calendar.google.com/calendar/u/0/embed?src=c_954820qfk2pdbge9ofnj5pnt0g@group.calendar.google.com&ctz=America/New_York) · [notes](https://docs.google.com/document/d/1viIh3vyP6_gZBKcnu7gb8fU0tm9aWBOcKCMGezIWNQw/edit#)).
- **Discussion:** [GitHub Discussions](https://github.com/Project-MONAI/monai-deploy-app-sdk/discussions) · [MONAI Slack](https://forms.gle/QTxJq3hFictp31UM9) · [@ProjectMONAI](https://twitter.com/ProjectMONAI).

## Links

- [Website](https://project-monai.github.io/) · [User Guide](https://project-monai.github.io/deploy.html) · [API Docs](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/modules/index.html)
- [Source](https://github.com/Project-MONAI/monai-deploy-app-sdk) · [Issues](https://github.com/Project-MONAI/monai-deploy-app-sdk/issues) · [Wiki](https://github.com/Project-MONAI/monai-deploy-app-sdk/wiki) · [CI Status](https://github.com/Project-MONAI/monai-deploy-app-sdk/actions) · [PyPI](https://pypi.org/project/monai-deploy-app-sdk)
