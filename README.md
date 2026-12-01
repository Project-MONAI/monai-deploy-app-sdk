<p align="center">
<img src="https://raw.githubusercontent.com/Project-MONAI/MONAI/dev/docs/images/MONAI-logo-color.png" width="50%" alt='project-monai'>
</p>

💡 If you want to know more about MONAI Deploy WG vision, overall structure, and guidelines, please read [MONAI Deploy](https://github.com/Project-MONAI/monai-deploy) main repo first.

# MONAI Deploy App SDK
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)


MONAI Deploy App SDK offers a framework and associated tools to design, develop and verify AI-driven applications in the healthcare imaging domain.

## Features

- Build medical imaging inference applications using a flexible, extensible & usable Pythonic API
- Easy management of inference applications via programmable Directed Acyclic Graphs (DAGs)
- Built-in operators to load DICOM data to be ingested in an inference app
- Out-of-the-box support for in-proc PyTorch based inference, as well as remote inference via Triton Inference Server
- Easy incorporation of MONAI based pre and post transformations in the inference application
- Package inference application with a single command into a portable MONAI Application Package
- Locally run and debug your inference application using App Runner

## User Guide

User guide is available at [project-monai.github.io](https://project-monai.github.io/deploy.html).

## Citation

If you have used MONAI in your research, please cite us! The citation can be exported from: [https://arxiv.org/abs/2212.14177](https://arxiv.org/abs/2212.14177).

## Installation

To install [the current release](https://pypi.org/project/monai-deploy-app-sdk/) for standard **batch (ephemeral) mode** MAPs:

```bash
pip install monai-deploy-app-sdk
```

To also include the optional **persistent gRPC serve mode** runtime (`monai.deploy.serve`), install with the `[serve]` extra:

```bash
pip install "monai-deploy-app-sdk[serve]"
```

Batch-only installs do not pull in `grpcio`, `protobuf`, or `nvidia-ml-py`.

### Prerequisites

- This SDK depends on [NVIDIA Holoscan SDK (CUDA 13)](https://pypi.org/project/holoscan-cu13/) for its core implementation as well as its CLI, hence inherits its prerequisites, e.g. Ubuntu 22.04 with glibc 2.35+ (see output of ldd --version) and CUDA Runtime 13.0 or above. It is important to note that `holoscan-cu13` and `holoscan-cli` up to version 4.2 are compatible.
- Key runtime dependencies also include [nvidia-nvimgcodec](https://pypi.org/project/nvidia-nvimgcodec-cu13/) and its own dependencies for GPU-accelerated DICOM image decoding.
- [CUDA 13.0](https://developer.nvidia.com/cuda-downloads) or above is required along with a supported NVIDIA GPU with at least 8GB of video RAM.
- If inference is not used in an example application and a GPU is not installed, at least [CUDA 13 runtime](https://pypi.org/project/nvidia-cuda-runtime/) is required, as this is one of the requirements of Holoscan SDK. In addition, the `LD_LIBRARY_PATH` must be set to include the installed shared library, e.g. in a Python 3.10 env, ```export LD_LIBRARY_PATH=`pwd`/.venv/lib/python3.10/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH```
- Python: 3.10 to 3.13

## Getting Started

Getting started guide is available at [here](https://project-monai.github.io/deploy.html#getting-started).

```bash
pip install monai-deploy-app-sdk

# Clone monai-deploy-app-sdk repository for accessing examples.
git clone https://github.com/Project-MONAI/monai-deploy-app-sdk.git
cd monai-deploy-app-sdk

# Install necessary dependencies for simple_imaging_app
pip install matplotlib Pillow scikit-image

# Execute the app locally
python examples/apps/simple_imaging_app/app.py -i examples/apps/simple_imaging_app/input/brain_mr_input.jpg -o output

# Package app (creating MAP Docker image), using `-l DEBUG` option to see progress.
# Also please note that postfix will be added to user supplied tag for identifying CPU architecture and GPU type etc.
monai-deploy package examples/apps/simple_imaging_app -c examples/apps/simple_imaging_app/app.yaml -t simple_app:latest --platform x86_64 -l DEBUG

# Run the app with docker image and an input file locally
## Copy a test input file to 'input' folder
mkdir -p input && rm -rf input/*
cp examples/apps/simple_imaging_app/input/brain_mr_input.jpg input/
## Launch the app
monai-deploy run simple_app-x64-workstation-dgpu-linux-amd64:latest -i input -o output
```

### [Tutorials](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/index.html)

Tutorials are provided to help getting started with the App SDK, to name but a few below.

#### [1) Creating a simple image processing app](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/simple_app.html)

#### [2) Creating MedNIST Classifier app](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/mednist_app.html)

- [MedNIST Classification Example](https://www.youtube.com/watch?v=WwjilJFHuU4)

#### [3) Creating a Segmentation app](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/segmentation_app.html)

#### [4) Creating a Segmentation app including visualization with Clara Viz](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/segmentation_clara-viz_app.html)

#### [5) Creating a Segmentation app consuming a MONAI Bundle](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/tutorials/monai_bundle_app.html)

## Execution Modes: Batch (Ephemeral) vs. Serve (Persistent)

MONAI Application Packages (MAPs) support two deployment models:

### Batch (Ephemeral) Mode — Default

Batch (ephemeral) mode is the standard way MAPs are built and executed. Each study launches a fresh container, loads the model weights into GPU memory, runs inference on one input folder, writes the outputs, and exits.

- **Best for:** infrequent or one-off studies, strict per-study container isolation, and existing MONAI Deploy workflows.
- **No extra dependencies:** works out of the box with `pip install monai-deploy-app-sdk`.
- **Example batch MAPs:**
  - [`examples/apps/simple_imaging_app`](examples/apps/simple_imaging_app)
  - [`examples/apps/ai_spleen_seg_app`](examples/apps/ai_spleen_seg_app)
  - [`examples/apps/ai_livertumor_seg_app`](examples/apps/ai_livertumor_seg_app)
  - [`examples/apps/mednist_classifier_monaideploy`](examples/apps/mednist_classifier_monaideploy)
  - [`examples/apps/cchmc_nnunet_fifteen_ckpt_app`](examples/apps/cchmc_nnunet_fifteen_ckpt_app)

### Serve (Persistent) Mode — Optional (`monai.deploy.serve`)

For high-throughput clinical or research pipelines, cold-starting a container and reloading multi-gigabyte deep learning weights (such as 5-fold nnU-Net ensembles or multi-part TotalSegmentator models) on every study adds tens of seconds of overhead per case.

**Serve mode** (`pip install "monai-deploy-app-sdk[serve]"`) keeps the MAP running as a persistent gRPC daemon inside the Holoscan graph with models warm in GPU VRAM:

- **Eliminates cold-start latency:** models and GPU memory pools stay loaded across studies.
- **Dual-mode by design:** every serve-capable MAP built with `monai.deploy.serve` can still be run in standard **batch (ephemeral) mode** (`-i <in> -o <out>`) *or* launched as a persistent **serve daemon** (`serve`) from the **exact same container image**.
- **Production-ready safety:** exposes `CheckHealth` and `ProcessStudy` gRPC endpoints, enforces one-study-at-a-time serial admission with a bounded queue, isolates per-study scratch in private `0700` directories, publishes outputs atomically via same-filesystem `os.rename`, and supports bounded in-process crash recovery.
- **Example dual-mode (batch + serve) MAPs:**
  - [`examples/apps/cchmc-tcv-fast`](examples/apps/cchmc-tcv-fast) — Thoracic CT cardiac + lung nnU-Net MAP (SEG, SR, SC)
  - [`examples/apps/totalsegmentator-fast`](examples/apps/totalsegmentator-fast) — Multi-part TotalSegmentator CT MAP (SEG, SR)
  - [`examples/apps/cchmc-nnunet-fast`](examples/apps/cchmc-nnunet-fast) — Pediatric UTE-MRI pulmonary 15-checkpoint nnU-Net MAP (SEG, SR, SC)

### [Examples](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/getting_started/examples.html)

<https://github.com/Project-MONAI/monai-deploy-app-sdk/tree/main/examples/apps> has example apps that you can see, to name but a few

- simple_imaging_app
- ai_livertumor_seg_app
- ai_spleen_seg_app
- ai_unetr_seg_app
- dicom_series_to_image_app
- mednist_classifier_monaideploy
- ai_remote_infer_app


## Contributing

For guidance on making a contribution to MONAI Deploy App SDK, see the [contributing guidelines](https://github.com/Project-MONAI/monai-deploy/blob/main/CONTRIBUTING.md).

## Community

To participate, please join the MONAI Deploy App SDK weekly meetings on the [calendar](https://calendar.google.com/calendar/u/0/embed?src=c_954820qfk2pdbge9ofnj5pnt0g@group.calendar.google.com&ctz=America/New_York) and review the [meeting notes](https://docs.google.com/document/d/1viIh3vyP6_gZBKcnu7gb8fU0tm9aWBOcKCMGezIWNQw/edit#).

Join the conversation on Twitter [@ProjectMONAI](https://twitter.com/ProjectMONAI) or join our [Slack channel](https://forms.gle/QTxJq3hFictp31UM9).

Ask and answer questions over on [MONAI Deploy App SDK's GitHub Discussions tab](https://github.com/Project-MONAI/monai-deploy-app-sdk/discussions).

## Links

- Website: <https://project-monai.github.io/>
- API documentation: <https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/stable/modules/index.html>
- Code: <https://github.com/Project-MONAI/monai-deploy-app-sdk>
- Project tracker: <https://github.com/Project-MONAI/monai-deploy-app-sdk/projects>
- Issue tracker: <https://github.com/Project-MONAI/monai-deploy-app-sdk/issues>
- Wiki: <https://github.com/Project-MONAI/monai-deploy-app-sdk/wiki>
- Test status: <https://github.com/Project-MONAI/monai-deploy-app-sdk/actions>
- PyPI package: <https://pypi.org/project/monai-deploy-app-sdk>
