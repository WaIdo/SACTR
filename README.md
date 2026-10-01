# SACTR

Code for **SACTR: Subspace-Augmented Cross-Token
Reconstruction for Cross-Spectral Ship Re-Identification**.

**Authors:** Zihao Wang, Lingyun Zhang, Wenxin Fang, and Junming Zhang.

## Overview

SACTR studies cross-spectral ship re-identification by combining local feature
interaction and reconstruction with descriptor expansion and subspace
supervision. The repository contains model components, training and evaluation
entry points, and data-processing utilities.

See the [usage and data-layout guide](docs/QUICKSTART.md) for setup details.

## Repository structure

- `model.py`, `sactr_blocks.py`, `resnet.py`, and `loss.py` contain the model,
  attention/reconstruction modules, backbone, and losses.
- `train.py` and `test.py` are the training and evaluation entry points.
- `cmship_dataset.py`, `data_loader.py`, `eval_metrics.py`, `utils.py`, and
  `random_erasing.py` provide data handling, metrics, and supporting utilities.
- `run_*.sh` contains existing experiment configurations. Review dataset paths,
  checkpoint paths, and arguments before running a script.
- `tests/` contains synthetic CPU tests and repository-check tests.
- `tools/preflight.py` checks Python/shell syntax and source-file integrity.

## Environment

Install compatible PyTorch and torchvision versions for your platform, followed
by the dependencies in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Dependency versions are not pinned to a verified reproduction environment.
Available validation details are recorded in [VALIDATION.md](docs/VALIDATION.md).

## Data preparation

Datasets and trained checkpoints are not included. Obtain the datasets under
their respective access and licensing terms. Follow the
[data-layout guide](docs/QUICKSTART.md#data-layout-and-identity-splits), including
the original identity split files under `exp/`. Preserve the supplied train,
validation, and test splits.

## Usage

Inspect the supported training and evaluation arguments:

```bash
python train.py --help
python test.py --help
```

Before running an experiment, set the dataset and checkpoint paths and confirm
the modality pair, query/gallery direction, model configuration, and evaluation
protocol. Existing launch scripts contain machine-specific paths and should
not be run unchanged.

Run the offline repository checks:

```bash
python tools/preflight.py
# Optional synthetic CPU checks after installing the dependencies.
python tools/preflight.py --cpu-smoke
```

The default check requires Python 3.9 or newer, Git, and Bash. These checks do
not start training, evaluate benchmark results, or download pretrained weights.

## Reproducibility notes

The correspondence between this code version and the manuscript's final
experimental configuration has not yet been fully verified. Known differences
in SES rank, orthogonality objectives, inference execution, and evaluation
settings are documented in the
[implementation comparison](docs/MANUSCRIPT_CODE_AUDIT_CN.md). Passing the
repository checks does not establish reproduction of the reported results.
