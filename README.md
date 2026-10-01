# SACTR

**Subspace-Augmented Cross-Token Reconstruction for Cross-Spectral Ship Re-Identification**

Zihao Wang, Lingyun Zhang, Wenxin Fang, and Junming Zhang

Hohai University

SACTR combines local cross-spectral interaction and feature reconstruction with
descriptor expansion and subspace supervision for ship re-identification.
The paper evaluates the method on CMShipReID and VAIS.

## Installation

Install compatible PyTorch and torchvision versions for your platform, then
install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data and usage

Obtain the datasets separately and preserve their original identity splits.
Datasets and trained checkpoints are not included.

See the [quick start](docs/QUICKSTART.md) for data layout, entry points, and
configuration notes. The available code has not yet been fully verified against
the paper's final experimental configuration.

## Code structure

- `model.py`, `sactr_blocks.py`, `resnet.py`: model components.
- `loss.py`: training objectives.
- `train.py`, `test.py`: training and evaluation.
- `cmship_dataset.py`, `data_loader.py`: data loading.
- `eval_metrics.py`: retrieval metrics.
- `run_*.sh`: experiment launch scripts. Update paths and review settings before use.
