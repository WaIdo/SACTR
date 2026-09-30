# SACTR

Private source snapshot for **SACTR: Subspace-Augmented Cross-Token
Reconstruction for Cross-Spectral Ship Re-Identification**.

Authors, in manuscript order: Zihao Wang, Lingyun Zhang, Wenxin Fang,
Ping Jia, Chi Zhang, and Junming Zhang.

## Status

This repository preserves the executable files from the server's
`SACTR_documented` directory, rechecked against AutoDL on 2026-09-30. All twenty
original files still match the server by SHA-256. The Python files
and original shell launchers are copied without algorithm or parameter changes.
This is a **private version-audit snapshot**, not a claim that this snapshot
reproduces the current manuscript's results. Read
[the manuscript/code comparison](docs/MANUSCRIPT_CODE_AUDIT_CN.md) before
using it as a journal code supplement.

The available snapshot has unresolved differences from the manuscript in SES
rank, orthogonality objectives, inference execution, and evaluation settings.
Its correspondence to the final experiment version has not been established.
These differences have not been silently patched. No training or benchmark
experiment was launched during packaging, and no reported research results
were altered.

Start with the [usage and data-layout guide](docs/QUICKSTART.md). The latest
[AutoDL recheck record](docs/AUTODL_SYNC_20260930.md) documents the source
selection and excluded files. Repository visibility remains **private**.

## Included files

- `model.py`, `sactr_blocks.py`, `resnet.py`, and `loss.py` contain the model,
  attention/reconstruction modules, backbone, and losses.
- `train.py` and `test.py` are the original training and evaluation entry points.
- `cmship_dataset.py`, `data_loader.py`, `eval_metrics.py`, `utils.py`, and
  `random_erasing.py` provide data handling, metrics, and supporting utilities.
- The nine `run_*.sh` files preserve historical launch configurations. They
  contain server-specific paths and are not validated journal-reproduction
  recipes. Review their arguments before running them.
- `tests/test_snapshot.py` checks syntax and small synthetic CPU cases, including
  assertions that document the two-direction rank cap and a known reduced-width
  attention error. These tests do not use a benchmark, checkpoint, or GPU.
- `docs/SOURCE_SHA256.txt` records hashes of the twenty original code files.
- `tools/preflight.py` provides offline packaging checks for syntax, source
  preservation, prohibited payloads, and common credential patterns.
- `tests/test_preflight.py` tests the packaging checks using disposable fixtures.

Datasets, train/test image collections, checkpoints, logs, cached bytecode,
patent documents, manuscript files, and credentials are deliberately excluded.
Dataset licenses and distribution permissions must be respected independently.
No new license grant has been added to this private snapshot. Existing source
attributions and comments have been preserved.

## Environment and inspection

Use a compatible PyTorch/torchvision installation for your platform, then install
the dependencies listed in `requirements.txt`. Package versions observed on the
server are in [server_environment.txt](docs/server_environment.txt); these are
not represented as a frozen environment for the paper's experiments.
Completed inspection results and their limits are in
[VALIDATION.md](docs/VALIDATION.md).

From the repository root, safe inspection commands are:

```bash
python tools/preflight.py
# Optional: requires the scientific dependencies, but uses only synthetic CPU inputs.
python tools/preflight.py --cpu-smoke
```

The default preflight needs Python 3.9 or newer, Git, and Bash. It does not import
PyTorch. Neither command starts training, evaluates a checkpoint, or downloads
pretrained weights. A passed check is not a guarantee that all secrets have
been detected or that an experiment is reproducible.

The entry points expect data prepared in the layout handled by
`cmship_dataset.py`, including the dataset's identity split files under `exp/`.
No split files were fabricated or regenerated. Supply the original licensed
dataset separately. Do not replace held-out splits to make the scripts run.

The legacy launchers include absolute checkpoint paths and some transfer
initialization settings. Do not run them unchanged on another machine or treat
their defaults as the current manuscript's finalized settings.
