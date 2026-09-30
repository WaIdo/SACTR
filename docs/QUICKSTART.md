# Working with the private SACTR snapshot

This guide describes the available code, not a finalized recipe for reproducing
the paper. Keep the original source files intact and read the
[version comparison](MANUSCRIPT_CODE_AUDIT_CN.md) before selecting an experiment.

## Inspect without starting experiments

Run from the repository root using Python 3.9 or newer, Git, and Bash:

```bash
python tools/preflight.py
```

The default check uses only the Python standard library. It checks the selected
Git payload, original source hashes, and Python/shell syntax. It does not read
datasets or checkpoints. Common credential patterns are reported by location
without printing their values. Manual review is still required before upload.

With the dependencies in `requirements.txt` already available, run:

```bash
python tools/preflight.py --cpu-smoke
```

This additionally runs the synthetic CPU unit tests and both entry points with
`--help`. It does not construct the full retrieval model, start training, score
a benchmark, or download weights. Two existing tests intentionally document
known behavior rather than assert that every configuration works. See
[validation details](VALIDATION.md).

## Dependencies

The code uses PyTorch, torchvision, NumPy, Pillow, SciPy, and tensorboardX.
`requirements.txt` lists these dependencies without claiming a historical lock
file. [Server package metadata](server_environment.txt) records the environment
observed during inspection. The tested local CPU environment is recorded in
`VALIDATION.md`. Do not replace an existing research environment just to match
this packaging check.

## Data layout and identity splits

Supply the licensed dataset separately. A supported CMShipReID layout is:

```text
CMshipReID-dataset/
├── exp/
│   ├── train_id.txt
│   ├── val_id.txt
│   └── test_id.txt
└── CMShipReID/
    ├── VIS/<identity>/<image files>
    ├── TIR/<identity>/<image files>
    └── NIR/<identity>/<image files>
```

`--cmship-root` points to the dataset root above. The image resolver also accepts
modality folders directly under that root. The split files remain under its
`exp/` directory. Identity folders use the source loader's three-digit names,
such as `001`. Split files contain comma-separated integer IDs, possibly across
lines. Preserve the original split files and actual modality folder names.

The training entry point combines the supplied training and validation IDs.
The supplied test IDs define the held-out evaluation identities. The default
`--cmship-random-split off` preserves those provided splits. Do not enable random
splitting or create replacement IDs as a workaround for missing data.

The source detects VAIS and Tri-band variants from dataset directory names.
In particular, names containing `vais`, `tri-band`, or `triband` can select
different behavior. Renaming the dataset root can therefore change execution.
The CLI still uses `--dataset cmship` for these variants. Confirm the existing
dataset and experiment configuration instead of inferring a protocol from a
new directory name.

## Selecting an existing experiment

The original `run_*.sh` scripts are historical configurations. Inspect them as
text before executing anything. Several default to training, and
`run_all_sactr.sh` can launch many training jobs. They are not safe smoke tests.
They also contain server-specific checkpoint and dataset paths.

Before a real run, resolve the following against the experiment record:

- The dataset path and original identity split files.
- `--modal-a`, `--modal-b`, and the explicit query/gallery directions.
- The original model switches and dimensions, including the selected ablation.
- The shot protocol, gallery sampling, seeds, and evaluation level.
- The training schedule and any transfer/pretrained initialization.
- For evaluation, `--model_path` and `--resume` plus the matching model settings.
- Distinct output paths so that existing checkpoints and logs are not overwritten.

Use `python train.py --help` and `python test.py --help` to inspect the actual
argument spelling. Hyphens and underscores are not interchangeable. A plain
`python train.py` or `bash run_all_sactr.sh` starts a workload, not an inspection.
No new training or evaluation command is presented here as a paper reproduction
recipe because the final version/configuration correspondence is unresolved.

## Before a Git upload

Keep data, weights, logs, credentials, and manuscript/patent documents outside
the repository. Review `git status --short`, run the preflight, and stage only
the intended source or documentation files. Review the staged diff as well.
Do not use force-add to bypass ignored payloads. The preflight inspects tracked
files and untracked files that are not ignored. It does not audit Git history or
prove that all possible sensitive content has been detected.

This repository remains private. Existing code attribution is preserved, and
no new public distribution license is granted by this snapshot.
