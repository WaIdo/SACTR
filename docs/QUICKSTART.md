# Quick start

## Data layout

Prepare CMShipReID as follows:

```text
CMshipReID-dataset/
├── exp/
│   ├── train_id.txt
│   ├── val_id.txt
│   └── test_id.txt
└── CMShipReID/
    ├── VIS/<identity>/<images>
    ├── TIR/<identity>/<images>
    └── NIR/<identity>/<images>
```

Set `--cmship-root` to the dataset root. Identity directories use three-digit
names such as `001`. Split files contain comma-separated identity IDs.
The training loader combines training and validation identities and reserves
test identities for evaluation. Keep the original splits and leave
`--cmship-random-split off` when using them.

The loader also accepts modality directories directly under the dataset root.
VAIS and Tri-band handling depends on dataset directory names containing
`vais`, `tri-band`, or `triband`; these variants still use `--dataset cmship`.

## Training and evaluation

Inspect the supported arguments:

```bash
python train.py --help
python test.py --help
```

Use `--cmship-root`, `--modal-a`, and `--modal-b` to select data and modalities.
For evaluation, specify `--model_path` and `--resume` for the checkpoint and
use the matching model configuration and query/gallery protocol.

Review the `run_*.sh` scripts before execution. Update machine-specific paths,
confirm training and evaluation settings, and choose output directories that
do not overwrite existing results. `run_all_sactr.sh` launches multiple jobs.

## Configuration notes

The current implementation differs from the paper's final configuration in
subspace rank, orthogonality objectives, inference paths, and some training and
evaluation settings. In particular, two displacement directions cap the SES
rank at two, and reduced attention width can cause a residual shape mismatch.
The launch scripts are not verified reproduction commands for the paper's tables.

## Tests

```bash
python tools/preflight.py
python tools/preflight.py --cpu-smoke
```

The first command requires Python 3.9+, Git, and Bash. The second also requires
the scientific dependencies. These checks use syntax validation and synthetic
CPU inputs, not dataset training or benchmark evaluation. Some tests check the
known limitations above, so a passing suite does not mean those limitations
have been fixed.
