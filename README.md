# SACTR

**Subspace-Augmented Cross-Token Reconstruction for Cross-Spectral Ship Re-Identification**

Zihao Wang, Lingyun Zhang, Wenxin Fang, and Junming Zhang

SACTR combines local cross-spectral interaction and feature reconstruction with
descriptor expansion and subspace supervision for ship re-identification.
The paper evaluates the method on CMShipReID and VAIS.

## Installation

Training requires an NVIDIA GPU and a CUDA-compatible PyTorch installation.
Install a compatible PyTorch/torchvision pair for your system, then run:

```bash
git clone https://github.com/WaIdo/SACTR.git
cd SACTR
python -m pip install -r requirements.txt
```

The model uses ImageNet-pretrained ResNet-50 weights, which are downloaded on
first use if they are not already cached.

## Datasets

- **CMShipReID (VIS, NIR, TIR).** See the
  [dataset paper](https://doi.org/10.1109/JSTARS.2025.3557509).
  For dataset access, contact its corresponding author, Long Gao, at
  [gaolong2017@foxmail.com](mailto:gaolong2017@foxmail.com), and request the
  images, identity annotations, and original splits. A working public download
  URL has not been verified.
- **VAIS (visible and LWIR).** Follow the **Dataset** link beside the VAIS paper
  on [Mabel Zhang's publication page](https://mabelzhang.wordpress.com/publications/).
  If that hosting link is unavailable, contact the dataset authors through that
  page. See the [original paper](https://openaccess.thecvf.com/content_cvpr_workshops_2015/W05/html/Zhang_VAIS_A_Dataset_2015_CVPR_paper.html)
  for annotations and acquisition details.

Datasets and trained checkpoints are not redistributed here. Follow each
provider's terms and cite the dataset papers.

### Data preparation

The loader expects images grouped by modality and vessel identity:

```text
CMshipReID-dataset/
├── exp/
│   ├── train_id.txt
│   ├── val_id.txt
│   └── test_id.txt
└── CMShipReID/
    ├── VIS/001/<images>
    ├── NIR/001/<images>
    └── TIR/001/<images>
```

Use three-digit identity directories and comma-separated integer IDs in the
split files. Modality directories may also sit directly under the dataset root.
Preserve the experiment's identity mapping and splits. The training loader
combines training and validation identities and holds out the test identities.

For VAIS, organize the visible and infrared crops by **vessel identity**, not
the six ship categories, and provide the matching Re-ID split files under
`exp/`. Use a root name containing `vais`, such as `VAIS-ReID/`, with
`VIS/` and `LWIR/` directories. The raw VAIS download is not a ready-to-run
Re-ID directory, and this repository does not include a conversion script or
the paper-specific identity mapping and split files.

## Code

| Path | Content |
| --- | --- |
| `sactr_v2/model.py` | Network: one stem per modality, shared ResNet-50 trunk with MFA after stages 1–3, CTM and CTQ at stage 3, residual descriptor, ShiftExpand |
| `sactr_v2/modules.py` | CTM, CTQ and ShiftExpand |
| `sactr_v2/losses.py` | Identification, triplet, locality, XRA, center, Gram and SES losses |
| `sactr_v2/train.py` | Training and evaluation entry point |
| `sactr_v2/evaluate.py` | Evaluation protocol and three-view score |
| `sactr_v2/tests/run_checks.py` | Checks of losses, gradient routing and evaluation |
| `mfa.py` | MFA block of DEEN |
| `resnet.py`, `data_loader.py`, `cmship_dataset.py`, `utils.py`, `eval_metrics.py`, `random_erasing.py` | Backbone and data utilities |

The defaults of `sactr_v2/train.py` follow the configuration in Appendix A of
the paper. The XRA reconstruction targets are held constant by a
stop-gradient, as in Eqs. (8)–(9) of the paper.

## Training and evaluation

Run the commands from the repository root. Each run trains one sensor pair,
evaluates it in both retrieval directions, and writes its results to `--out`.

CMShipReID, visible–thermal retrieval (224×224 input, 90 epochs, learning rate
multiplied by 0.1 at epochs 40 and 70):

```bash
python sactr_v2/train.py \
  --cmship-root /path/to/CMshipReID-dataset \
  --modal-a vis --modal-b tir \
  --seed 0 --out outputs/cmship_vis-tir_seed0
```

For VIS–NIR use `--modal-a vis --modal-b nir`, and for TIR–NIR use
`--modal-a tir --modal-b nir`.

VAIS, visible–LWIR retrieval (128×128 input, locality radius 2, 120 epochs):

```bash
python sactr_v2/train.py \
  --cmship-root /path/to/VAIS-ReID \
  --modal-a vis --modal-b lwir --img_w 128 --img_h 128 --r_loc 2 \
  --epochs 120 --seed 0 --out outputs/vais_vis-lwir_seed0
```

If the infrared directory of the prepared VAIS data is named `NIR`, use
`--modal-b nir`. The paper reports means over independent runs with different
seeds. The controls added in the revision use a shorter schedule,
`--epochs 70 --lr_steps 20 60`.

### Evaluation

Evaluation runs every `--eval_every` epochs and after the last epoch. All
images of the query sensor serve as queries. The gallery holds one randomly
drawn image per test identity, and each score averages ten galleries drawn
with fixed seeds (`--gallery_shot_per_cam 1 --gallery_repeats 10
--gallery_seed 0`). Metrics on the full gallery are reported as `full_*`.

Each result is given for two test-time rules. `self` evaluates CTM and CTQ on
the stage-3 map of the image being encoded (Section 3.4 of the paper).
`bypass` skips them (Appendix B.6).

A run directory contains `args.json`, `metrics.jsonl` (one line per epoch,
direction and rule), `train_log.jsonl`, `per_query_last.npz` and the final
checkpoint `last.pt`.

### Ablation options

| Option | Effect |
| --- | --- |
| `--no_ctm_attn` | Remove CTM attention |
| `--no_ctq` | Remove CTQ |
| `--no_xra` | Remove XRA |
| `--no-xra_detach_target` | Let the XRA loss propagate through its targets |
| `--no_stopgrad` | Let the metric losses reach the refined maps through the residual descriptor |
| `--M 0 --delta 0` | Remove ShiftExpand and the residual descriptor |
| `--no_ses` | Remove the SES losses |
| `--r`, `--svd_eps` | SES rank and SVD perturbation |
| `--lam_corr 0` | Remove the Gram term |
| `--gram_form {signed,abs,sqcos}` | Form of the Gram term |

The MFA backbone corresponds to
`--no_ctm_attn --no_ctq --no_xra --M 0 --delta 0`. See
`python sactr_v2/train.py --help` for all options.

## Checks

```bash
python sactr_v2/tests/run_checks.py --only 1,2,3,4,5,6,7
```

These checks run on the CPU with random inputs. Checks 8 and 9 also need the
CMShipReID data, given by the environment variable `SACTR_DATA_ROOT`.
