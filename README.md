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

## Training

Run the following commands in Bash from the repository root. Set the dataset
path and GPU index for your machine. These are usage examples for the available
implementation, not verified commands for reproducing the paper's tables.

First select **one** dataset configuration.

CMShipReID, visible–thermal retrieval:

```bash
SACTR_DATA_ROOT="/path/to/CMshipReID-dataset"
SACTR_A=vis
SACTR_B=tir
SACTR_SIZE=224
SACTR_TAG=cmship
SACTR_RUN="./outputs/cmship_vis-tir_seed0"
SACTR_GPU=0
```

Alternatively, VAIS, visible–LWIR retrieval after the preparation above:

```bash
SACTR_DATA_ROOT="/path/to/VAIS-ReID"
SACTR_A=vis
SACTR_B=lwir
SACTR_SIZE=128
SACTR_TAG=cmship_vais
SACTR_RUN="./outputs/vais_vis-lwir_seed0"
SACTR_GPU=0
```

For either configuration, start training:

```bash
python train.py \
  --dataset cmship --cmship-root "$SACTR_DATA_ROOT" \
  --modal-a "$SACTR_A" --modal-b "$SACTR_B" \
  --eval-directions forward,backward --cmship-random-split off \
  --img_w "$SACTR_SIZE" --img_h "$SACTR_SIZE" \
  --batch-size 6 --num_pos 4 --test-batch 4 \
  --optim adam --lr 0.001 --epochs 100 --seed 0 --gpu "$SACTR_GPU" \
  --baseline_mode full --ctm_dim 0 \
  --shot-list multi --multi_query off --gallery_shot_per_cam 0 --eval_level image \
  --model_path "$SACTR_RUN/checkpoints/" \
  --log_path "$SACTR_RUN/logs/" --vis_log_path "$SACTR_RUN/tensorboard/"
```

Other model and loss settings use the entry-point defaults. This example uses
all gallery images and evaluates both retrieval directions. For CMShipReID
VIS–NIR or TIR–NIR, change `SACTR_A`, `SACTR_B`, and `SACTR_RUN` before
training. Use a new output directory for each run.

## Evaluation

After training finishes, evaluate its final checkpoint in the same shell with
the same dataset configuration:

```bash
SACTR_CHECKPOINT="${SACTR_TAG}_${SACTR_A}-${SACTR_B}_sactr_p4_n6_lr_0.001_seed_0_adam_last.t"
python test.py \
  --dataset cmship --cmship-root "$SACTR_DATA_ROOT" \
  --modal-a "$SACTR_A" --modal-b "$SACTR_B" \
  --eval-directions forward,backward \
  --img_w "$SACTR_SIZE" --img_h "$SACTR_SIZE" \
  --ctm_dim 0 --test-batch 4 --gpu "$SACTR_GPU" \
  --shot-list multi --multi_query off --gallery_shot_per_cam 0 --eval_level image \
  --model_path "$SACTR_RUN/checkpoints/" --resume "$SACTR_CHECKPOINT" \
  --log_path "$SACTR_RUN/logs/"
```

This reports retrieval metrics in both directions. To evaluate another
checkpoint, set `SACTR_CHECKPOINT` to its filename and match its training
configuration, including modality names and image size. In older prepared
VAIS data, `NIR` may be a directory alias for infrared images; use `nir`
instead of `lwir` only when it matches those directories and the checkpoint.
VAIS infrared imagery is LWIR, not near-infrared.

See `python train.py --help`, `python test.py --help`, and the
[configuration notes](docs/QUICKSTART.md#configuration-notes) for additional
options and current implementation limitations.
