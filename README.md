# STEM2M — Morphology Prediction

3D point-cloud prediction of nanoparticle **morphology** from a single HAADF (high-angle annular dark-field) STEM image. A diffusion model (PVCNN++ backbone) generates the 3D morphology, conditioned on features extracted from the HAADF image by a U-Net-based projection model.

> **Note:** This repository was cleaned up and packaged from the original research code with the help of [Claude Code](https://claude.com/claude-code). If something does not work or the results do not match the paper, please reach out to **haoel@dtu.dk**.

## Overview

The pipeline has five components. Steps 4 and 5 are required to reproduce the paper results:

1. **Projection model** (`ModernUNet`) — predicts a per-pixel thickness map and intermediate encoder/decoder features from a HAADF image.
2. **Conditioning** — projects 3D point candidates onto the image plane and samples the U-Net's feature maps at those projected locations to build per-point conditioning vectors.
3. **Diffusion model** (`PVCNN2`) — a point-voxel CNN trained as a DDPM to denoise 3D point clouds conditioned on the per-point features from step 2. Produces the *coarse* structure.
4. **Refinement model** (`PVCNN2`, same architecture) — a single forward pass at `t = 0` on the conditioned coarse structure that predicts the residual to subtract. It is initialized from the diffusion model and trained on synthetically perturbed ground-truth structures.
5. **Test-time optimization** — moves only z (x/y are fixed by the image) with SGD to minimize the variance of k-nearest-neighbour distances (k = 2, 4, 8, 16), plus a fidelity term that keeps the structure close to the refined one. Uses no ground truth.

Steps 3–5 live in [`mar/models/refinement.py`](mar/models/refinement.py).

Two more networks supply the inputs that are not known for an experimental image: a **size estimator** (number of Pt atoms) and a **center-of-mass (CoM) estimator** (particle position). For the simulated dataset, the atom count comes from the ground truth and the CoM is stored in the file. [`predict.py`](predict.py) runs everything from an image alone. See [Auxiliary models](#auxiliary-models).

## Repository layout

```
.
├── main.py                      # Hydra entry point (train | test | train_refinement | test_refinement)
├── predict.py                   # image -> 3D structure, no ground truth or dataset needed
├── train_auxiliary.py           # train the projection model, CoM estimator and size estimator
├── inference.py                 # coarse diffusion samples vs. ground truth, sampler experiments
├── config/config.yaml           # Hydra configuration
├── regenerate_sim_data.py       # Script that produced the contiguous HDF5 layout
├── requirements.txt
├── mar/
│   ├── data/                    # MorphologyDataset + dataloaders
│   │   ├── exp/                 # 5 example experimental HAADF images (.npz, 128x128)
│   │   └── exp_info.pkl         # pixel size, particle id, ... of the experimental images
│   ├── models/
│   │   ├── modern_unet.py            # U-Net projection model
│   │   ├── resnet_size_estimator.py  # ResNet18 size estimator
│   │   ├── com_estimator.py          # U-Net center-of-mass estimator
│   │   ├── cyclegan.py               # CycleGAN generator (clean -> experimental-looking)
│   │   ├── multislice_surrogate.py   # 3D U-Net surrogate for multislice simulation
│   │   ├── train.py                  # diffusion model training loops
│   │   ├── train_refinement.py       # refinement model training
│   │   ├── refinement.py             # coarse sampling, refinement, test-time optimization
│   │   ├── evaluate.py               # full-pipeline evaluation (test_refinement)
│   │   ├── test.py                   # inference / visualization
│   │   └── pvcnn/                    # PVCNN++ diffusion backbone
│   └── utils/                   # diffusion utils, helpers, conditioning, viz, RDF loss
└── .gitignore
```

## Dataset and weights

The dataset and the best-performing checkpoint for each model component are hosted on HuggingFace:

> **Dataset & weights:** [Stemson-AI/Morphology_Prediction](https://huggingface.co/datasets/Stemson-AI/Morphology_Prediction)

### Recommended layout

```
.
├── data/
│   └── morphology_prediction.h5         # contiguous HDF5 dataset
└── weights/
    ├── best_pc_model.pt                              # diffusion model (PVCNN2)
    ├── refinement_model.pt                           # refinement model (PVCNN2)
    ├── particle_thickness_predictor_250k_CycleGAN.pt # projection model (ModernUNet) — for haadf_gan
    ├── size_estimator_250k_CycleGAN.pt               # size estimator
    ├── CoM_250k_CycleGAN.pt                          # CoM estimator — for haadf_gan
    ├── CycleGAN_generator_weights.pth                # optional, see "Auxiliary models"
    └── multislice_surrogate.pth                      # optional, see "Auxiliary models"
```

`config/config.yaml` ships with paths preset to this layout (relative to the repository root). If your files live elsewhere, override the paths on the command line, e.g.:

```bash
python main.py data.dataset_path=<path/to/morphology_prediction.h5> \
  model.pc_model.pretrained_path=<path/to/best_pc_model.pt> \
  model.refinement_model.pretrained_path=<path/to/refinement_model.pt> \
  model.projection_model.pretrained_path=<path/to/particle_thickness_predictor_250k_CycleGAN.pt>
```

 Both `data/` and `weights/` are gitignored. Paths are resolved through `hydra.utils.to_absolute_path` so they keep working under Hydra's `chdir: true`.

**Switching projection model for `haadf_norm` images** — the default image type and all released weights are for `haadf_gan`. Clean `haadf_norm` images need their own projection model, `particle_thickness_predictor_250k.pt`, which is not in the HuggingFace repository at the moment. With that file, override on the CLI:

```bash
python main.py data.image_type=haadf_norm \
  model.projection_model.pretrained_path=weights/particle_thickness_predictor_250k.pt
```

### HDF5 layout

The dataset uses a contiguous-tensor layout for fast random access. Per split (`real`, `synthetic`):

| Path | Shape | Dtype | Notes |
|------|-------|-------|-------|
| `/<split>/haadf_norm` | `(N, 128, 128)` | float32 | Normalized HAADF images |
| `/<split>/haadf_gan` | `(N, 128, 128)` | float32 | CycleGAN-translated HAADF |
| `/<split>/thickness_pt` | `(N, 128, 128)` | float32 | Pt-thickness ground truth, in units of 8 nm |
| `/<split>/com_clean` | `(N, 2)` | float32 | Center of mass (x, y), **predicted** from the clean image |
| `/<split>/com_gan` | `(N, 2)` | float32 | Center of mass (x, y), **predicted** from the GAN image |
| `/<split>/pixel_size` | `(N,)` | float32 | nm per pixel |
| `/<split>/sample_ids` | `(N,)` | UTF-8 string | Source sample IDs |
| `/<split>/pc_x` `pc_y` `pc_z` `pc_label` | `(M_total,)` | float32 | Flattened point clouds |
| `/<split>/pc_ptr` | `(N+1,)` | uint64 | CSR-style offsets into `pc_*` |

Point cloud `i` in a split is recovered as `pc_x[pc_ptr[i]:pc_ptr[i+1]]` (and similarly for `y`, `z`, `label`). Labels are stored as `Z / 118` (atomic number normalized); `78 / 118` is Pt.

`regenerate_sim_data.py` is the script that converts the original group-per-sample HDF5 into this layout.

### Units

Two normalizations are in use. All coordinates have their x/y origin at the image center, with x along image columns and y along rows.

| Quantity | Normalized by | To nm |
|----------|---------------|-------|
| `pc_x`, `pc_y`, `pc_z` in the HDF5 file | 8 nm cell | `× 4` |
| Point clouds from `MorphologyDataset`, all model inputs and outputs | 5 nm cell (`data.cell_size`) | `× 2.5` |
| `com_gan`, `com_clean`, CoM estimator output | 5 nm cell | `× 2.5` |
| `thickness_pt` | 8 nm | `× 8` |
| Projection model output (thickness) | 5 nm | `× 5` |

The simulation cells are 8 nm because they include the support (O and Ce atoms). The models only predict the Pt particle, which fits in 5 nm, so `MorphologyDataset` keeps the Pt atoms and rescales them by 8 / 5. This spreads the points further apart in normalized space, so the network does not need a higher voxel resolution to separate them.

To get pixel coordinates (column, row): `x_nm / pixel_size + 64`.

## Installation

```bash
# 1. Create an environment (tested with Python 3.10 + CUDA 11.8)
conda create -n stem2m python=3.10 -y
conda activate stem2m

# 2. Install PyTorch matching your CUDA build
#    See https://pytorch.org/get-started/locally/

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install PyTorch3D (must match torch + CUDA versions)
#    See https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md

# 5. Build the PVCNN custom CUDA extensions (compiled on first import)
#    The C++/CUDA sources live under mar/models/pvcnn/modules/functional/src/.
```

Step 5 needs a C++ compiler that your CUDA version supports. On Windows, run from a Visual Studio "x64 Native Tools" prompt so that `cl` is on the `PATH`. If `nvcc` rejects the compiler version, select an older toolset, e.g. `vcvarsall.bat x64 -vcvars_ver=14.44`. The first import takes a few minutes.

## Usage

The entry point is `main.py`, driven by Hydra. Override any config field on the command line.

### Predict a structure from an image

```bash
python predict.py                                   # the 5 bundled experimental images
python predict.py my_image.npz --pixel-size 0.025   # your own image, nm per pixel
```

This needs the weights but not the dataset. It estimates the atom count and CoM, then runs the diffusion model, refinement and test-time optimization, and writes an `.xyz`, `.npz` and `.png` per image. Use `--num-atoms` if the size is known.

Images must be 128×128 and look like the bundled ones in `mar/data/exp/`. The dataset covers pixel sizes of about 0.006–0.035 nm; expect worse results outside that range. Predictions can have at most 1024 atoms.

### Train

```bash
python main.py main.task=train
```

### Test (inference + visualization on a few samples)

With the layout above (weights downloaded into `./weights/`), `main.task=test` is enough:

```bash
python main.py main.task=test model.pc_model.pretrained=True
```

To point at a non-default checkpoint:

```bash
python main.py main.task=test \
  model.pc_model.pretrained=True \
  model.pc_model.pretrained_path=weights/my_other_pc_model.pt
```

### Reproduce the paper results (coarse → refinement → optimization)

```bash
python main.py main.task=test_refinement main.seed=42 \
  data.data_type=both data.in_memory=False data.augment=False \
  model.pc_model.pretrained=True \
  evaluation.num_inference_steps=100      # paper: 10, 100 and 1000
```

`main.seed=42 data.data_type=both` regenerates the exact 1000-sample real test split used in the paper. Other seeds or data types give a different test set. The run writes `refinement_metrics.txt` / `.json` in the Hydra output directory. They contain the 3D and 2D (xy-projected) Chamfer distances and the mean / std of first-nearest-neighbour distances. Each metric is reported for the coarse, refined and refined + optimized structures, in nm (normalized coordinates × `cell_size / 2`). Use `evaluation.max_batches=2` for a quick check and `evaluation.save_plots=True` for per-sample projections.

The test-time optimization runs 500 SGD steps per sample, so a full 1000-sample evaluation takes roughly an hour on a single GPU.

### Train the refinement model

```bash
python main.py main.task=train_refinement main.seed=42 \
  data.data_type=both data.batch_size=16 \
  model.pc_model.pretrained_path=weights/best_pc_model.pt
```

This initializes the refinement model from the diffusion model and trains it with a Sinkhorn loss, matching the released `refinement_model.pt` (20 epochs, AdamW, lr 2e-4). The perturbation and optimization settings are under `refinement:` in `config/config.yaml`. Training the Sinkhorn loss requires `geomloss`.

### Multi-GPU

The training loop is wrapped with HuggingFace Accelerate. Configure once and launch:

```bash
accelerate config
accelerate launch main.py main.task=train
```

## Auxiliary models

These networks prepare the inputs of the diffusion model or were used to create the dataset.

### Center-of-mass estimator

[`CoMUNet`](mar/models/com_estimator.py) is a U-Net whose last layer gives one logit per pixel. The center is the **soft-argmax** of that map: a softmax over all pixels, then the probability-weighted mean of the pixel coordinates. This step has no weights, so it cannot be seen in the checkpoint. Only the mean was supervised, so the map is diffuse and a plain `argmax` gives a wrong center.

```python
import h5py, torch
from mar.models.com_estimator import CoMUNet, com_to_pixels

model = CoMUNet()
checkpoint = torch.load("weights/CoM_250k_CycleGAN.pt", map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

with h5py.File("data/morphology_prediction.h5") as f:
    image = torch.from_numpy(f["real/haadf_gan"][0])[None, None]
    stored, pixel_size = f["real/com_gan"][0], f["real/pixel_size"][0]

with torch.no_grad():
    com = model(image)[0].numpy()          # equals `stored` up to numerical precision
print(com, stored, com_to_pixels(com, pixel_size))
```

`com_gan` is the output of this network, not ground truth. The target it approximates is the mean x/y position of the Pt atoms (mean absolute error about 0.005, or 0.012 nm).

### Size estimator

[`ResNet18SizeEstimator`](mar/models/resnet_size_estimator.py) predicts the number of Pt atoms divided by 1000. The released weights are for `haadf_gan` and experimental images. They do not work on `haadf_norm`.

The weights are `size_estimator_250k_CycleGAN.pt`, the version used for the experimental images. An earlier version, `ResNet18_Size_estimator_weights.pth`, was released before and gives atom counts that differ by about 9 % (median) on experimental images.

### CycleGAN

[`CycleGANGenerator`](mar/models/cyclegan.py) with `G_AB_state_dict` turns clean simulations into experimental-looking images. Applied to `haadf_norm`, it reproduces `haadf_gan`.

### Multislice surrogate

[`MultisliceSurrogate`](mar/models/multislice_surrogate.py) simulates a clean HAADF image from a structure that includes the support atoms. Multiply the output by 10 to match the scale of `haadf_norm`.

### Training

[`train_auxiliary.py`](train_auxiliary.py) trains the projection model, the CoM estimator and the size estimator on the released dataset:

```bash
python train_auxiliary.py thickness    # projection model
python train_auxiliary.py com
python train_auxiliary.py size
```

The defaults are the original settings: L1 loss, Adam with OneCycleLR (max lr 2e-3), batch size 32, 50 epochs, seed 42, which gives the same train / validation / test split as the original runs. The targets are described at the top of the script. Training code for the CycleGAN and the multislice surrogate is not included.

## Citation

If you use this code or data, please cite:

> H. Eliasson, F. Wang, X. Wang, D. Barath, M. Pollefeys, R. Erni. Morphology prediction of small nanoparticles in any orientation from single electron micrographs. *npj Computational Materials* (2026). https://doi.org/10.1038/s41524-026-02114-w

```bibtex
@article{eliasson2026morphology,
  title   = {Morphology prediction of small nanoparticles in any orientation from single electron micrographs},
  author  = {Eliasson, Henrik and Wang, Fangjinhua and Wang, Xi and Barath, Daniel and Pollefeys, Marc and Erni, Rolf},
  journal = {npj Computational Materials},
  year    = {2026},
  doi     = {10.1038/s41524-026-02114-w}
}
```

## License

This repository is released under [CC BY 4.0](LICENSE), the same license as the dataset and weights. You may use, share and adapt it, also commercially, as long as you give credit. Citing the paper above is enough.

The point-voxel backbone in `mar/models/pvcnn/` is adapted from [PVCNN](https://github.com/mit-han-lab/pvcnn), [PVD](https://github.com/alexzhou907/PVD) and [PC2](https://github.com/lukemelas/projection-conditioned-point-cloud-diffusion), and stays under their MIT License. See [`mar/models/pvcnn/LICENSE`](mar/models/pvcnn/LICENSE).
