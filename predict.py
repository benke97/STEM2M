"""
predict.py -- 3D structure from HAADF images alone (no ground truth, no dataset needed).

This is the pipeline used for the experimental images:

  1. ResNet18 size estimator -> number of Pt atoms
  2. CoM U-Net               -> particle position in the image
  3. diffusion model         -> coarse structure
  4. refinement model        -> refined structure
  5. test-time optimization  -> final structure (z only)

Run from the repository root:

    python predict.py                                        # the bundled example images
    python predict.py my_image.npz --pixel-size 0.025        # nm per pixel

Each input is a .npy, or an .npz with the image under `arr_0` (or as its only array). Images
must be 128x128 and preprocessed like mar/data/exp/*.npz. For those files the pixel size is
looked up in mar/data/exp_info.pkl.

Outputs per image: <name>.xyz (angstrom, CoM at the origin), <name>.npz and <name>.png.
"""
import argparse
import datetime
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from inference import build_scheduler, load_cfg, load_pc_model, load_projection_model, write_xyz
from mar.models.com_estimator import CoMUNet, com_to_pixels
from mar.models.refinement import optimize_uniformity, refine, sample_coarse
from mar.models.resnet_size_estimator import ResNet18SizeEstimator

log = logging.getLogger("predict")
ROOT = Path(__file__).parent.resolve()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_com_model(cfg, device):
    path = resolve(cfg.model.com_estimator_weights_path)
    model = CoMUNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
    log.info(f"Loaded CoM estimator from {path}")
    return model.to(device).eval()


def load_size_model(cfg, device):
    path = resolve(cfg.model.size_estimator_weights_path)
    model = ResNet18SizeEstimator(input_nc=1, output_nc=1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    log.info(f"Loaded size estimator from {path}")
    return model.to(device).eval()


def load_image(path):
    data = np.load(path)
    if isinstance(data, np.lib.npyio.NpzFile):
        data = data["arr_0"] if "arr_0" in data.files else data[data.files[0]]
    image = np.asarray(data, dtype=np.float32).squeeze()
    if image.shape != (128, 128):
        raise ValueError(f"{path}: expected a 128x128 image, got {image.shape}")
    return image


def bundled_pixel_sizes():
    """File name -> pixel size (nm) for the experimental images in mar/data/exp."""
    import pandas as pd
    info = pd.read_pickle(ROOT / "mar/data/exp_info.pkl")
    return {name: float(row.pixel_size) for row in info.itertuples() for name in row.file_list}


def save_png(path, image, xyz_nm, com_px, pixel_size):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    axes[0].imshow(image, cmap="gray", origin="lower")
    axes[0].set_title("input")
    axes[1].imshow(image, cmap="gray", origin="lower")
    axes[1].scatter(xyz_nm[:, 0] / pixel_size + com_px[0], xyz_nm[:, 1] / pixel_size + com_px[1],
                    s=8, c="red", alpha=0.5)
    axes[1].plot(*com_px, "c+", markersize=14)
    axes[1].set_title(f"{len(xyz_nm)} predicted atoms, CoM (+)")
    for ax, (i, j) in zip(axes[2:], [(0, 2), (1, 2)]):
        ax.scatter(xyz_nm[:, i], xyz_nm[:, j], s=14, c="black", alpha=0.6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("xyz"[i] + " (nm)")
        ax.set_ylabel("xyz"[j] + " (nm)")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path, help="default: the bundled mar/data/exp/*.npz")
    ap.add_argument("--pixel-size", type=float, help="nm per pixel, applied to all images")
    ap.add_argument("--num-atoms", type=int, help="override the size estimator")
    ap.add_argument("--num-inference-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_cfg(resolve(args.config))
    device = torch.device(args.device)
    paths = args.images or sorted((ROOT / "mar/data/exp").glob("*.npz"))
    known = {} if args.pixel_size else bundled_pixel_sizes()
    missing = [p.name for p in paths if not args.pixel_size and p.name not in known]
    if missing:
        ap.error(f"unknown pixel size for {', '.join(missing)}; pass --pixel-size (nm per pixel)")

    out_dir = args.output_dir or ROOT / "predict_out" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    size_model = load_size_model(cfg, device)
    com_model = load_com_model(cfg, device)
    projection_model = load_projection_model(cfg, device)
    pc_model = load_pc_model(cfg, resolve(cfg.model.pc_model.pretrained_path), device)
    refinement_model = load_pc_model(cfg, resolve(cfg.model.refinement_model.pretrained_path), device)
    scheduler = build_scheduler(cfg, "ddpm")

    max_atoms = cfg.data.point_cloud_size
    nm_per_unit = cfg.data.cell_size / 2
    opt = cfg.refinement.optimization

    for path in paths:
        # Same seed for every image: frames of one particle start from the same noise.
        torch.manual_seed(args.seed)
        image_np = load_image(path)
        pixel_size = args.pixel_size or known[path.name]
        image = torch.from_numpy(image_np)[None, None].to(device)
        pixel_sizes = torch.tensor([pixel_size], dtype=torch.float32, device=device)

        with torch.no_grad():
            predicted_size = size_model(image).item() * 1000       # trained on atoms / 1000
            com = com_model(image)
        num_atoms = min(max(args.num_atoms or int(predicted_size), 1), max_atoms)

        existence = torch.zeros(1, 1, max_atoms, device=device)
        existence[0, 0, torch.randperm(max_atoms, device=device)[:num_atoms]] = 1.0

        coarse = sample_coarse(pc_model, projection_model, scheduler, image, pixel_sizes, com,
                               existence, cfg, args.num_inference_steps)
        refined = refine(refinement_model, projection_model, coarse, image, pixel_sizes, com, cfg)
        final = optimize_uniformity(
            refined, steps=opt.steps, lr=opt.lr, momentum=opt.momentum,
            uniformity_weight=opt.uniformity_weight, fidelity_weight=opt.fidelity_weight,
            ks=tuple(opt.knn_ks),
        )

        mask = existence[0, 0] > 0.5
        stages = {name: (pc[0, :3, mask].T * nm_per_unit).cpu().numpy()
                  for name, pc in (("coarse", coarse), ("refined", refined), ("final", final))}
        com_px = com_to_pixels(com[0].cpu().numpy(), pixel_size, cfg.data.cell_size)

        write_xyz(out_dir / f"{path.stem}.xyz", stages["final"] * 10)
        np.savez_compressed(out_dir / f"{path.stem}.npz", image=image_np, pixel_size=pixel_size,
                            com_px=com_px, predicted_size=predicted_size,
                            **{f"{name}_nm": xyz for name, xyz in stages.items()})
        save_png(out_dir / f"{path.stem}.png", image_np, stages["final"], com_px, pixel_size)
        log.info(f"{path.name}: {num_atoms} atoms (size estimator: {predicted_size:.0f}), "
                 f"CoM at pixel ({com_px[0]:.1f}, {com_px[1]:.1f})")

    log.info(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
