"""
train_auxiliary.py -- train the image networks that support the diffusion model.

    python train_auxiliary.py thickness    # projection model (ModernUNet)
    python train_auxiliary.py com          # center-of-mass estimator (CoMUNet)
    python train_auxiliary.py size         # size estimator (ResNet18)

The defaults are the settings behind the released weights: haadf_gan images, real + synthetic
data, seed 42, Adam + OneCycleLR (max lr 2e-3, pct_start 0.1), batch size 32, 50 epochs, L1
loss, early stopping after 10 epochs. Seed 42 gives the same held-out test split of 1000 real
samples as the other models. Validation is not augmented here, unlike in the original runs.

Targets:
    thickness   thickness_pt * 8 / 5 (units of 5 nm)
    com         mean x/y of the Pt atoms, in normalized coordinates (units of 2.5 nm)
    size        number of Pt atoms / 1000; gradients are clipped to norm 1

With these losses, the released CoM, size and thickness weights give the validation losses that
were logged when they were trained (0.0050, 0.0071 and 0.0088).

Checkpoints go to aux_runs/<task>_<time>/best_model.pt and can be used in place of the
released files in weights/.
"""
import argparse
import datetime
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from mar.data.data_module import setup_dataloaders
from mar.data.dataset import _TYPE_KEY_MAP, MorphologyDataset
from mar.models.com_estimator import CoMUNet
from mar.models.modern_unet import ModernUNet
from mar.models.resnet_size_estimator import ResNet18SizeEstimator

log = logging.getLogger("train_auxiliary")
ROOT = Path(__file__).parent.resolve()


class ThicknessDataset(Dataset):
    """(image, Pt thickness in units of cell_size), with the sample order of `base`."""

    def __init__(self, base: MorphologyDataset, augment: bool):
        self.base = base
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        flag, i = self.base.indices[idx]
        split = _TYPE_KEY_MAP[flag]
        image = self.base._split_data(split)[self.base.image_type][i]
        thickness = self.base._h5()[split]["thickness_pt"][i] * (8.0 / self.base.cell_size)
        pair = np.stack([image, thickness]).astype(np.float32)
        if self.augment:
            pair = np.rot90(pair, k=np.random.randint(4), axes=(1, 2))
            if np.random.random() > 0.5:
                pair = np.flip(pair, axis=2)
        pair = torch.from_numpy(np.ascontiguousarray(pair))
        return {"image": pair[:1], "thickness": pair[1:]}


def build_model(task):
    if task == "thickness":
        return ModernUNet(n_channels=1, n_classes=1, init_features=64, num_groups=8)
    if task == "com":
        return CoMUNet()
    return ResNet18SizeEstimator(input_nc=1, output_nc=1)


def compute_loss(task, model, batch, device):
    image = batch["image"].to(device, non_blocking=True)
    if task == "thickness":
        pred, _ = model(image)                              # sigmoid is applied in the model
        target = batch["thickness"].to(device)
        # As in the original training: the L1 loss is averaged first and then scaled by the mean
        # weight of the batch, so particle pixels are not weighted individually.
        weight = torch.where(target > 0, 5.0 if model.training else 10.0, 1.0)
        return F.l1_loss(pred, target) * weight.mean()

    point_cloud = batch["point_cloud"].to(device)           # (B, 4, N): xyz + existence
    existence = point_cloud[:, 3:]
    count = existence.sum(dim=2)                            # (B, 1)
    if task == "com":
        target = (point_cloud[:, :2] * existence).sum(dim=2) / count.clamp(min=1)
        return F.l1_loss(model(image), target)
    return F.l1_loss(model(image), count.squeeze(1) / 1000)


def seed_worker(_):
    np.random.seed(torch.initial_seed() % 2 ** 32)


def build_loaders(cfg, args):
    # Reuse the split of the main pipeline, so that the test samples stay unseen.
    loaders = setup_dataloaders(cfg.data, args.seed, "train")
    if loaders[0] is None:
        raise SystemExit("Could not load the dataset, see the log above.")
    splits = [loaders[0].dataset.indices, loaders[1].dataset.indices]
    base = loaders[3]

    out = []
    for indices, augment in zip(splits, (True, False)):
        if args.task == "thickness":
            dataset = ThicknessDataset(base, augment)
        else:
            dataset = MorphologyDataset(
                cfg.data.dataset_path, cfg.data.data_type, cfg.data.image_type,
                cfg.data.point_cloud_size, cfg.data.cell_size, augment=augment,
            )
        if args.max_samples:
            indices = indices[:args.max_samples]
        out.append(DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=augment,
                              num_workers=args.num_workers, pin_memory=True,
                              worker_init_fn=seed_worker))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["thickness", "com", "size"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--image-type", choices=["haadf_gan", "haadf_norm"], default="haadf_gan")
    ap.add_argument("--max-samples", type=int, help="limit training / validation samples (quick check)")
    ap.add_argument("--config", type=Path, default=ROOT / "config/config.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")

    cfg = OmegaConf.load(args.config)
    cfg.data.image_type = args.image_type
    cfg.data.data_type = "both"
    cfg.data.dataset_path = str((ROOT / cfg.data.dataset_path).resolve())
    cfg.data.split.output_dir = str(ROOT / cfg.data.split.output_dir)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_loaders(cfg, args)
    model = build_model(args.task).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    out_dir = ROOT / "aux_runs" / f"{args.task}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True)
    history, best, stale = [], float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = compute_loss(args.task, model, batch, device)
            scaler.scale(loss).backward()
            if args.task == "size":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad(), torch.autocast(device.type, enabled=use_amp):
            val_losses = [compute_loss(args.task, model, b, device).item() for b in val_loader]
        train_loss, val_loss = float(np.mean(train_losses)), float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        log.info(f"epoch {epoch}: train {train_loss:.5f}  val {val_loss:.5f}")
        if not np.isfinite(train_loss):
            raise SystemExit("Training diverged (non-finite loss).")

        if val_loss < best - 5e-7:
            best, stale = val_loss, 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_loss": val_loss, "args": {k: str(v) for k, v in vars(args).items()}},
                       out_dir / "best_model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                log.info(f"No improvement for {args.patience} epochs, stopping.")
                break

    log.info(f"Best validation loss {best:.5f}. Model saved in {out_dir}")


if __name__ == "__main__":
    main()
