# mar/models/multislice_surrogate.py
"""
Multislice surrogate: a 3D U-Net that maps an atomic structure (as a voxel volume) to a
clean simulated HAADF image, replacing a full multislice simulation.

    volume = atoms_to_volume(xyz_nm, labels, pixel_size)
    image = model(volume[None, None])[0, 0]        # indexed [y, x], like `haadf_norm`

Weights: multislice_surrogate.pth (key `model_state_dict`).

The structure must include the support atoms (O, Ce), not only Pt. The output has the same
contrast as `haadf_norm` but is about 10x smaller in absolute intensity.
"""
import math

import torch
import torch.nn as nn


def atoms_to_volume(xyz_nm, labels, pixel_size, image_size=128, depth=256, probe_size=0.05):
    """
    Voxelize atoms as Gaussians weighted by atomic number.

    xyz_nm:     (N, 3) coordinates in nm, with x/y relative to the image center.
                For the dataset: pc_x / pc_y / pc_z * 4 (see "Units" in README.md).
    labels:     (N,) atomic number / 118, as stored in pc_label.
    pixel_size: nm per voxel, the same along all three axes.
    Returns a (depth, image_size, image_size) volume with axes (z, x, y).
    """
    device = xyz_nm.device
    sigma = probe_size / math.sqrt(2)
    centers = xyz_nm.float().clone()
    centers[:, :2] += image_size / 2 * pixel_size
    centers[:, 2] += 3 * sigma - centers[:, 2].min()      # structure starts at z = 0

    r = math.ceil(3 * sigma / pixel_size)
    steps = torch.arange(-r, r + 1, device=device)
    offsets = torch.cartesian_prod(steps, steps, steps)
    idx = torch.round(centers / pixel_size).long()[:, None] + offsets[None]
    values = torch.exp(-((idx * pixel_size - centers[:, None]) ** 2).sum(-1) / (2 * sigma ** 2))
    values[values < math.exp(-3)] = 0.0
    values = values * labels.to(device).float()[:, None]

    shape = torch.tensor([image_size, image_size, depth], device=device)
    inside = ((idx >= 0) & (idx < shape)).all(-1)
    idx, values = idx[inside], values[inside]
    volume = torch.zeros(image_size, image_size, depth, device=device)
    volume.index_put_((idx[:, 0], idx[:, 1], idx[:, 2]), values, accumulate=True)
    return volume.permute(2, 0, 1)


class _DoubleConv(nn.Module):
    """(Conv3d => BatchNorm3d => ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


def _down(in_channels, out_channels):
    return nn.Sequential(nn.AvgPool3d(2), _DoubleConv(in_channels, out_channels))


def _up(in_channels, out_channels):
    return nn.Sequential(
        nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2),
        _DoubleConv(in_channels, out_channels),
    )


class MultisliceSurrogate(nn.Module):
    """(B, 1, D, X, Y) volume -> (B, 1, Y, X) image."""

    def __init__(self, in_channels=1, out_channels=1, depth_size=256):
        super().__init__()
        self.inc = _DoubleConv(in_channels, 32)
        self.down1 = _down(32, 64)
        self.down2 = _down(64, 128)
        self.down3 = _down(128, 256)
        self.up3 = _up(256, 128)
        self.up2 = _up(128, 64)
        self.up1 = _up(64, 32)
        self.outc = nn.Conv3d(32, out_channels, kernel_size=1)
        self.depth_conv = nn.Conv3d(out_channels, out_channels, kernel_size=(depth_size, 1, 1))

    @staticmethod
    def _upsample(block, x, skip):
        return block[1](torch.cat([block[0](x), skip], dim=1))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x = self._upsample(self.up3, self.down3(x3), x3)
        x = self._upsample(self.up2, x, x2)
        x = self._upsample(self.up1, x, x1)
        return self.depth_conv(self.outc(x)).squeeze(2).permute(0, 1, 3, 2)
