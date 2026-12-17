# mar/models/com_estimator.py
"""
Center-of-mass (CoM) estimator.

A U-Net predicts one logit per pixel, and a soft-argmax turns that map into coordinates:
softmax over all pixels, then the probability-weighted mean of the pixel grid. Only the
expected value was supervised, so the map itself is diffuse and its argmax is NOT the CoM.

The output (x, y) is in the normalized point-cloud coordinates used by the models
(1.0 = cell_size / 2 = 2.5 nm, origin at the image center), not in image-relative
coordinates. Use `com_to_pixels` to get a position in the image.

Weights: CoM_250k_CycleGAN.pt, for `haadf_gan` and experimental images. `com_gan` in the
dataset is the output of this network.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=8):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class _Down(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=8):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2), _DoubleConv(in_channels, out_channels, num_groups)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class _Up(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=8):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = _DoubleConv(in_channels, out_channels, num_groups)

    def forward(self, x, skip):
        x = self.up(x)
        dy = skip.shape[2] - x.shape[2]
        dx = skip.shape[3] - x.shape[3]
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class _OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


def soft_argmax(logits: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) logits -> (B, 2) expected (x, y), scaled so the pixel grid spans [-1, 1]."""
    B, _, H, W = logits.shape
    probs = torch.softmax(logits.reshape(B, -1), dim=1).view(B, H, W)
    xs = torch.arange(W, device=logits.device, dtype=logits.dtype)
    ys = torch.arange(H, device=logits.device, dtype=logits.dtype)
    x = (probs.sum(dim=1) * xs).sum(dim=1)
    y = (probs.sum(dim=2) * ys).sum(dim=1)
    return torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], dim=1)


def com_to_pixels(com, pixel_size, cell_size=5.0, image_size=128):
    """Normalized CoM -> (column, row) in the image. `pixel_size` is in nm."""
    return com * (cell_size / 2) / pixel_size + image_size / 2


class CoMUNet(nn.Module):
    """(B, 1, H, W) image -> (B, 2) center of mass (x, y)."""

    def __init__(self, n_channels=1, init_features=64, num_groups=8):
        super().__init__()
        f, g = init_features, num_groups
        self.inc = _DoubleConv(n_channels, f, g)
        self.down1 = _Down(f, f * 2, g)
        self.down2 = _Down(f * 2, f * 4, g)
        self.down3 = _Down(f * 4, f * 8, g)
        self.down4 = _Down(f * 8, f * 8, g)
        self.up1 = _Up(f * 16, f * 4, g)
        self.up2 = _Up(f * 8, f * 2, g)
        self.up3 = _Up(f * 4, f, g)
        self.up4 = _Up(f * 2, f, g)
        self.outc = _OutConv(f, 1)

    def logits(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(self.down4(x4), x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)

    def forward(self, x):
        return soft_argmax(self.logits(x))
