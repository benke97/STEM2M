# mar/models/cyclegan.py
"""
CycleGAN generator that translates between clean simulated and experimental-looking images.

Weights: CycleGAN_generator_weights.pth. The checkpoint holds both directions:
    G_AB_state_dict    haadf_norm -> haadf_gan   (adds experimental noise and contrast)
    G_BA_state_dict    the reverse direction
G_AB applied to `haadf_norm` gives the `haadf_gan` images in the dataset.
"""
import torch
import torch.nn as nn


class CycleGANGenerator(nn.Module):
    def __init__(self, input_nc=1, output_nc=1, ngf=32):
        super().__init__()

        # Downsample
        self.e1 = nn.Conv2d(input_nc, ngf, kernel_size=4, stride=2, padding=1)
        self.e2 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 2))
        self.e3 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 4))
        self.e4 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 4, ngf * 8, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 8))
        self.e5 = nn.Sequential(nn.LeakyReLU(0.2, inplace=True),
                                nn.Conv2d(ngf * 8, ngf * 16, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 16))

        # Upsample
        self.d3 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 8))
        self.d4 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 16, ngf * 4, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 4))
        self.d5 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 8, ngf * 2, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf * 2))
        self.d6 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 4, ngf, kernel_size=4, stride=2, padding=1),
                                nn.InstanceNorm2d(ngf))
        self.d7 = nn.Sequential(nn.ReLU(inplace=True),
                                nn.ConvTranspose2d(ngf * 2, output_nc, kernel_size=4, stride=2, padding=1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)

        d3_ = self.d3(e5)
        d3 = torch.cat([d3_, e4], dim=1)
        d4_ = self.d4(d3)
        d4 = torch.cat([d4_, e3], dim=1)
        d5_ = self.d5(d4)
        d5 = torch.cat([d5_, e2], dim=1)
        d6_ = self.d6(d5)
        d6 = torch.cat([d6_, e1], dim=1)
        d7 = self.d7(d6)

        # Output
        o1 = self.sigmoid(d7)

        return o1
