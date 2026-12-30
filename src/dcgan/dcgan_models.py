
"""Convolutional Generator and Discriminator for DCGAN."""

import torch
from torch import nn


class DCGenerator(nn.Module):
    """Generate 128x128 images from latent vectors."""

    def __init__(
        self,
        latent_dim: int = 100,
        image_channels: int = 1,
        base_channels: int = 32,
    ) -> None:
        super().__init__()

        self.latent_dim = latent_dim
        self.image_channels = image_channels

        self.project = nn.Sequential(
            nn.Linear(latent_dim, base_channels * 16 * 4 * 4),
            nn.BatchNorm1d(base_channels * 16 * 4 * 4),
            nn.ReLU(True),
        )

        self.network = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(
                base_channels * 16, base_channels * 8,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(True),

            # 8x8 -> 16x16
            nn.ConvTranspose2d(
                base_channels * 8, base_channels * 4,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(True),

            # 16x16 -> 32x32
            nn.ConvTranspose2d(
                base_channels * 4, base_channels * 2,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(True),

            # 32x32 -> 64x64
            nn.ConvTranspose2d(
                base_channels * 2, base_channels,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(True),

            # 64x64 -> 128x128
            nn.ConvTranspose2d(
                base_channels, image_channels,
                4, 2, 1, bias=False,
            ),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        features = self.project(noise)
        features = features.view(
            noise.size(0), -1, 4, 4
        )
        return self.network(features)


class DCDiscriminator(nn.Module):
    """Classify 128x128 images as real or generated."""

    def __init__(
        self,
        image_channels: int = 1,
        base_channels: int = 32,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            # 128x128 -> 64x64
            nn.Conv2d(
                image_channels, base_channels,
                4, 2, 1, bias=False,
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 64x64 -> 32x32
            nn.Conv2d(
                base_channels, base_channels * 2,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 -> 16x16
            nn.Conv2d(
                base_channels * 2, base_channels * 4,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # 16x16 -> 8x8
            nn.Conv2d(
                base_channels * 4, base_channels * 8,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # 8x8 -> 4x4
            nn.Conv2d(
                base_channels * 8, base_channels * 16,
                4, 2, 1, bias=False,
            ),
            nn.BatchNorm2d(base_channels * 16),
            nn.LeakyReLU(0.2, inplace=True),

            # 4x4 -> 1x1
            nn.Conv2d(
                base_channels * 16, 1,
                4, 1, 0, bias=False,
            ),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images).view(-1, 1)
