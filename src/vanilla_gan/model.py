"""Generator and Discriminator implementations."""

import torch
from torch import nn


class Generator(nn.Module):
    """Generate images from random latent vectors."""

    def __init__(
        self,
        latent_dim: int = 100,
        image_channels: int = 1,
        image_size: int = 28,
    ) -> None:
        super().__init__()

        self.latent_dim = latent_dim
        self.image_channels = image_channels
        self.image_size = image_size

        output_dim = image_channels * image_size * image_size

        self.network = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),

            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),

            nn.Linear(1024, output_dim),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """Convert latent vectors into generated images."""

        images = self.network(noise)

        return images.view(
            -1,
            self.image_channels,
            self.image_size,
            self.image_size,
        )


class Discriminator(nn.Module):
    """Classify input images using raw real/fake logits."""

    def __init__(
        self,
        image_channels: int = 1,
        image_size: int = 28,
    ) -> None:
        super().__init__()

        input_dim = image_channels * image_size * image_size

        self.network = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw logits for real/fake classification."""

        flattened = images.flatten(start_dim=1)

        return self.network(flattened)