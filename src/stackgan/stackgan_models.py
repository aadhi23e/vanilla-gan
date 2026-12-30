
"""StackGAN-v1 neural network components."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


TEXT_DIM = 1024
COND_DIM = 128
NOISE_DIM = 100


class ConditioningAugmentation(nn.Module):
    """Conditioning Augmentation from the StackGAN-v1 architecture."""

    def __init__(
        self,
        text_dim: int = TEXT_DIM,
        cond_dim: int = COND_DIM,
    ) -> None:
        super().__init__()

        self.fc = nn.Linear(text_dim, cond_dim * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(
        self,
        text: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parameters = self.relu(self.fc(text))
        mu, logvar = parameters.chunk(2, dim=1)

        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)

        condition = mu + std * epsilon

        return condition, mu, logvar


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Calculate the KL divergence regularization loss."""
    return -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )


class UpBlock(nn.Module):
    """Upsample spatial dimensions by a factor of two."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode="nearest",
            ),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Downsample spatial dimensions by a factor of two."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalize: bool = True,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=not normalize,
            ),
        ]

        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))

        layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Stage1Generator(nn.Module):
    """Generate 64x64 images conditioned on text embeddings."""

    def __init__(self, ngf: int = 32) -> None:
        super().__init__()

        self.ca = ConditioningAugmentation()

        self.fc = nn.Sequential(
            nn.Linear(
                COND_DIM + NOISE_DIM,
                ngf * 8 * 4 * 4,
            ),
            nn.BatchNorm1d(ngf * 8 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        self.up = nn.Sequential(
            UpBlock(ngf * 8, ngf * 4),
            UpBlock(ngf * 4, ngf * 2),
            UpBlock(ngf * 2, ngf),
            UpBlock(ngf, ngf // 2),
            nn.Conv2d(
                ngf // 2,
                3,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.Tanh(),
        )

    def forward(
        self,
        text: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        condition, mu, logvar = self.ca(text)

        if noise is None:
            noise = torch.randn(
                text.size(0),
                NOISE_DIM,
                device=text.device,
                dtype=text.dtype,
            )

        x = torch.cat((condition, noise), dim=1)

        x = self.fc(x)
        x = x.view(text.size(0), -1, 4, 4)

        image = self.up(x)

        return image, mu, logvar


class ResidualBlock(nn.Module):
    """Residual convolutional block used in Stage-II."""

    def __init__(self, channels: int) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.block(x), inplace=True)


class Stage2Generator(nn.Module):
    """Refine a 64x64 Stage-I image into a 256x256 image."""

    def __init__(self, ngf: int = 32) -> None:
        super().__init__()

        if ngf < 16 or ngf % 16 != 0:
            raise ValueError(
                "ngf must be at least 16 and divisible by 16."
            )

        self.ca = ConditioningAugmentation()

        # Stage-I image encoder: 64 -> 32 -> 16 -> 8 -> 4.
        self.image_encoder = nn.Sequential(
            DownBlock(
                3,
                ngf // 2,
                normalize=False,
            ),
            DownBlock(
                ngf // 2,
                ngf,
                normalize=True,
            ),
            DownBlock(
                ngf,
                ngf * 2,
                normalize=True,
            ),
            DownBlock(
                ngf * 2,
                ngf * 2,
                normalize=True,
            ),
        )

        # Encode the conditioning vector into a 4x4 feature map.
        self.condition_encoder = nn.Sequential(
            nn.Linear(
                COND_DIM,
                ngf * 2 * 4 * 4,
            ),
            nn.ReLU(inplace=True),
        )

        # Combine image and text-conditioned features.
        self.joint = nn.Sequential(
            nn.Conv2d(
                ngf * 4,
                ngf * 2,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
        )

        self.residual = nn.Sequential(
            ResidualBlock(ngf * 2),
            ResidualBlock(ngf * 2),
            ResidualBlock(ngf * 2),
            ResidualBlock(ngf * 2),
        )

        # 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256.
        self.up = nn.Sequential(
            UpBlock(ngf * 2, ngf * 2),
            UpBlock(ngf * 2, ngf),
            UpBlock(ngf, ngf // 2),
            UpBlock(ngf // 2, ngf // 4),
            UpBlock(ngf // 4, ngf // 8),
            UpBlock(ngf // 8, ngf // 16),
            nn.Conv2d(
                ngf // 16,
                3,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.Tanh(),
        )

    def forward(
        self,
        stage1_image: torch.Tensor,
        text: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if stage1_image.shape[-2:] != (64, 64):
            raise ValueError(
                "Stage2Generator expects 64x64 Stage-I images; "
                f"received {tuple(stage1_image.shape[-2:])}."
            )

        condition, mu, logvar = self.ca(text)

        image_features = self.image_encoder(stage1_image)

        condition_features = self.condition_encoder(condition)
        condition_features = condition_features.view(
            text.size(0),
            -1,
            4,
            4,
        )

        x = torch.cat(
            (image_features, condition_features),
            dim=1,
        )

        x = self.joint(x)
        x = self.residual(x)

        image = self.up(x)

        return image, mu, logvar


class MatchingDiscriminator(nn.Module):
    """Discriminate matched and mismatched image-text pairs."""

    def __init__(
        self,
        image_size: int,
        ndf: int = 32,
    ) -> None:
        super().__init__()

        if image_size not in (64, 256):
            raise ValueError(
                "image_size must be either 64 or 256."
            )

        if ndf < 1:
            raise ValueError("ndf must be positive.")

        blocks: list[nn.Module] = []

        in_channels = 3
        channels = ndf
        current_size = image_size

        while current_size > 4:
            blocks.append(
                DownBlock(
                    in_channels,
                    channels,
                    normalize=(in_channels != 3),
                )
            )

            in_channels = channels
            channels = min(channels * 2, ndf * 8)
            current_size //= 2

        self.image_encoder = nn.Sequential(*blocks)

        self.text_encoder = nn.Sequential(
            nn.Linear(TEXT_DIM, COND_DIM),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.joint = nn.Sequential(
            nn.Conv2d(
                in_channels + COND_DIM,
                ndf * 8,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(
                ndf * 8,
                1,
                kernel_size=4,
                stride=1,
                padding=0,
            ),
        )

    def forward(
        self,
        image: torch.Tensor,
        text: torch.Tensor,
    ) -> torch.Tensor:
        image_features = self.image_encoder(image)

        text_features = self.text_encoder(text)
        text_features = text_features[:, :, None, None]

        text_features = text_features.expand(
            -1,
            -1,
            image_features.shape[2],
            image_features.shape[3],
        )

        features = torch.cat(
            (image_features, text_features),
            dim=1,
        )

        logits = self.joint(features)

        return logits.view(-1)


def initialize_weights(module: nn.Module) -> None:
    """Initialize convolutional, linear, and batch normalization layers."""

    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(
            module.weight,
            mean=0.0,
            std=0.02,
        )

        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        if module.weight is not None:
            nn.init.normal_(
                module.weight,
                mean=1.0,
                std=0.02,
            )

        if module.bias is not None:
            nn.init.zeros_(module.bias)
