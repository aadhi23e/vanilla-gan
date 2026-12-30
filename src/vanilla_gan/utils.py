"""Training utilities, reproducibility and checkpoint management."""

import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import save_image


def seed_everything(seed: int) -> None:
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_samples(
    generator: torch.nn.Module,
    noise: torch.Tensor,
    path: Path,
) -> None:
    """Generate and save a fixed-noise image grid."""

    generator.eval()

    with torch.inference_mode():
        images = generator(noise)

    save_image(
        images,
        path,
        nrow=8,
        normalize=True,
        value_range=(-1, 1),
    )

    generator.train()


def save_checkpoint(
    path: Path,
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    epoch: int,
    config: dict,
) -> None:
    """Save a resumable training checkpoint."""

    checkpoint = {
        "epoch": epoch,
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
        "config": config,
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def append_metrics(
    path: Path,
    epoch: int,
    generator_loss: float,
    discriminator_loss: float,
) -> None:
    """Append training metrics to a CSV file."""

    write_header = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow(
                [
                    "epoch",
                    "generator_loss",
                    "discriminator_loss",
                ]
            )

        writer.writerow(
            [
                epoch,
                generator_loss,
                discriminator_loss,
            ]
        )


def plot_losses(path: Path, history: dict) -> None:
    """Save generator and discriminator loss curves."""

    plt.figure(figsize=(10, 5))

    plt.plot(
        history["generator"],
        label="Generator",
    )

    plt.plot(
        history["discriminator"],
        label="Discriminator",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Vanilla GAN Training Loss")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(path, dpi=150)
    plt.close()