
"""Utility functions for DCGAN training and evaluation."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image


def save_samples(
    generator,
    fixed_noise: torch.Tensor,
    output_path: str | Path,
) -> None:
    """Generate and save a grid of sample images."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    generator.eval()

    with torch.inference_mode():
        images = generator(fixed_noise)

    save_image(
        images.detach().cpu(),
        output_path,
        nrow=8,
        normalize=True,
        value_range=(-1, 1),
    )

    generator.train()


def save_checkpoint(
    path: str | Path,
    generator,
    discriminator,
    optimizer_g,
    optimizer_d,
    epoch: int,
    config: dict,
    scaler=None,
) -> None:
    """Save model, optimizer, and optional AMP scaler states."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
        "epoch": epoch,
        "config": config,
    }

    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()

    torch.save(checkpoint, path)


def append_metrics(
    path: str | Path,
    epoch: int,
    generator_loss: float,
    discriminator_loss: float,
) -> None:
    """Append epoch-level losses to a CSV file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        if not file_exists:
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


def plot_losses(
    path: str | Path,
    history: dict,
) -> None:
    """Plot generator and discriminator losses."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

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
    plt.title("DCGAN Training Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(path, dpi=150)
    plt.close()
