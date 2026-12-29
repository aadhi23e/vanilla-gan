"""Generate images using a trained Vanilla GAN."""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from vanilla_gan.models import Generator


def main():
    parser = argparse.ArgumentParser(
        description="Generate images using a trained GAN."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--count",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("generated.png"),
    )

    args = parser.parse_args()

    if args.count <= 0:
        parser.error("--count must be greater than zero.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["config"]

    generator = Generator(
        latent_dim=config["latent_dim"],
        image_channels=config["image_channels"],
        image_size=config["image_size"],
    ).to(device)

    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    noise = torch.randn(
        args.count,
        config["latent_dim"],
        device=device,
    )

    with torch.inference_mode():
        images = generator(noise)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    save_image(
        images,
        args.output,
        nrow=8,
        normalize=True,
        value_range=(-1, 1),
    )

    print(f"Generated {args.count} images.")
    print(f"Saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()