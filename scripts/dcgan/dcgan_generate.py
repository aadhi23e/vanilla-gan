
"""Generate images using a trained DCGAN checkpoint."""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from dcgan.dcgan_models import DCGenerator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate images using a DCGAN checkpoint."
    )

    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.count < 1:
        raise ValueError("--count must be greater than zero.")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    device = (
        torch.device("cuda")
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else torch.device("cpu")
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["config"]

    generator = DCGenerator(
        latent_dim=config["latent_dim"],
        image_channels=config["image_channels"],
        base_channels=config["base_channels"],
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
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
