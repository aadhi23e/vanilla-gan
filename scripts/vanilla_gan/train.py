"""Command-line entry point for GAN training."""

import argparse
from pathlib import Path

import torch

from vanilla_gan.data import build_dataloader, build_dataset
from vanilla_gan.models import Discriminator, Generator
from vanilla_gan.trainer import GANTrainer
from vanilla_gan.utils import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Vanilla GAN."
    )

    parser.add_argument(
        "--dataset",
        choices=["mnist", "fashion-mnist", "celeba"],
        default="mnist",
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument(
        "--celeba-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "vanilla_gan",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    seed_everything(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    device = (
        torch.device("cuda")
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else torch.device("cpu")
    )

    image_size = 32 if args.dataset == "celeba" else 28
    image_channels = 3 if args.dataset == "celeba" else 1

    batch_size = args.batch_size

    if batch_size is None:
        batch_size = 32 if args.dataset == "celeba" else 128

    config = {
        "dataset": args.dataset,
        "latent_dim": args.latent_dim,
        "image_size": image_size,
        "image_channels": image_channels,
        "batch_size": batch_size,
        "learning_rate": args.learning_rate,
        "beta1": args.beta1,
        "epochs": args.epochs,
        "seed": args.seed,
    }

    print("=" * 55)
    print("VANILLA GAN")
    print("=" * 55)

    print(f"Dataset: {args.dataset}")
    print(f"Device: {device}")
    print(f"Image size: {image_size}x{image_size}")
    print(f"Batch size: {batch_size}")
    print(f"Latent dimension: {args.latent_dim}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dataset = build_dataset(
        name=args.dataset,
        data_dir=args.data_dir,
        celeba_dir=args.celeba_dir,
    )

    dataloader = build_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        device=device.type,
        num_workers=args.num_workers,
    )

    generator = Generator(
        latent_dim=args.latent_dim,
        image_channels=image_channels,
        image_size=image_size,
    )

    discriminator = Discriminator(
        image_channels=image_channels,
        image_size=image_size,
    )

    output_dir = args.output_dir / args.dataset

    trainer = GANTrainer(
        generator=generator,
        discriminator=discriminator,
        latent_dim=args.latent_dim,
        device=device,
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        output_dir=output_dir,
    )

    start_epoch = 1

    if args.resume is not None:
        print(f"Resuming from: {args.resume}")
        start_epoch = trainer.resume(args.resume)

    trainer.fit(
        dataloader=dataloader,
        epochs=args.epochs,
        config=config,
        start_epoch=start_epoch,
    )


if __name__ == "__main__":
    # python scripts/train.py --dataset mnist --epochs 100 --batch-size 128 --latent-dim 100 --learning-rate 0.0002 --device cuda 
    # py -3.12 -m vanilla_gan.generate --checkpoint outputs/mnist/checkpoints/latest.pt --count 64 --output outputs/generated/mnist.png
    main()