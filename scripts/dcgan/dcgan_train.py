
"""Command-line entry point for DCGAN training."""

import argparse
from pathlib import Path

import torch

from dcgan.dcgan_data import (
    build_dcgan_dataloader,
    build_dcgan_dataset,
)
from dcgan.dcgan_models import DCDiscriminator, DCGenerator
from dcgan.dcgan_trainer import DCGANTrainer
from vanilla_gan.utils import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a 128x128 DCGAN."
    )

    parser.add_argument(
        "--dataset",
        choices=["mnist", "fashion-mnist", "afhq"],
        required=True,
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/dcgan")

    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )

    parser.add_argument(
        "--disable-amp",
        action="store_true",
        help="Disable automatic mixed precision.",
    )

    parser.add_argument("--resume", default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    seed_everything(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable."
        )

    if args.device == "cuda":
        device = torch.device("cuda")

    elif args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    else:
        device = torch.device("cpu")

    # Allow cuDNN to select optimized convolution algorithms.
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print("=" * 60)
    print("DCGAN TRAINING")
    print("=" * 60)

    print(f"Dataset: {args.dataset}")
    print("Resolution: 128x128")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            "GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    # ---------------------------------------------------------
    # Dataset and dataloader
    # ---------------------------------------------------------

    dataset, image_channels = build_dcgan_dataset(
        name=args.dataset,
        data_dir=args.data_dir,
    )

    dataloader = build_dcgan_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        device=device.type,
        num_workers=args.num_workers,
    )

    print(f"Images: {len(dataset)}")
    print(f"Image channels: {image_channels}")
    print(f"Batch size: {args.batch_size}")
    print(f"Number of batches per epoch: {len(dataloader)}")

    # ---------------------------------------------------------
    # Models
    # ---------------------------------------------------------

    generator = DCGenerator(
        latent_dim=args.latent_dim,
        image_channels=image_channels,
        base_channels=args.base_channels,
    ).to(device)

    discriminator = DCDiscriminator(
        image_channels=image_channels,
        base_channels=args.base_channels,
    ).to(device)

    print(
        "Generator device:",
        next(generator.parameters()).device,
    )

    print(
        "Discriminator device:",
        next(discriminator.parameters()).device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

        allocated = (
            torch.cuda.memory_allocated(device) / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved(device) / 1024**3
        )

        print(
            f"Model VRAM | "
            f"Allocated: {allocated:.2f} GB | "
            f"Reserved: {reserved:.2f} GB"
        )

    # ---------------------------------------------------------
    # Output directory and configuration
    # ---------------------------------------------------------

    output_dir = Path(args.output_dir) / args.dataset

    config = {
        "architecture": "DCGAN",
        "dataset": args.dataset,
        "image_size": 128,
        "image_channels": image_channels,
        "latent_dim": args.latent_dim,
        "base_channels": args.base_channels,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "beta1": args.beta1,
        "epochs": args.epochs,
        "seed": args.seed,
        "amp": device.type == "cuda" and not args.disable_amp,
    }

    # ---------------------------------------------------------
    # Trainer
    # ---------------------------------------------------------

    trainer = DCGANTrainer(
        generator=generator,
        discriminator=discriminator,
        latent_dim=args.latent_dim,
        device=device,
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        output_dir=output_dir,
        use_amp=not args.disable_amp,
    )

    start_epoch = 1

    if args.resume:
        start_epoch = trainer.resume(args.resume)
        print(f"Resuming at epoch {start_epoch}")

    # ---------------------------------------------------------
    # Start training
    # ---------------------------------------------------------

    trainer.fit(
        dataloader=dataloader,
        epochs=args.epochs,
        config=config,
        start_epoch=start_epoch,
    )


if __name__ == "__main__":
    main()
