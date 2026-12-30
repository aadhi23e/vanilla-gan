
"""Train StackGAN Stage-I."""

from __future__ import annotations

import argparse
import logging

import torch
from torch.utils.data import DataLoader

from stackgan.stackgan_data import CUBStackGANDataset
from stackgan.stackgan_models import (
    MatchingDiscriminator,
    Stage1Generator,
    initialize_weights,
)
from stackgan.stackgan_trainer import StackGANTrainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train StackGAN Stage-I (64x64)."
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--data-dir", default="data/stackgan/birds")
    parser.add_argument("--output-dir", default="outputs/stackgan/stage1")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--disable-amp", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    logging.info("Stage-I training")
    logging.info("Device: %s", device)

    if device.type == "cuda":
        logging.info("GPU: %s", torch.cuda.get_device_name(device))
        logging.info(
            "GPU memory: %.2f GB",
            torch.cuda.get_device_properties(device).total_memory
            / 1024**3,
        )

    dataset = CUBStackGANDataset(
        args.data_dir,
        split="train",
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        prefetch_factor=1 if args.num_workers > 0 else None,
        drop_last=True,
    )

    generator = Stage1Generator(args.ngf)
    discriminator = MatchingDiscriminator(64, args.ngf)

    generator.apply(initialize_weights)
    discriminator.apply(initialize_weights)

    trainer = StackGANTrainer(
        stage=1,
        generator=generator,
        discriminator=discriminator,
        device=device,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        use_amp=not args.disable_amp,
    )

    start_epoch = 1

    if args.resume:
        start_epoch = trainer.resume(args.resume)

    trainer.fit(
        loader=loader,
        epochs=args.epochs,
        start_epoch=start_epoch,
    )


if __name__ == "__main__":
    main()
