
"""Train StackGAN Stage-II."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from stackgan.stackgan_data import CUBStackGANDataset
from stackgan.stackgan_models import (
    MatchingDiscriminator,
    Stage1Generator,
    Stage2Generator,
    initialize_weights,
)
from stackgan.stackgan_trainer import StackGANTrainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train StackGAN Stage-II (256x256)."
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--data-dir", default="data/stackgan/birds")
    parser.add_argument("--output-dir", default="outputs/stackgan/stage2")
    parser.add_argument(
        "--stage1-checkpoint",
        default="outputs/stackgan/stage1/checkpoints/latest.pt",
    )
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

    stage1_checkpoint = Path(args.stage1_checkpoint)

    if not stage1_checkpoint.is_file():
        raise FileNotFoundError(
            f"Stage-I checkpoint not found: {stage1_checkpoint}"
        )

    logging.info("Stage-II training")
    logging.info("Device: %s", device)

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

    stage1_generator = Stage1Generator(args.ngf).to(device)

    checkpoint = torch.load(
        stage1_checkpoint,
        map_location=device,
        weights_only=False,
    )

    stage1_generator.load_state_dict(checkpoint["generator"])
    stage1_generator.eval()

    for parameter in stage1_generator.parameters():
        parameter.requires_grad_(False)

    generator = Stage2Generator(args.ngf)
    discriminator = MatchingDiscriminator(256, args.ngf)

    generator.apply(initialize_weights)
    discriminator.apply(initialize_weights)

    trainer = StackGANTrainer(
        stage=2,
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
        stage1_generator=stage1_generator,
    )


if __name__ == "__main__":
    main()
