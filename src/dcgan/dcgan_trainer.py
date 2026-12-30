
"""DCGAN training engine."""

from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from dcgan.dcgan_models import DCDiscriminator, DCGenerator
from dcgan.utils import (
    append_metrics,
    plot_losses,
    save_checkpoint,
    save_samples,
)


class DCGANTrainer:
    """Train a convolutional GAN using alternating optimization."""

    def __init__(
        self,
        generator: DCGenerator,
        discriminator: DCDiscriminator,
        latent_dim: int,
        device: torch.device,
        learning_rate: float = 0.0002,
        beta1: float = 0.5,
        output_dir: str | Path = "outputs",
        use_amp: bool = True,
    ) -> None:
        self.device = device
        self.latent_dim = latent_dim
        self.output_dir = Path(output_dir)

        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)

        # Mixed precision is enabled only when CUDA is available and requested.
        self.use_amp = use_amp and device.type == "cuda"

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp,
        )

        self.sample_dir = self.output_dir / "samples"
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"

        for directory in (
            self.sample_dir,
            self.checkpoint_dir,
            self.log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer_g = Adam(
            self.generator.parameters(),
            lr=learning_rate,
            betas=(beta1, 0.999),
        )

        self.optimizer_d = Adam(
            self.discriminator.parameters(),
            lr=learning_rate,
            betas=(beta1, 0.999),
        )

        self.fixed_noise = torch.randn(
            64,
            latent_dim,
            device=device,
        )

        self.history = {
            "generator": [],
            "discriminator": [],
        }

        print(f"Automatic mixed precision: {self.use_amp}")

    def _autocast(self):
        """Return the appropriate mixed-precision context."""
        if self.use_amp:
            return torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            )

        return nullcontext()

    def _print_gpu_memory(self, label: str) -> None:
        """Print current and peak CUDA memory consumption."""
        if self.device.type != "cuda":
            return

        torch.cuda.synchronize(self.device)

        allocated = (
            torch.cuda.memory_allocated(self.device) / 1024**3
        )
        reserved = (
            torch.cuda.memory_reserved(self.device) / 1024**3
        )
        peak = (
            torch.cuda.max_memory_allocated(self.device) / 1024**3
        )

        print(
            f"\n[{label}] "
            f"VRAM allocated: {allocated:.2f} GB | "
            f"reserved: {reserved:.2f} GB | "
            f"peak: {peak:.2f} GB"
        )

    def train_epoch(self, dataloader) -> tuple[float, float]:
        self.generator.train()
        self.discriminator.train()

        total_g_loss = torch.zeros(
            (),
            device=self.device,
        )
        total_d_loss = torch.zeros(
            (),
            device=self.device,
        )

        total_samples = 0

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        progress = tqdm(
            dataloader,
            desc="DCGAN training",
            leave=True,
        )

        for batch_idx, (real_images, _) in enumerate(progress, start=1):
            # Transfer real images to the GPU.
            real_images = real_images.to(
                self.device,
                non_blocking=True,
            )

            batch_size = real_images.size(0)

            real_targets = torch.ones(
                batch_size,
                1,
                device=self.device,
            )

            fake_targets = torch.zeros(
                batch_size,
                1,
                device=self.device,
            )

            # -------------------------------------------------
            # 1. Train discriminator
            # -------------------------------------------------

            self.optimizer_d.zero_grad(set_to_none=True)

            # Real images.
            with self._autocast():
                real_logits = self.discriminator(real_images)

                real_loss = self.criterion(
                    real_logits,
                    real_targets,
                )

            # Fake images.
            noise = torch.randn(
                batch_size,
                self.latent_dim,
                device=self.device,
            )

            with torch.no_grad():
                with self._autocast():
                    fake_images = self.generator(noise)

            with self._autocast():
                fake_logits = self.discriminator(fake_images)

                fake_loss = self.criterion(
                    fake_logits,
                    fake_targets,
                )

                discriminator_loss = (
                    real_loss + fake_loss
                ) * 0.5

            self.scaler.scale(discriminator_loss).backward()
            self.scaler.step(self.optimizer_d)

            # -------------------------------------------------
            # 2. Train generator
            # -------------------------------------------------

            self.optimizer_g.zero_grad(set_to_none=True)

            # Freeze discriminator weights while retaining
            # gradient propagation through it to the generator.
            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(False)

            try:
                noise = torch.randn(
                    batch_size,
                    self.latent_dim,
                    device=self.device,
                )

                with self._autocast():
                    generated_images = self.generator(noise)

                    generated_logits = self.discriminator(
                        generated_images
                    )

                    generator_loss = self.criterion(
                        generated_logits,
                        real_targets,
                    )

                self.scaler.scale(generator_loss).backward()
                self.scaler.step(self.optimizer_g)

            finally:
                for parameter in self.discriminator.parameters():
                    parameter.requires_grad_(True)

            # Update the scale after both optimizer steps.
            self.scaler.update()

            # Accumulate losses on GPU.
            # Avoid synchronizing with the CPU on every batch.
            total_g_loss += (
                generator_loss.detach() * batch_size
            )

            total_d_loss += (
                discriminator_loss.detach() * batch_size
            )

            total_samples += batch_size

            # Report GPU memory after the first complete batch.
            if batch_idx == 1:
                self._print_gpu_memory("After first training batch")

                print(
                    "Training batch device:",
                    real_images.device,
                )
                print(
                    "Training batch shape:",
                    tuple(real_images.shape),
                )

            # Update tqdm periodically instead of forcing a
            # CPU/GPU synchronization on every iteration.
            if batch_idx % 50 == 0 or batch_idx == len(dataloader):
                progress.set_postfix(
                    G=f"{generator_loss.detach().item():.4f}",
                    D=f"{discriminator_loss.detach().item():.4f}",
                )

        if total_samples == 0:
            raise RuntimeError(
                "No complete training batches available."
            )

        generator_epoch_loss = (
            total_g_loss / total_samples
        ).item()

        discriminator_epoch_loss = (
            total_d_loss / total_samples
        ).item()

        self._print_gpu_memory("End of training epoch")

        return (
            generator_epoch_loss,
            discriminator_epoch_loss,
        )

    def resume(self, checkpoint_path: str | Path) -> int:
        """Restore model and optimizer states from a checkpoint."""
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        self.generator.load_state_dict(
            checkpoint["generator"]
        )

        self.discriminator.load_state_dict(
            checkpoint["discriminator"]
        )

        self.optimizer_g.load_state_dict(
            checkpoint["optimizer_g"]
        )

        self.optimizer_d.load_state_dict(
            checkpoint["optimizer_d"]
        )

        if "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])

        return checkpoint["epoch"] + 1

    def fit(
        self,
        dataloader,
        epochs: int,
        config: dict,
        start_epoch: int = 1,
    ) -> None:
        """Run the complete DCGAN training process."""
        metrics_path = self.log_dir / "metrics.csv"
        loss_plot_path = self.log_dir / "losses.png"

        for epoch in range(start_epoch, epochs + 1):
            print(
                f"\n{'=' * 60}\n"
                f"Epoch {epoch}/{epochs}\n"
                f"{'=' * 60}"
            )

            generator_loss, discriminator_loss = self.train_epoch(
                dataloader
            )

            self.history["generator"].append(generator_loss)
            self.history["discriminator"].append(discriminator_loss)

            append_metrics(
                metrics_path,
                epoch,
                generator_loss,
                discriminator_loss,
            )

            save_samples(
                self.generator,
                self.fixed_noise,
                self.sample_dir / f"epoch_{epoch:04d}.png",
            )

            save_checkpoint(
                self.checkpoint_dir / "latest.pt",
                self.generator,
                self.discriminator,
                self.optimizer_g,
                self.optimizer_d,
                epoch,
                config,
            )

            plot_losses(
                loss_plot_path,
                self.history,
            )

            print(
                f"\nEpoch [{epoch}/{epochs}] "
                f"G Loss: {generator_loss:.4f} | "
                f"D Loss: {discriminator_loss:.4f}"
            )

        print(
            f"\nDCGAN training completed: "
            f"{self.output_dir.resolve()}"
        )
