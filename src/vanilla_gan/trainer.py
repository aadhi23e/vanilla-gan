"""Vanilla GAN training engine."""

from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from vanilla_gan.models import Discriminator, Generator
from vanilla_gan.utils import (
    append_metrics,
    plot_losses,
    save_checkpoint,
    save_samples,
)


class GANTrainer:
    """Train a Vanilla GAN using alternating optimization."""

    def __init__(
        self,
        generator: Generator,
        discriminator: Discriminator,
        latent_dim: int,
        device: torch.device,
        learning_rate: float = 0.0002,
        beta1: float = 0.5,
        output_dir: str | Path = "outputs",
    ) -> None:
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)

        self.latent_dim = latent_dim
        self.device = device

        self.output_dir = Path(output_dir)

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

    def train_epoch(self, dataloader) -> tuple[float, float]:
        """Train both networks for one epoch."""

        self.generator.train()
        self.discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0
        total_samples = 0

        progress = tqdm(
            dataloader,
            desc="Training",
            leave=False,
        )

        for real_images, _ in progress:
            real_images = real_images.to(
                self.device,
                non_blocking=True,
            )

            batch_size = real_images.size(0)

            real_targets = torch.full(
                (batch_size, 1),
                0.9,
                device=self.device,
            )

            fake_targets = torch.zeros(
                batch_size,
                1,
                device=self.device,
            )

            # ---------------------------------
            # 1. Train the Discriminator
            # ---------------------------------

            self.optimizer_d.zero_grad(set_to_none=True)

            real_logits = self.discriminator(real_images)

            with torch.no_grad():
                noise = torch.randn(
                    batch_size,
                    self.latent_dim,
                    device=self.device,
                )

                fake_images = self.generator(noise)

            fake_logits = self.discriminator(fake_images)

            real_loss = self.criterion(
                real_logits,
                real_targets,
            )

            fake_loss = self.criterion(
                fake_logits,
                fake_targets,
            )

            discriminator_loss = (
                real_loss + fake_loss
            ) * 0.5

            discriminator_loss.backward()
            self.optimizer_d.step()

            # ---------------------------------
            # 2. Train the Generator
            # ---------------------------------

            self.optimizer_g.zero_grad(set_to_none=True)

            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(False)

            noise = torch.randn(
                batch_size,
                self.latent_dim,
                device=self.device,
            )

            generated_images = self.generator(noise)

            generated_logits = self.discriminator(
                generated_images
            )

            generator_loss = self.criterion(
                generated_logits,
                torch.ones(
                    batch_size,
                    1,
                    device=self.device,
                ),
            )

            generator_loss.backward()
            self.optimizer_g.step()

            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(True)

            # ---------------------------------
            # 3. Record metrics
            # ---------------------------------

            total_g_loss += generator_loss.item() * batch_size
            total_d_loss += discriminator_loss.item() * batch_size

            total_samples += batch_size

            progress.set_postfix(
                {
                    "G": f"{generator_loss.item():.4f}",
                    "D": f"{discriminator_loss.item():.4f}",
                }
            )

        return (
            total_g_loss / total_samples,
            total_d_loss / total_samples,
        )

    def resume(self, checkpoint_path: str | Path) -> int:
        """Restore models and optimizer states."""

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

        return checkpoint["epoch"] + 1

    def fit(
        self,
        dataloader,
        epochs: int,
        config: dict,
        start_epoch: int = 1,
    ) -> None:
        """Run the complete training process."""

        metrics_path = self.log_dir / "metrics.csv"
        loss_plot_path = self.log_dir / "losses.png"

        for epoch in range(start_epoch, epochs + 1):
            generator_loss, discriminator_loss = (
                self.train_epoch(dataloader)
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
                f"Epoch [{epoch}/{epochs}] "
                f"G Loss: {generator_loss:.4f} | "
                f"D Loss: {discriminator_loss:.4f}"
            )

        print("\nTraining completed.")
        print(f"Outputs: {self.output_dir.resolve()}")