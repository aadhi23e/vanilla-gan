
"""Training loops for both StackGAN-v1 stages."""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from stackgan.stackgan_models import (
    Stage1Generator,
    Stage2Generator,
    MatchingDiscriminator,
    kl_loss,
)

LOGGER = logging.getLogger(__name__)


class StackGANTrainer:
    def __init__(
        self,
        stage: int,
        generator: nn.Module,
        discriminator: nn.Module,
        device: torch.device,
        output_dir: str | Path,
        learning_rate: float = 0.0002,
        beta1: float = 0.5,
        use_amp: bool = True,
    ) -> None:
        self.stage = stage
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.device = device

        self.output_dir = Path(output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.sample_dir = self.output_dir / "samples"
        self.log_dir = self.output_dir / "logs"

        for directory in (
            self.checkpoint_dir,
            self.sample_dir,
            self.log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.optimizer_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=learning_rate,
            betas=(beta1, 0.999),
        )

        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate,
            betas=(beta1, 0.999),
        )

        self.criterion = nn.BCEWithLogitsLoss()

        self.use_amp = use_amp and device.type == "cuda"

        self.scaler_g = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp,
        )
        self.scaler_d = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp,
        )

        self.history = []

        self.fixed_text = None
        self.fixed_noise = None

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_amp,
        )

    def _memory_log(self):
        if self.device.type != "cuda":
            return

        allocated = torch.cuda.memory_allocated(self.device) / 1024**3
        reserved = torch.cuda.memory_reserved(self.device) / 1024**3
        peak = torch.cuda.max_memory_allocated(self.device) / 1024**3

        LOGGER.info(
            "GPU memory | allocated %.2f GB | reserved %.2f GB "
            "| peak %.2f GB",
            allocated,
            reserved,
            peak,
        )

    def _save_samples(self, epoch: int):
        self.generator.eval()

        with torch.inference_mode():
            with self._autocast():
                if self.stage == 1:
                    generated, _, _ = self.generator(
                        self.fixed_text,
                        self.fixed_noise,
                    )
                else:
                    generated, _, _ = self.generator(
                        self.fixed_images,
                        self.fixed_text,
                    )

            generated = generated.float().cpu()

            save_image(
                generated,
                self.sample_dir / f"epoch_{epoch:04d}.png",
                nrow=4,
                normalize=True,
                value_range=(-1, 1),
            )

        self.generator.train()

    def save_checkpoint(self, epoch: int):
        state = {
            "stage": self.stage,
            "epoch": epoch,
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "optimizer_g": self.optimizer_g.state_dict(),
            "optimizer_d": self.optimizer_d.state_dict(),
            "scaler_g": self.scaler_g.state_dict(),
            "scaler_d": self.scaler_d.state_dict(),
            "history": self.history,
        }

        path = self.checkpoint_dir / f"epoch_{epoch:04d}.pt"
        temporary = path.with_suffix(".tmp")

        torch.save(state, temporary)
        temporary.replace(path)

        torch.save(
            state,
            self.checkpoint_dir / "latest.pt",
        )

        LOGGER.info("Checkpoint saved: %s", path)

    def resume(self, checkpoint_path: str | Path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        if checkpoint["stage"] != self.stage:
            raise ValueError("Checkpoint belongs to another stage.")

        self.generator.load_state_dict(checkpoint["generator"])
        self.discriminator.load_state_dict(
            checkpoint["discriminator"]
        )

        self.optimizer_g.load_state_dict(checkpoint["optimizer_g"])
        self.optimizer_d.load_state_dict(checkpoint["optimizer_d"])

        self.scaler_g.load_state_dict(
            checkpoint.get("scaler_g", {})
        )
        self.scaler_d.load_state_dict(
            checkpoint.get("scaler_d", {})
        )

        self.history = checkpoint.get("history", [])

        LOGGER.info(
            "Resuming Stage %s from epoch %s",
            self.stage,
            checkpoint["epoch"],
        )

        return int(checkpoint["epoch"]) + 1

    def _train_discriminator(
        self,
        real_images,
        fake_images,
        text,
    ):
        batch_size = real_images.size(0)

        wrong_text = torch.roll(text, shifts=1, dims=0)

        self.optimizer_d.zero_grad(set_to_none=True)

        with self._autocast():
            real_logits = self.discriminator(real_images, text)
            wrong_logits = self.discriminator(real_images, wrong_text)
            fake_logits = self.discriminator(fake_images.detach(), text)

            loss_real = self.criterion(
                real_logits,
                torch.ones_like(real_logits),
            )

            loss_wrong = self.criterion(
                wrong_logits,
                torch.zeros_like(wrong_logits),
            )

            loss_fake = self.criterion(
                fake_logits,
                torch.zeros_like(fake_logits),
            )

            loss_d = loss_real + 0.5 * (loss_wrong + loss_fake)

        self.scaler_d.scale(loss_d).backward()
        self.scaler_d.step(self.optimizer_d)
        self.scaler_d.update()

        return loss_d.detach()

    def _train_generator(
        self,
        real_images,
        text,
        stage1_images=None,
    ):
        self.optimizer_g.zero_grad(set_to_none=True)

        for parameter in self.discriminator.parameters():
            parameter.requires_grad_(False)

        try:
            with self._autocast():
                if self.stage == 1:
                    fake_images, mu, logvar = self.generator(text)
                else:
                    fake_images, mu, logvar = self.generator(
                        stage1_images,
                        text,
                    )

                fake_logits = self.discriminator(fake_images, text)

                adversarial_loss = self.criterion(
                    fake_logits,
                    torch.ones_like(fake_logits),
                )

                conditioning_loss = kl_loss(mu.float(), logvar.float())

                loss_g = adversarial_loss + conditioning_loss

            self.scaler_g.scale(loss_g).backward()
            self.scaler_g.step(self.optimizer_g)
            self.scaler_g.update()

        finally:
            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(True)

        return (
            loss_g.detach(),
            adversarial_loss.detach(),
            conditioning_loss.detach(),
        )

    def train_stage1_epoch(self, loader, epoch):
        self.generator.train()
        self.discriminator.train()

        totals = torch.zeros(4, device=self.device)
        count = 0

        progress = tqdm(
            loader,
            desc=f"Stage I | Epoch {epoch}",
            dynamic_ncols=True,
        )

        for step, (real64, _, text, _) in enumerate(progress):
            real64 = real64.to(self.device, non_blocking=True)
            text = text.to(self.device, non_blocking=True)

            with torch.no_grad(), self._autocast():
                fake64, _, _ = self.generator(text)

            loss_d = self._train_discriminator(
                real64,
                fake64,
                text,
            )

            loss_g, adv_g, ca_g = self._train_generator(
                real64,
                text,
            )

            totals += torch.stack(
                (loss_d, loss_g, adv_g, ca_g)
            )

            count += 1

            if step % 20 == 0:
                averages = totals / count
                progress.set_postfix(
                    D=f"{averages[0].item():.4f}",
                    G=f"{averages[1].item():.4f}",
                )

        return (totals / max(count, 1)).cpu().tolist()

    def train_stage2_epoch(
        self,
        loader,
        stage1_generator,
        epoch,
    ):
        self.generator.train()
        self.discriminator.train()
        stage1_generator.eval()

        totals = torch.zeros(4, device=self.device)
        count = 0

        progress = tqdm(
            loader,
            desc=f"Stage II | Epoch {epoch}",
            dynamic_ncols=True,
        )

        for step, (_, real256, text, _) in enumerate(progress):
            real256 = real256.to(self.device, non_blocking=True)
            text = text.to(self.device, non_blocking=True)

            with torch.no_grad(), self._autocast():
                fake64, _, _ = stage1_generator(text)

            loss_d = self._train_discriminator(
                real256,
                torch.zeros_like(real256),
                text,
            ) if False else None

            self.optimizer_d.zero_grad(set_to_none=True)

            with self._autocast():
                real_logits = self.discriminator(real256, text)

                wrong_text = torch.roll(text, shifts=1, dims=0)
                wrong_logits = self.discriminator(
                    real256,
                    wrong_text,
                )

                fake256, _, _ = self.generator(fake64.detach(), text)
                fake_logits = self.discriminator(
                    fake256.detach(),
                    text,
                )

                loss_real = self.criterion(
                    real_logits,
                    torch.ones_like(real_logits),
                )

                loss_wrong = self.criterion(
                    wrong_logits,
                    torch.zeros_like(wrong_logits),
                )

                loss_fake = self.criterion(
                    fake_logits,
                    torch.zeros_like(fake_logits),
                )

                loss_d = loss_real + 0.5 * (
                    loss_wrong + loss_fake
                )

            self.scaler_d.scale(loss_d).backward()
            self.scaler_d.step(self.optimizer_d)
            self.scaler_d.update()

            loss_g, adv_g, ca_g = self._train_generator(
                real256,
                text,
                fake64.detach(),
            )

            totals += torch.stack(
                (loss_d.detach(), loss_g, adv_g, ca_g)
            )

            count += 1

            if step % 20 == 0:
                averages = totals / count
                progress.set_postfix(
                    D=f"{averages[0].item():.4f}",
                    G=f"{averages[1].item():.4f}",
                )

        return (totals / max(count, 1)).cpu().tolist()

    def fit(
        self,
        loader: DataLoader,
        epochs: int,
        start_epoch: int = 1,
        stage1_generator=None,
    ):
        if self.stage == 2:
            if stage1_generator is None:
                raise ValueError(
                    "Stage II requires a trained Stage-I generator."
                )

            stage1_generator = stage1_generator.to(self.device).eval()

            for parameter in stage1_generator.parameters():
                parameter.requires_grad_(False)

        self.fixed_text = torch.randn(
            16, 1024, device=self.device
        )

        self.fixed_noise = torch.randn(
            16, 100, device=self.device
        )

        self.fixed_images = torch.zeros(
            16, 3, 64, 64, device=self.device
        )

        for epoch in range(start_epoch, epochs + 1):
            start = time.perf_counter()

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            if self.stage == 1:
                metrics = self.train_stage1_epoch(loader, epoch)
            else:
                metrics = self.train_stage2_epoch(
                    loader,
                    stage1_generator,
                    epoch,
                )

            elapsed = time.perf_counter() - start

            row = {
                "epoch": epoch,
                "d_loss": metrics[0],
                "g_loss": metrics[1],
                "g_adversarial": metrics[2],
                "ca_loss": metrics[3],
                "seconds": elapsed,
            }

            self.history.append(row)

            self._save_metrics()
            self._save_samples(epoch)
            self.save_checkpoint(epoch)

            LOGGER.info(
                "Stage %s | Epoch %s/%s | D %.4f | G %.4f "
                "| Adv %.4f | KL %.4f | %.1fs",
                self.stage,
                epoch,
                epochs,
                metrics[0],
                metrics[1],
                metrics[2],
                metrics[3],
                elapsed,
            )

            self._memory_log()

    def _save_metrics(self):
        path = self.log_dir / "metrics.csv"

        with path.open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(self.history[0].keys()),
            )
            writer.writeheader()
            writer.writerows(self.history)
