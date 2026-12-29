"""Tests for Vanilla GAN models."""

import torch

from vanilla_gan.models import Discriminator, Generator


def test_generator_output_shape():
    generator = Generator(
        latent_dim=100,
        image_channels=1,
        image_size=28,
    )

    noise = torch.randn(8, 100)

    images = generator(noise)

    assert images.shape == (8, 1, 28, 28)


def test_discriminator_output_shape():
    discriminator = Discriminator(
        image_channels=1,
        image_size=28,
    )

    images = torch.randn(8, 1, 28, 28)

    logits = discriminator(images)

    assert logits.shape == (8, 1)


def test_generator_output_range():
    generator = Generator()

    noise = torch.randn(4, 100)

    images = generator(noise)

    assert images.min() >= -1.0
    assert images.max() <= 1.0


def test_generator_backward():
    generator = Generator()

    noise = torch.randn(4, 100)

    images = generator(noise)

    loss = images.mean()
    loss.backward()

    assert any(
        parameter.grad is not None
        for parameter in generator.parameters()
    )


def test_discriminator_backward():
    discriminator = Discriminator()

    images = torch.randn(4, 1, 28, 28)

    logits = discriminator(images)

    loss = logits.mean()
    loss.backward()

    assert any(
        parameter.grad is not None
        for parameter in discriminator.parameters()
    )


def test_rgb_generator():
    generator = Generator(
        latent_dim=100,
        image_channels=3,
        image_size=32,
    )

    noise = torch.randn(4, 100)

    images = generator(noise)

    assert images.shape == (4, 3, 32, 32)