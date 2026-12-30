
"""Tests for DCGAN models."""

import torch

from dcgan.dcgan_models import DCDiscriminator, DCGenerator


def test_grayscale_generator_output_shape():
    generator = DCGenerator(
        latent_dim=100,
        image_channels=1,
        base_channels=8,
    )

    noise = torch.randn(2, 100)
    images = generator(noise)

    assert images.shape == (2, 1, 128, 128)


def test_rgb_generator_output_shape():
    generator = DCGenerator(
        latent_dim=100,
        image_channels=3,
        base_channels=8,
    )

    noise = torch.randn(2, 100)
    images = generator(noise)

    assert images.shape == (2, 3, 128, 128)


def test_generator_output_range():
    generator = DCGenerator(base_channels=8)

    images = generator(torch.randn(2, 100))

    assert images.min().item() >= -1.0
    assert images.max().item() <= 1.0


def test_grayscale_discriminator_output_shape():
    discriminator = DCDiscriminator(
        image_channels=1,
        base_channels=8,
    )

    images = torch.randn(2, 1, 128, 128)
    logits = discriminator(images)

    assert logits.shape == (2, 1)


def test_rgb_discriminator_output_shape():
    discriminator = DCDiscriminator(
        image_channels=3,
        base_channels=8,
    )

    images = torch.randn(2, 3, 128, 128)
    logits = discriminator(images)

    assert logits.shape == (2, 1)


def test_generator_backward():
    generator = DCGenerator(base_channels=8)
    noise = torch.randn(2, 100)

    images = generator(noise)
    images.mean().backward()

    assert generator.project[0].weight.grad is not None
