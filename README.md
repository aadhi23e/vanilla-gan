# Vanilla GAN

A PyTorch implementation of Vanilla Generative Adversarial
Networks (GANs) trained locally using NVIDIA CUDA.

The project explores image generation through adversarial
training on MNIST, Fashion-MNIST, and CelebA.

## Features

- Fully connected Generator and Discriminator
- Vanilla GAN architecture
- PyTorch CUDA acceleration
- Independent dataset experiments
- Reproducible training
- Training loss visualization
- Generated image grids
- Model checkpointing
- Training resumption
- Image generation from saved checkpoints
- CLI-based training configuration

## Architecture

### Generator

Random latent vector
    -> Linear layers
    -> Batch Normalization
    -> ReLU
    -> Tanh
    -> Generated image

### Discriminator

Input image
    -> Flatten
    -> Linear layers
    -> LeakyReLU
    -> Real/Fake logit

## Datasets

| Dataset | Image size | Channels |
|---------|------------|----------|
| MNIST | 28x28 | 1 |
| Fashion-MNIST | 28x28 | 1 |
| CelebA | 32x32 | 3 |

Each dataset is trained independently using newly initialized
Generator and Discriminator models.

## Installation

Python 3.12 is recommended.

Install PyTorch with a CUDA-enabled wheel:

    pip install torch torchvision

Select the appropriate CUDA build from:

https://pytorch.org/get-started/locally/

Install the remaining dependencies:

    pip install -r requirements.txt

Install the project:

    pip install -e .

## Training

MNIST:

    python scripts/train.py --dataset mnist --epochs 100

Fashion-MNIST:

    python scripts/train.py --dataset fashion-mnist --epochs 100

CelebA:

    python scripts/train.py --dataset celeba \
        --celeba-dir data/celeba/img_align_celeba \
        --epochs 100

## Generate images

    python -m vanilla_gan.generate \
        --checkpoint outputs/mnist/checkpoints/latest.pt \
        --count 64 \
        --output outputs/generated/mnist.png

## Resume training

    python scripts/train.py \
        --dataset mnist \
        --epochs 150 \
        --resume outputs/mnist/checkpoints/latest.pt

The epochs argument specifies the final target epoch.

## Testing

    pytest -v

## Code quality

    ruff check .
    ruff format --check .

## Outputs

    outputs/
        mnist/
            samples/
            checkpoints/
            logs/
        fashion-mnist/
            samples/
            checkpoints/
            logs/
        celeba/
            samples/
            checkpoints/
            logs/

## License

MIT