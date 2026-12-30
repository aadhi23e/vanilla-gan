# GAN Image Generation

A PyTorch implementation of Generative Adversarial Networks (GANs), exploring image generation through different architectures, including **Vanilla GAN** and **Deep Convolutional GAN (DCGAN)**.

The project uses NVIDIA CUDA acceleration and experiments with multiple image datasets to understand how GAN architectures learn and generate images.

## Features

- Vanilla GAN with fully connected Generator and Discriminator.
- DCGAN with convolutional Generator and Discriminator.
- PyTorch CUDA acceleration.
- Independent training experiments for each dataset.
- Reproducible training with configurable random seeds.
- Training loss visualization.
- Generated image grids.
- Model checkpointing.
- Training resumption.
- Image generation from saved checkpoints.
- Configurable training through command-line arguments.
- Shared dataset storage across architectures.

## Project Structure

```text
vanilla-gan/
├── data/
│   ├── MNIST/
│   ├── FashionMNIST/
│   └── afhq/
│
├── outputs/
│   ├── vanilla_gan/
│   │   ├── mnist/
│   │   └── fashion-mnist/
│   │
│   └── dcgan/
│       ├── mnist/
│       ├── fashion-mnist/
│       └── afhq/
│
├── scripts/
│   ├── vanilla_gan/
│   │   └── train.py
│   │
│   └── dcgan/
│       ├── dcgan_train.py
│       └── dcgan_generate.py
│
├── src/
│   ├── vanilla_gan/
│   │   ├── data.py
│   │   ├── generate.py
│   │   ├── models.py
│   │   ├── trainer.py
│   │   └── utils.py
│   │
│   └── dcgan/
│       ├── __init__.py
│       ├── dcgan_data.py
│       ├── dcgan_models.py
│       └── dcgan_trainer.py
│
├── tests/
│   ├── test_models.py
│   └── test_dcgan.py
│
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Architectures

### 1. Vanilla GAN

The Vanilla GAN uses fully connected neural networks to learn the distribution of the training images.

**Generator**

```text
Random latent vector
        |
        v
Fully connected layers
        |
        v
Batch Normalization
        |
        v
ReLU activations
        |
        v
Tanh
        |
        v
Generated image
```

**Discriminator**

```text
Input image
     |
     v
Flatten
     |
     v
Fully connected layers
     |
     v
LeakyReLU
     |
     v
Real/Fake logit
```

### 2. DCGAN

Deep Convolutional Generative Adversarial Network (DCGAN) uses convolutional operations to learn spatial features and image structures.

**Generator**

```text
Random latent vector
        |
        v
Linear projection
        |
        v
4x4 feature map
        |
        v
Transposed convolution
        |
        v
8x8 feature map
        |
        v
Transposed convolution
        |
        v
16x16 feature map
        |
        v
Transposed convolution
        |
        v
32x32 feature map
        |
        v
Transposed convolution
        |
        v
64x64 feature map
        |
        v
Transposed convolution
        |
        v
128x128 generated image
```

**Discriminator**

```text
128x128 input image
        |
        v
Convolutional layers
        |
        v
Feature extraction
        |
        v
Downsampling
        |
        v
Final real/fake logit
```

The DCGAN implementation uses:

- Transposed convolutions in the Generator.
- Strided convolutions in the Discriminator.
- Batch Normalization.
- ReLU and LeakyReLU activations.
- Tanh output activation.
- BCEWithLogitsLoss.

## Datasets

The project uses three datasets for architecture experiments.

| Dataset | Original resolution | Channels | DCGAN resolution |
|---|---:|---:|---:|
| MNIST | 28x28 | 1 | 128x128 |
| Fashion-MNIST | 28x28 | 1 | 128x128 |
| AFHQ | 512x512 | 3 | 128x128 |

### MNIST

A handwritten digit dataset containing 10 digit classes.

- 60,000 training images.
- 10,000 test images.
- Grayscale images.

### Fashion-MNIST

A clothing and fashion product dataset containing 10 classes.

- 60,000 training images.
- 10,000 test images.
- Grayscale images.

### AFHQ

Animal Faces-HQ is a high-quality image dataset containing three animal categories:

- Cat
- Dog
- Wild

It provides RGB images and is used to explore more complex image generation.

Dataset images are resized to the required resolution during preprocessing.

**Dataset sharing:** Both architectures reuse the same dataset directory. Dataset downloads are not duplicated for separate experiments.

## Installation

### Requirements

- Python 3.12
- PyTorch
- Torchvision
- NVIDIA GPU with compatible CUDA support (optional, but recommended)
- uv

### Environment setup

Create the virtual environment:

```bash
uv venv --python 3.12
```

Activate it:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
uv pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build using the official installation selector:

https://pytorch.org/get-started/locally/

Verify CUDA availability:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Unavailable')"
```

Set the source directory for local package imports:

```bash
export PYTHONPATH="$PWD/src"
```

Set a non-interactive Matplotlib backend for training:

```bash
export MPLBACKEND=Agg
```

These environment variables can be set again whenever a new terminal session is opened.

## Training

Each dataset is trained independently, with a newly initialized Generator and Discriminator.

### Vanilla GAN

MNIST:

```bash
python scripts/vanilla_gan/train.py \
    --dataset mnist \
    --epochs 100 \
    --batch-size 128 \
    --device cuda
```

Fashion-MNIST:

```bash
python scripts/vanilla_gan/train.py \
    --dataset fashion-mnist \
    --epochs 100 \
    --batch-size 128 \
    --device cuda
```

CelebA support is available in the Vanilla GAN data pipeline:

```bash
python scripts/vanilla_gan/train.py \
    --dataset celeba \
    --celeba-dir data/celeba/img_align_celeba \
    --epochs 100 \
    --device cuda
```

### DCGAN

DCGAN experiments generate images at 128x128 resolution.

MNIST:

```bash
python scripts/dcgan/dcgan_train.py \
    --dataset mnist \
    --epochs 100 \
    --batch-size 8 \
    --device cuda
```

Fashion-MNIST:

```bash
python scripts/dcgan/dcgan_train.py \
    --dataset fashion-mnist \
    --epochs 100 \
    --batch-size 8 \
    --device cuda
```

AFHQ:

```bash
python scripts/dcgan/dcgan_train.py \
    --dataset afhq \
    --epochs 100 \
    --batch-size 4 \
    --device cuda \
    --num-workers 2
```

The initial batch sizes are conservative settings for a GPU with limited VRAM. Adjust them after checking memory consumption.

## Generate Images

### Vanilla GAN

```bash
python -m vanilla_gan.generate \
    --checkpoint outputs/vanilla_gan/mnist/checkpoints/latest.pt \
    --count 64 \
    --output outputs/vanilla_gan/generated/mnist.png
```

### DCGAN

MNIST:

```bash
python scripts/dcgan/dcgan_generate.py \
    --checkpoint outputs/dcgan/mnist/checkpoints/latest.pt \
    --count 64 \
    --output outputs/dcgan/generated/mnist.png
```

Fashion-MNIST:

```bash
python scripts/dcgan/dcgan_generate.py \
    --checkpoint outputs/dcgan/fashion-mnist/checkpoints/latest.pt \
    --count 64 \
    --output outputs/dcgan/generated/fashion-mnist.png
```

AFHQ:

```bash
python scripts/dcgan/dcgan_generate.py \
    --checkpoint outputs/dcgan/afhq/checkpoints/latest.pt \
    --count 64 \
    --output outputs/dcgan/generated/afhq.png
```

## Resume Training

Training can be resumed from the latest checkpoint.

Example:

```bash
python scripts/dcgan/dcgan_train.py \
    --dataset mnist \
    --epochs 150 \
    --batch-size 8 \
    --device cuda \
    --resume outputs/dcgan/mnist/checkpoints/latest.pt
```

The `epochs` argument represents the final target epoch.

## Training Outputs

Each experiment maintains its own output directory.

```text
outputs/
├── vanilla_gan/
│   ├── mnist/
│   │   ├── checkpoints/
│   │   ├── logs/
│   │   │   ├── metrics.csv
│   │   │   └── losses.png
│   │   └── samples/
│   │
│   └── fashion-mnist/
│
└── dcgan/
    ├── mnist/
    │   ├── checkpoints/
    │   ├── logs/
    │   └── samples/
    │
    ├── fashion-mnist/
    │   ├── checkpoints/
    │   ├── logs/
    │   └── samples/
    │
    └── afhq/
        ├── checkpoints/
        ├── logs/
        └── samples/
```

### Checkpoints

Training checkpoints contain:

- Generator parameters.
- Discriminator parameters.
- Generator optimizer state.
- Discriminator optimizer state.
- Completed epoch.
- Training configuration.

### Logs

Training metrics are recorded in CSV files, including:

- Epoch.
- Generator loss.
- Discriminator loss.

Loss curves are saved as PNG images.

### Samples

Generated image grids are saved throughout training using fixed latent vectors, allowing visual comparison between epochs.

## Testing

Run the complete test suite:

```bash
pytest tests -v
```

Run architecture-specific tests:

```bash
pytest tests/test_models.py -v
pytest tests/test_dcgan.py -v
```

## Code Quality

Check code using Ruff:

```bash
ruff check .
```

Check formatting:

```bash
ruff format --check .
```

Automatically format:

```bash
ruff format .
```

## Experiments and Comparison

The project explores the differences between fully connected and convolutional GAN architectures.

Planned comparisons include:

- Generated image quality.
- Training stability.
- Generator and Discriminator loss behaviour.
- Training duration.
- GPU memory consumption.
- Performance across different datasets.

For fair architecture comparisons, both models should eventually be trained using the same dataset preprocessing and image resolution.

## Hardware

Development and training environment:

- NVIDIA RTX 3050 Laptop GPU (4 GB VRAM).
- CUDA-enabled PyTorch.
- Linux / WSL environment.

Training configurations are kept relatively small to accommodate available GPU memory.

## License

MIT License.
