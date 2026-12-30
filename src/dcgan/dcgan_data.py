
"""Dataset preparation for 128x128 DCGAN experiments."""

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder


IMAGE_SIZE = 128


def build_dcgan_dataset(
    name: str,
    data_dir: str | Path = "data",
) -> tuple:
    """Build a 128x128 dataset for DCGAN."""

    data_dir = Path(data_dir)

    if name in {"mnist", "fashion-mnist"}:
        transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

        dataset_class = (
            datasets.MNIST
            if name == "mnist"
            else datasets.FashionMNIST
        )

        dataset = dataset_class(
            root=data_dir,
            train=True,
            download=True,
            transform=transform,
        )

        return dataset, 1

    if name == "afhq":
        afhq_dir = data_dir / "afhq"

        train_dir = (
            afhq_dir / "train"
            if (afhq_dir / "train").is_dir()
            else afhq_dir
        )

        if not train_dir.is_dir():
            raise FileNotFoundError(
                f"AFHQ directory not found: {train_dir}"
            )

        transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.5, 0.5, 0.5),
                    (0.5, 0.5, 0.5),
                ),
            ]
        )

        dataset = ImageFolder(
            root=train_dir,
            transform=transform,
        )

        if not dataset.classes:
            raise RuntimeError("No AFHQ image classes found.")

        return dataset, 3

    raise ValueError(f"Unsupported dataset: {name}")


def build_dcgan_dataloader(
    dataset,
    batch_size: int,
    device: str,
    num_workers: int = 2,
) -> DataLoader:
    """Create a DataLoader for DCGAN training."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
