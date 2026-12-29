"""Dataset loading and preprocessing."""

from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class FlatImageDataset(Dataset):
    """Load images from a directory containing image files."""

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

    def __init__(
        self,
        root: str | Path,
        transform: transforms.Compose,
    ) -> None:
        self.root = Path(root)

        if not self.root.exists():
            raise FileNotFoundError(
                f"Image directory does not exist: {self.root}"
            )

        self.files = sorted(
            path
            for path in self.root.rglob("*")
            if path.suffix.lower() in self.EXTENSIONS
        )

        if not self.files:
            raise RuntimeError(
                f"No supported images found in {self.root}"
            )

        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        image_path = self.files[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

        return image, 0


def build_dataset(
    name: str,
    data_dir: str | Path,
    celeba_dir: str | Path | None = None,
):
    """Create a dataset and its image preprocessing pipeline."""

    name = name.lower()
    data_dir = Path(data_dir)

    if name in {"mnist", "fashion-mnist"}:
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

        if name == "mnist":
            return datasets.MNIST(
                root=data_dir,
                train=True,
                download=True,
                transform=transform,
            )

        return datasets.FashionMNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=transform,
        )

    if name == "celeba":
        if celeba_dir is None:
            raise ValueError(
                "Provide --celeba-dir for the CelebA dataset."
            )

        transform = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.5, 0.5, 0.5),
                    (0.5, 0.5, 0.5),
                ),
            ]
        )

        return FlatImageDataset(
            root=celeba_dir,
            transform=transform,
        )

    raise ValueError(f"Unsupported dataset: {name}")


def build_dataloader(
    dataset,
    batch_size: int,
    device: str,
    num_workers: int = 2,
) -> DataLoader:
    """Create a DataLoader suitable for local CUDA training."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device == "cuda",
        persistent_workers=num_workers > 0,
        drop_last=True,
    )