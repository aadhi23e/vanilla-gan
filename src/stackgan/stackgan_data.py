
"""Memory-conscious CUB dataset for StackGAN-v1."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CUBStackGANDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: int = 256,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = image_size

        split_root = self.root / split
        cub_root = self.root / "CUB_200_2011"

        def load_pickle(name: str):
            with (split_root / name).open("rb") as file:
                return pickle.load(file, encoding="latin1")

        self.embeddings = load_pickle(
            "char-CNN-RNN-embeddings.pickle"
        )
        self.filenames = load_pickle("filenames.pickle")

        if isinstance(self.embeddings, dict):
            self.embeddings = list(self.embeddings.values())

        self.images_root = cub_root / "images"

        self.image_paths = {}
        with (cub_root / "images.txt").open() as file:
            for line in file:
                image_id, filename = line.strip().split(maxsplit=1)
                self.image_paths[filename] = filename

        self.boxes = {}
        with (cub_root / "bounding_boxes.txt").open() as file:
            for line in file:
                values = line.strip().split()
                image_id = int(values[0])
                x, y, width, height = map(float, values[1:])

                self.boxes[image_id] = (x, y, width, height)

        self.image_ids = {}
        with (cub_root / "images.txt").open() as file:
            for line in file:
                image_id, filename = line.strip().split(maxsplit=1)
                self.image_ids[filename] = int(image_id)

        if len(self.embeddings) != len(self.filenames):
            raise ValueError(
                f"{split}: embedding and filename counts differ."
            )

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize((0.5,) * 3, (0.5,) * 3),
            ]
        )

    def __len__(self) -> int:
        return len(self.filenames)

    def _load_image(self, filename: str) -> Image.Image:
        path = self.images_root / filename

        image = Image.open(path).convert("RGB")

        image_id = self.image_ids.get(filename)
        box = self.boxes.get(image_id)

        if box is not None:
            x, y, width, height = box

            # Expand the bounding box slightly to retain visual context.
            cx = x + width / 2
            cy = y + height / 2
            side = max(width, height) * 1.25

            left = max(0, int(cx - side / 2))
            top = max(0, int(cy - side / 2))
            right = min(image.width, int(cx + side / 2))
            bottom = min(image.height, int(cy + side / 2))

            if right > left and bottom > top:
                image = image.crop((left, top, right, bottom))

        return image

    def __getitem__(self, index: int):
        filename = str(self.filenames[index])

        image = self._load_image(filename)

        image_256 = self.transform(image)
        image_64 = transforms.functional.resize(
            image_256,
            [64, 64],
            interpolation=transforms.InterpolationMode.BICUBIC,
        )

        embedding = np.asarray(
            self.embeddings[index],
            dtype=np.float32,
        )

        if embedding.ndim == 1:
            embedding = embedding[None, :]

        if embedding.shape[-1] != 1024:
            raise ValueError(
                f"Expected 1024-dimensional embeddings, got "
                f"{embedding.shape}"
            )

        caption_index = random.randrange(len(embedding))
        embedding = torch.from_numpy(
            embedding[caption_index].copy()
        )

        return image_64, image_256, embedding, filename
