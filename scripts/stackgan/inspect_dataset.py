
"""Inspect the downloaded StackGAN CUB embedding files."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

ROOT = Path("data/stackgan/birds")
SPLITS = ("train", "test")
FILES = (
    "char-CNN-RNN-embeddings.pickle",
    "filenames.pickle",
    "class_info.pickle",
)


def load_pickle(path: Path):
    with path.open("rb") as file:
        return pickle.load(file, encoding="latin1")


def describe(name: str, value) -> None:
    print(f"\n{name}")
    print("-" * 60)
    print("Type:", type(value))

    if isinstance(value, np.ndarray):
        print("Shape:", value.shape)
        print("Dtype:", value.dtype)
        print("Size:", f"{value.nbytes / (1024 ** 2):.2f} MB")

    elif isinstance(value, (list, tuple)):
        print("Length:", len(value))
        if value:
            print("First item type:", type(value[0]))
            if isinstance(value[0], np.ndarray):
                print("First item shape:", value[0].shape)

    elif isinstance(value, dict):
        print("Keys:", list(value.keys())[:10])


def main() -> None:
    for split in SPLITS:
        print("\n" + "=" * 70)
        print(f"{split.upper()} DATASET")
        print("=" * 70)

        loaded = {}

        for filename in FILES:
            path = ROOT / split / filename

            if not path.exists():
                raise FileNotFoundError(path)

            print(
                f"\nFile: {path}\n"
                f"Size: {path.stat().st_size / (1024 ** 2):.2f} MB"
            )

            loaded[filename] = load_pickle(path)
            describe(filename, loaded[filename])

        embeddings = loaded[FILES[0]]
        filenames = loaded[FILES[1]]
        class_info = loaded[FILES[2]]

        print("\n" + "-" * 60)
        print("PAIRING VALIDATION")
        print("-" * 60)

        print("Embedding count:", len(embeddings))
        print("Filename count:", len(filenames))
        print("Class-info count:", len(class_info))

        if not (
            len(embeddings)
            == len(filenames)
            == len(class_info)
        ):
            raise ValueError(
                f"{split}: embeddings, filenames and class_info "
                "have different lengths."
            )

        first_embedding = np.asarray(embeddings[0])

        print("First embedding shape:", first_embedding.shape)
        print("First filename:", filenames[0])
        print("First class:", class_info[0])

        if first_embedding.shape[-1] != 1024:
            raise ValueError(
                "Expected original 1024-dimensional text embeddings."
            )

        print(f"\n{split.upper()} validation passed.")


if __name__ == "__main__":
    main()
