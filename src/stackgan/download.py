
"""Download and prepare the StackGAN CUB dataset.

Dataset:
    KAKIZHOU/CUB-200 (Hugging Face)

Output:
    data/stackgan/birds/
        CUB_200_2011/
        train/
        test/
"""

from __future__ import annotations

import logging
import shutil
import tarfile
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from tqdm import tqdm

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data" / "stackgan" / "birds"
DOWNLOAD_ROOT = DATA_ROOT / "_downloads"
HF_CACHE_ROOT = DOWNLOAD_ROOT / "huggingface"

CUB_URL = (
    "https://data.caltech.edu/records/65de6-vp158/files/"
    "CUB_200_2011.tgz?download=1"
)

HF_REPO_ID = "KAKIZHOU/CUB-200"
HF_REPO_TYPE = "dataset"

SPLITS = ("train", "test")

REQUIRED_FILES = (
    "char-CNN-RNN-embeddings.pickle",
    "filenames.pickle",
    "class_info.pickle",
)

CUB_REQUIRED_FILES = (
    "bounding_boxes.txt",
    "images.txt",
    "image_class_labels.txt",
    "train_test_split.txt",
)


def download_file(
    url: str,
    destination: Path,
    *,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download a file with a progress bar and partial-file cleanup."""

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        LOGGER.info("Already downloaded: %s", destination.name)
        return destination

    temporary_path = destination.with_suffix(
        destination.suffix + ".part"
    )

    LOGGER.info("Downloading: %s", destination.name)

    try:
        with requests.get(
            url,
            stream=True,
            timeout=(30, 120),
        ) as response:
            response.raise_for_status()

            total_size = int(
                response.headers.get("content-length", 0)
            )

            with (
                temporary_path.open("wb") as file,
                tqdm(
                    total=total_size or None,
                    unit="B",
                    unit_scale=True,
                    desc=destination.name,
                ) as progress,
            ):
                for chunk in response.iter_content(
                    chunk_size=chunk_size
                ):
                    if not chunk:
                        continue

                    file.write(chunk)
                    progress.update(len(chunk))

        if not temporary_path.exists() or temporary_path.stat().st_size == 0:
            raise RuntimeError("Downloaded archive is empty.")

        temporary_path.replace(destination)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return destination


def download_cub() -> Path:
    """Download and extract CUB-200-2011."""

    cub_root = DATA_ROOT / "CUB_200_2011"
    images_root = cub_root / "images"

    if images_root.exists() and any(images_root.iterdir()):
        LOGGER.info("CUB images already exist.")
    else:
        archive_path = DOWNLOAD_ROOT / "CUB_200_2011.tgz"

        DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)

        download_file(CUB_URL, archive_path)

        LOGGER.info("Extracting CUB dataset...")

        extract_archive(archive_path, DATA_ROOT)

    missing = [
        name
        for name in CUB_REQUIRED_FILES
        if not (cub_root / name).is_file()
    ]

    if not images_root.exists() or missing:
        raise RuntimeError(
            "CUB dataset is incomplete. "
            f"Missing metadata: {missing}. "
            f"Expected images at: {images_root}"
        )

    LOGGER.info("CUB dataset is ready: %s", cub_root)

    return cub_root


def download_embeddings() -> None:
    """Download original StackGAN embeddings from Hugging Face."""

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    HF_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Downloading StackGAN embeddings from Hugging Face.")
    LOGGER.info("Repository: %s", HF_REPO_ID)

    for split in SPLITS:
        split_root = DATA_ROOT / split
        split_root.mkdir(parents=True, exist_ok=True)

        LOGGER.info("=" * 60)
        LOGGER.info("Downloading %s split", split.upper())
        LOGGER.info("=" * 60)

        for filename in REQUIRED_FILES:
            destination = split_root / filename

            if destination.exists() and destination.stat().st_size > 0:
                LOGGER.info(
                    "Already exists: %s/%s",
                    split,
                    filename,
                )
                continue

            repository_path = f"{split}/{filename}"

            LOGGER.info("Downloading %s", repository_path)

            cached_path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=repository_path,
                repo_type=HF_REPO_TYPE,
                cache_dir=str(HF_CACHE_ROOT),
                resume_download=True,
            )

            cached_path = Path(cached_path)

            if not cached_path.is_file() or cached_path.stat().st_size == 0:
                raise RuntimeError(
                    f"Invalid Hugging Face download: {repository_path}"
                )

            shutil.copy2(cached_path, destination)

            LOGGER.info(
                "Saved: %s (%.2f MB)",
                destination,
                destination.stat().st_size / (1024 * 1024),
            )

    validate_embeddings()

    LOGGER.info("All StackGAN embeddings downloaded successfully.")


def validate_embeddings() -> None:
    """Verify that all required files exist for both splits."""

    missing: list[str] = []

    for split in SPLITS:
        for filename in REQUIRED_FILES:
            path = DATA_ROOT / split / filename

            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path))

    if missing:
        raise RuntimeError(
            "StackGAN embedding dataset is incomplete:\n"
            + "\n".join(missing)
        )


def extract_archive(
    archive_path: Path,
    destination: Path,
) -> None:
    """Safely extract ZIP and TAR archives."""

    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()

    if zipfile.is_zipfile(archive_path):
        LOGGER.info("Extracting ZIP: %s", archive_path.name)

        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                target = (
                    destination / member.filename
                ).resolve()

                if not target.is_relative_to(resolved_destination):
                    raise RuntimeError(
                        f"Unsafe ZIP path: {member.filename}"
                    )

            archive.extractall(destination)

        return

    if tarfile.is_tarfile(archive_path):
        LOGGER.info("Extracting TAR: %s", archive_path.name)

        with tarfile.open(archive_path, "r:*") as archive:
            archive.extractall(
                destination,
                filter="data",
            )

        return

    raise ValueError(
        f"Unsupported or invalid archive: {archive_path}"
    )


def prepare_dataset() -> None:
    """Prepare the complete StackGAN CUB dataset."""

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    LOGGER.info("=" * 65)
    LOGGER.info("STACKGAN DATASET PREPARATION")
    LOGGER.info("=" * 65)

    LOGGER.info("Dataset directory: %s", DATA_ROOT)

    download_cub()
    download_embeddings()

    LOGGER.info("=" * 65)
    LOGGER.info("DATASET PREPARATION COMPLETED")
    LOGGER.info("=" * 65)

    for split in SPLITS:
        LOGGER.info("%s directory: %s", split, DATA_ROOT / split)

    LOGGER.info("CUB directory: %s", DATA_ROOT / "CUB_200_2011")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    prepare_dataset()
