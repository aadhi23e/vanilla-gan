"""CLI entry point for StackGAN dataset preparation."""

import logging

from stackgan.download import prepare_dataset


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    prepare_dataset()


if __name__ == "__main__":
    main()