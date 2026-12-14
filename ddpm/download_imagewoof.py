#!/usr/bin/env python3
"""Download and load the ImageWoof dog dataset for grayscale DDPM training.

This module provides:
    - ``BREED_NAMES``: Mapping from the 10 ImageNet synset IDs in ImageWoof to
      human-readable breed names.
    - ``FlatImageDataset``: PyTorch ``Dataset`` that recursively discovers image
      files, resizes and center-crops them, converts them to 1-channel grayscale,
      and normalizes pixel values to ``[-1, 1]``.
    - ``download_imagewoof``: CLI-callable helper that downloads and extracts
      the official fast.ai ``imagewoof2-160.tgz`` archive (~12,954 images).

Usage:
    python3 ddpm/download_imagewoof.py --data-dir ./data/dogs
"""

import argparse
import subprocess
from pathlib import Path
from typing import Dict

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGEWOOF_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz"

BREED_NAMES: Dict[str, str] = {
    "n02086240": "Shih-Tzu",
    "n02087394": "Rhodesian Ridgeback",
    "n02088364": "Beagle",
    "n02089973": "English Foxhound",
    "n02093754": "Border Terrier",
    "n02096294": "Australian Terrier",
    "n02099601": "Golden Retriever",
    "n02105641": "Old English Sheepdog",
    "n02111889": "Samoyed",
    "n02115641": "Dingo",
}


class FlatImageDataset(Dataset):
    """PyTorch Dataset that loads grayscale dog images scaled to ``[-1, 1]``.

    Recursively scans ``root`` for supported image files, resizes the shorter
    edge to ``image_size``, center-crops a square patch, optionally applies
    random horizontal flipping, converts to 1-channel grayscale, and linearly
    maps pixel intensities from ``[0, 1]`` to ``[-1, 1]`` for DDPM training.

    Attributes:
        EXTENSIONS (set[str]): Supported lowercase image file extensions.
        paths (list[Path]): Sorted list of discovered image file paths.
        transform (transforms.Compose): Preprocessing pipeline applied per image.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, root: Path, image_size: int = 128, augment: bool = True) -> None:
        """Initialize the dataset by indexing all images under ``root``.

        Args:
            root: Directory containing image files (searched recursively).
            image_size: Target square spatial resolution (height and width).
            augment: If ``True``, applies ``RandomHorizontalFlip`` during loading.

        Raises:
            RuntimeError: If no supported image files are found under ``root``.
        """
        super().__init__()
        self.paths = sorted(
            p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in self.EXTENSIONS
        )
        if not self.paths:
            raise RuntimeError(f"No images found in {root}")

        # Build deterministic spatial preprocessing + optional horizontal flip
        tfms = [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
        ]
        if augment:
            tfms.append(transforms.RandomHorizontalFlip())
        tfms.extend([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Maps [0, 1] -> [-1, 1]
        ])
        self.transform = transforms.Compose(tfms)

    def __len__(self) -> int:
        """Return the total number of indexed images."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Load and preprocess a single grayscale image tensor.

        Args:
            idx: Zero-based index into ``self.paths``.

        Returns:
            Tensor of shape ``(1, image_size, image_size)`` with values in ``[-1, 1]``.
        """
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB"))


def download_imagewoof(data_dir: Path = Path("./data/dogs")) -> Path:
    """Download and extract the ImageWoof archive if not already present.

    If ``<data_dir>/train`` already exists, the download is skipped. Otherwise,
    ``imagewoof2-160.tgz`` is fetched via ``curl``, extracted with the top-level
    archive folder stripped, and the temporary tarball is deleted.

    Args:
        data_dir: Destination directory where ``train/`` and ``val/`` will live.

    Returns:
        Path to the prepared dataset directory (``data_dir``).
    """
    data_dir = Path(data_dir)
    if not (data_dir / "train").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        archive_path = data_dir.parent / "imagewoof2-160.tgz"
        print(f"Downloading ImageWoof dog dataset to {archive_path}...")
        subprocess.run(["curl", "-fL", "-o", str(archive_path), IMAGEWOOF_URL], check=True)
        print(f"Extracting archive into {data_dir}...")
        subprocess.run(
            ["tar", "-xzf", str(archive_path), "-C", str(data_dir), "--strip-components=1"],
            check=True,
        )
        archive_path.unlink(missing_ok=True)

    num_images = len(list(data_dir.rglob("*.JPEG")))
    print(f"Dataset ready at {data_dir.resolve()} with {num_images:,} dog images.")
    return data_dir


def main() -> None:
    """Parse CLI arguments and download ImageWoof to the requested folder."""
    ap = argparse.ArgumentParser(description="Download and extract the ImageWoof dataset.")
    ap.add_argument("--data-dir", type=str, default="./data/dogs", help="Target directory for ImageWoof")
    args = ap.parse_args()
    download_imagewoof(Path(args.data_dir))


if __name__ == "__main__":
    main()
