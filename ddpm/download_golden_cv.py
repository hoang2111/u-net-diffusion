#!/usr/bin/env python3
"""Download the Images.cv Golden Retriever dataset and build ``./data/golden_64/``.

Downloads the 1,439-image Golden Retriever archive from Images.cv, extracts all
images into ``<output-dir>/images_cv/``, and optionally combines them with the
949 original ImageWoof Golden Retrievers (``./data/dogs/train/n02099601``) into
``<output-dir>/imagewoof/`` (with SHA-256 deduplication) to reproduce the
2,388-image Milestone 2 expanded 64x64 convergence dataset.

If Images.cv requires a browser session to download the archive, download the
``.zip`` file manually in your browser and pass ``--zip-path <path-to-zip>``.

Usage:
    # Download directly from Images.cv and combine with ImageWoof Golden Retrievers
    python3 ddpm/download_golden_cv.py

    # Or extract from a manually downloaded Images.cv zip archive
    python3 ddpm/download_golden_cv.py --zip-path ~/Downloads/golden_retriever.zip
"""

import argparse
import hashlib
import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Set

DEFAULT_IMAGES_CV_URL = (
    "https://images.cv/download/golden_retriever/1439"
    "?size=size_32&color=color&train=70&val=15"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def download_archive(url: str, dest_zip: Path) -> Path:
    """Download the Images.cv ZIP archive to ``dest_zip``.

    Args:
        url: Direct Images.cv download URL.
        dest_zip: Local filesystem path where the ZIP file will be saved.

    Returns:
        Path to the downloaded ZIP archive.

    Raises:
        RuntimeError: If the server returns a non-ZIP response (e.g., HTML
            interstitial) or the network request fails.
    """
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    print(f"Downloading Images.cv Golden Retriever archive from:\n  {url}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Download failed ({exc}). Download the ZIP manually in your browser and re-run with --zip-path."
        ) from exc

    # Verify ZIP magic bytes (PK\x03\x04) before writing
    if len(data) < 4 or data[:4] != b"PK\x03\x04":
        raise RuntimeError(
            "Server did not return a valid ZIP archive (Images.cv may require a browser download). "
            "Download the ZIP manually in your browser and re-run with --zip-path <file.zip>."
        )

    dest_zip.write_bytes(data)
    print(f"Saved archive ({len(data) / 1e6:.2f} MB) -> {dest_zip}")
    return dest_zip


def extract_archive_images(archive_path: Path, out_dir: Path, seen_hashes: Set[str]) -> int:
    """Extract all unique image files from a ``.zip`` or ``.tar.gz`` archive into ``out_dir``.

    Args:
        archive_path: Path to the downloaded Images.cv ``.zip`` or ``.tar.gz`` file.
        out_dir: Destination folder for extracted images.
        seen_hashes: Mutable set of SHA-256 digests used for deduplication.

    Returns:
        Number of newly extracted unique images.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for idx, member in enumerate(zf.infolist()):
                if member.is_dir():
                    continue
                ext = Path(member.filename).suffix.lower()
                if ext not in IMAGE_EXTENSIONS:
                    continue
                raw = zf.read(member)
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                (out_dir / f"cv_{idx:05d}_{digest[:10]}{ext}").write_bytes(raw)
                extracted += 1
        return extracted

    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            for idx, member in enumerate(tf.getmembers()):
                if not member.isfile():
                    continue
                ext = Path(member.name).suffix.lower()
                if ext not in IMAGE_EXTENSIONS:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read()
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                (out_dir / f"cv_{idx:05d}_{digest[:10]}{ext}").write_bytes(raw)
                extracted += 1
        return extracted

    raise RuntimeError(f"Unsupported archive format: {archive_path} (expected .zip or .tar.gz)")


def copy_dir_images(src_dir: Path, out_dir: Path, seen_hashes: Set[str], prefix: str = "") -> int:
    """Copy unique image files recursively from ``src_dir`` into ``out_dir``.

    Args:
        src_dir: Source directory containing image files (searched recursively).
        out_dir: Destination folder for copied images.
        seen_hashes: Mutable set of SHA-256 digests used for deduplication.
        prefix: Optional filename prefix added to avoid name collisions.

    Returns:
        Number of newly copied unique images.
    """
    if not src_dir.exists():
        print(f"Warning: {src_dir} not found; skipping.")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for idx, src in enumerate(sorted(src_dir.rglob("*"))):
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        raw = src.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        dst_name = f"{prefix}{idx:05d}_{digest[:10]}{src.suffix.lower()}" if prefix else src.name
        shutil.copy2(src, out_dir / dst_name)
        copied += 1
    return copied


def parse_args() -> argparse.Namespace:
    """Parse command-line options for building ``./data/golden_64/``.

    Returns:
        ``argparse.Namespace`` with source directory, optional archive/URL,
        output folder, and ImageWoof merge settings.
    """
    default_extra = Path(__file__).resolve().parent / "GoldenRetrieversExtra"
    ap = argparse.ArgumentParser(description="Build ./data/golden_64/ from Images.cv + ImageWoof Golden Retrievers.")
    ap.add_argument(
        "--src-dir",
        type=str,
        default=str(default_extra) if default_extra.exists() else None,
        help="Path to an extracted Images.cv Golden Retriever folder (auto-detects ddpm/GoldenRetrieversExtra)",
    )
    ap.add_argument("--zip-path", type=str, default=None, help="Optional path to a manually downloaded Images.cv archive")
    ap.add_argument("--url", type=str, default=DEFAULT_IMAGES_CV_URL, help="Images.cv download URL (if no local copy)")
    ap.add_argument("--output-dir", type=str, default="./data/golden_64", help="Destination combined dataset directory")
    ap.add_argument(
        "--imagewoof-golden-dir",
        type=str,
        default="./data/dogs/train/n02099601",
        help="Path to original ImageWoof Golden Retriever training folder",
    )
    ap.add_argument(
        "--no-combine-imagewoof",
        action="store_true",
        help="Only include Images.cv photos without merging ImageWoof Golden Retrievers",
    )
    return ap.parse_args()


def main() -> None:
    """Build ./data/golden_64/ from local GoldenRetrieversExtra, archive, or URL + ImageWoof."""
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: Set[str] = set()
    cleanup_zip = False
    zip_path = None

    if args.src_dir and Path(args.src_dir).is_dir():
        n_cv = copy_dir_images(Path(args.src_dir), out_dir / "images_cv", seen_hashes, prefix="cv_")
        print(f"Copied    {n_cv:,} unique Images.cv Golden Retriever images from {args.src_dir} -> {out_dir / 'images_cv'}")
    else:
        if args.zip_path:
            zip_path = Path(args.zip_path)
            if not zip_path.exists():
                raise FileNotFoundError(f"Archive not found: {zip_path}")
        else:
            zip_path = out_dir.parent / "golden_retriever_images_cv.zip"
            download_archive(args.url, zip_path)
            cleanup_zip = True

        n_cv = extract_archive_images(zip_path, out_dir / "images_cv", seen_hashes)
        print(f"Extracted {n_cv:,} unique Images.cv Golden Retriever images -> {out_dir / 'images_cv'}")

    n_woof = 0
    if not args.no_combine_imagewoof:
        n_woof = copy_dir_images(Path(args.imagewoof_golden_dir), out_dir / "imagewoof", seen_hashes)
        print(f"Copied    {n_woof:,} original ImageWoof Golden Retriever images -> {out_dir / 'imagewoof'}")

    if cleanup_zip and zip_path is not None:
        zip_path.unlink(missing_ok=True)

    print(f"\nReady: {n_cv + n_woof:,} total Golden Retriever images in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
