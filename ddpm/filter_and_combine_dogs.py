#!/usr/bin/env python3
"""Deduplicate, breed-verify, and combine ImageWoof with scraped dog images.

Three-stage dataset curation pipeline for Milestone 4:
    1. Indexes all original ImageWoof ``train/`` and ``val/`` images with both
       exact SHA-256 hashes and 64-bit perceptual difference hashes (dHash).
    2. Filters raw scraped images in ``data/extra_dogs/<synset>/`` by rejecting
       corrupt/small images (<128 px), exact or perceptual near-duplicates
       (Hamming distance <= 6) against ImageWoof or previously kept images, and
       mislabeled samples using a local ImageNet-1K ResNet-34 classifier
       (requiring target class in top-3, #1 among the 10 breeds, prob >= 0.15).
    3. Combines original ImageWoof and verified scraped images per breed into
       disjoint ``train/`` and ``val/`` folders under ``data/combined_dogs/``
       and writes an audit trail to ``data/combined_dogs/dataset_summary.json``.

Usage:
    python3 ddpm/filter_and_combine_dogs.py
"""

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torchvision import transforms
from torchvision.models import resnet34

ImageFile.LOAD_TRUNCATED_IMAGES = False

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGEWOOF_DIR = BASE_DIR / "data" / "dogs"
EXTRA_DIR = BASE_DIR / "data" / "extra_dogs"
COMBINED_DIR = BASE_DIR / "data" / "combined_dogs"
_CACHE_WEIGHTS = Path(__file__).resolve().parent / "torch_cache" / "hub" / "checkpoints" / "resnet34-b627a593.pth"
WEIGHTS_PATH = (
    _CACHE_WEIGHTS
    if _CACHE_WEIGHTS.exists()
    else BASE_DIR / "data" / "torch_hub" / "checkpoints" / "resnet34-b627a593.pth"
)

BREED_META = [
    ("n02086240", "Shih-Tzu", 155),
    ("n02087394", "Rhodesian ridgeback", 159),
    ("n02088364", "Beagle", 162),
    ("n02089973", "English foxhound", 167),
    ("n02093754", "Border terrier", 182),
    ("n02096294", "Australian terrier", 193),
    ("n02099601", "Golden retriever", 207),
    ("n02105641", "Old English sheepdog", 229),
    ("n02111889", "Samoyed", 258),
    ("n02115641", "Dingo", 273),
]
WOOF_CLASS_IDS = [c for _, _, c in BREED_META]
DHASH_THRESHOLD = 6  # Hamming distance <= 6 out of 64 bits = near-duplicate
MIN_TARGET_PROB = 0.15
TOP_K = 3
SEED = 42


def compute_dhash(img: Image.Image) -> np.uint64:
    """Compute a 64-bit horizontal difference perceptual hash (dHash).

    Resizes the image to 9x8 grayscale and sets bit ``i`` to 1 whenever pixel
    ``(row, col + 1) > (row, col)``, capturing structural gradients resilient to
    resizing and JPEG re-compression.

    Args:
        img: Input ``PIL.Image`` (any mode).

    Returns:
        Unsigned 64-bit integer perceptual hash.
    """
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = np.uint64(0)
    for i, b in enumerate(bits):
        if b:
            val |= np.uint64(1) << np.uint64(i)
    return val


def min_hamming(h: np.uint64, arr: np.ndarray) -> int:
    """Return the minimum Hamming distance between hash ``h`` and all hashes in ``arr``.

    Uses vectorized bitwise XOR and a 256-entry byte popcount lookup table
    (``POPCNT_LUT``) for fast comparison against thousands of reference hashes.

    Args:
        h: Query 64-bit perceptual hash.
        arr: 1D ``np.uint64`` array of reference perceptual hashes.

    Returns:
        Minimum bit-difference count in ``[0, 64]`` (returns 64 if ``arr`` is empty).
    """
    if arr.size == 0:
        return 64
    xor = np.bitwise_xor(arr, h)
    # Vectorized popcount via byte lookup
    u8 = xor.view(np.uint8).reshape(-1, 8)
    counts = POPCNT_LUT[u8].sum(axis=1)
    return int(counts.min())


POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def index_imagewoof():
    """Index all original ImageWoof ``train/`` and ``val/`` images.

    Computes exact SHA-256 digests and 64-bit perceptual dHashes across every
    original ImageWoof image so scraped duplicates or near-duplicates cannot
    leak into the expanded dataset.

    Returns:
        A 3-tuple ``(orig_by_breed, sha_set, dhash_array)`` where:
            - ``orig_by_breed``: Dict mapping synset ID to list of image ``Path``s.
            - ``sha_set``: Set of hex SHA-256 digests for all original images.
            - ``dhash_array``: 1D ``np.uint64`` array of perceptual dHashes.
    """
    orig_by_breed = {syn: [] for syn, _, _ in BREED_META}
    sha_set = set()
    dhashes = []

    for split in ("train", "val"):
        split_dir = IMAGEWOOF_DIR / split
        for syn, _, _ in BREED_META:
            bdir = split_dir / syn
            if not bdir.exists():
                continue
            for p in sorted(bdir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                try:
                    raw = p.read_bytes()
                    sha_set.add(hashlib.sha256(raw).hexdigest())
                    with Image.open(p) as im:
                        im = im.convert("RGB")
                        dhashes.append(compute_dhash(im))
                    orig_by_breed[syn].append(p)
                except Exception:
                    continue

    return orig_by_breed, sha_set, np.array(dhashes, dtype=np.uint64)


def main():
    """Run the 3-step deduplication, ResNet-34 breed verification, and split pipeline."""
    t0 = time.time()
    print("Step 1/3: Indexing all original ImageWoof train+val images (SHA-256 + 64-bit dHash)...", flush=True)
    orig_by_breed, woof_shas, woof_dhashes = index_imagewoof()
    total_orig = sum(len(v) for v in orig_by_breed.values())
    print(f"  Indexed {total_orig} original ImageWoof images in {time.time() - t0:.1f}s.", flush=True)

    print("Step 2/3: Loading pretrained ImageNet-1K ResNet-34 for breed verification...", flush=True)
    model = resnet34(weights=None)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    # Use multi-threading on CPU for fast batched inference
    torch.set_num_threads(max(4, os.cpu_count() or 4))

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    woof_idx_tensor = torch.tensor(WOOF_CLASS_IDS, dtype=torch.long)
    kept_shas = set(woof_shas)
    kept_dhashes_list = []
    verified_extra_by_breed = {}
    audit = {}

    for syn, name, target_cls in BREED_META:
        bt0 = time.time()
        bdir = EXTRA_DIR / syn
        files = sorted(
            p for p in bdir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ) if bdir.exists() else []

        stats = {
            "name": name,
            "imagenet_class_id": target_cls,
            "raw_scraped": len(files),
            "rejected_corrupt_or_small": 0,
            "rejected_imagewoof_overlap": 0,
            "rejected_within_scraped_dup": 0,
            "rejected_wrong_breed": 0,
            "verified_scraped_kept": 0,
        }

        # Pre-filter corrupt/small and exact/near-duplicate against ImageWoof + previously kept
        cand_paths = []
        cand_tensors = []
        cand_shas = []
        cand_dhashes = []
        kept_dhash_arr = np.array(kept_dhashes_list, dtype=np.uint64)

        for p in files:
            try:
                raw = p.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                if sha in woof_shas:
                    stats["rejected_imagewoof_overlap"] += 1
                    continue
                if sha in kept_shas:
                    stats["rejected_within_scraped_dup"] += 1
                    continue
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    if w < 128 or h < 128:
                        stats["rejected_corrupt_or_small"] += 1
                        continue
                    dh = compute_dhash(im)
                    if min_hamming(dh, woof_dhashes) <= DHASH_THRESHOLD:
                        stats["rejected_imagewoof_overlap"] += 1
                        continue
                    if kept_dhash_arr.size > 0 and min_hamming(dh, kept_dhash_arr) <= DHASH_THRESHOLD:
                        stats["rejected_within_scraped_dup"] += 1
                        continue
                    tensor = preprocess(im)
                cand_paths.append(p)
                cand_tensors.append(tensor)
                cand_shas.append(sha)
                cand_dhashes.append(dh)
                kept_shas.add(sha)
                kept_dhashes_list.append(dh)
                if len(kept_dhashes_list) % 64 == 0:
                    kept_dhash_arr = np.array(kept_dhashes_list, dtype=np.uint64)
            except Exception:
                stats["rejected_corrupt_or_small"] += 1
                continue

        # Batched ResNet-34 breed verification
        verified = []
        target_woof_pos = WOOF_CLASS_IDS.index(target_cls)
        bs = 64
        with torch.no_grad():
            for i in range(0, len(cand_tensors), bs):
                batch = torch.stack(cand_tensors[i : i + bs])
                logits = model(batch)
                probs = torch.softmax(logits, dim=1)
                top_vals, top_idxs = torch.topk(probs, k=TOP_K, dim=1)
                woof_argmax = logits[:, woof_idx_tensor].argmax(dim=1)

                for j in range(batch.size(0)):
                    p_target = float(probs[j, target_cls].item())
                    in_topk = target_cls in top_idxs[j].tolist()
                    best_among_woof = int(woof_argmax[j].item()) == target_woof_pos
                    if in_topk and best_among_woof and p_target >= MIN_TARGET_PROB:
                        verified.append(cand_paths[i + j])
                    else:
                        stats["rejected_wrong_breed"] += 1

        stats["verified_scraped_kept"] = len(verified)
        verified_extra_by_breed[syn] = verified
        audit[syn] = stats
        print(
            f"  [{syn} | {name:20s}] raw={stats['raw_scraped']:4d} | "
            f"woof_dup={stats['rejected_imagewoof_overlap']:3d} | "
            f"self_dup={stats['rejected_within_scraped_dup']:3d} | "
            f"wrong_breed={stats['rejected_wrong_breed']:3d} | "
            f"KEPT={stats['verified_scraped_kept']:4d} ({time.time() - bt0:.1f}s)",
            flush=True,
        )

    # Step 3: Build clean combined 70/30 train/val dataset per breed
    print("\nStep 3/3: Combining original ImageWoof + verified scraped per breed into 70/30 train/val...", flush=True)
    if COMBINED_DIR.exists():
        shutil.rmtree(COMBINED_DIR)
    (COMBINED_DIR / "train").mkdir(parents=True, exist_ok=True)
    (COMBINED_DIR / "val").mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    summary = {"seed": SEED, "split_ratio": "70/30 (train/val)", "breeds": {}, "totals": {}}

    tot_orig = tot_extra = tot_comb = tot_train = tot_val = 0

    for syn, name, _ in BREED_META:
        tr_dir = COMBINED_DIR / "train" / syn
        va_dir = COMBINED_DIR / "val" / syn
        tr_dir.mkdir(parents=True, exist_ok=True)
        va_dir.mkdir(parents=True, exist_ok=True)

        orig_list = [("woof", p) for p in orig_by_breed[syn]]
        extra_list = [("extra", p) for p in verified_extra_by_breed[syn]]
        combined = orig_list + extra_list
        rng.shuffle(combined)

        n_train = int(round(0.70 * len(combined)))
        train_items = combined[:n_train]
        val_items = combined[n_train:]

        def link_items(items, dst_dir):
            for idx, (src_tag, src_path) in enumerate(items):
                dst_name = f"{src_tag}_{idx:05d}_{src_path.name}"
                dst_path = dst_dir / dst_name
                try:
                    os.link(src_path, dst_path)
                except OSError:
                    shutil.copy2(src_path, dst_path)

        link_items(train_items, tr_dir)
        link_items(val_items, va_dir)

        b_sum = {
            "name": name,
            "original_imagewoof": len(orig_list),
            "verified_scraped": len(extra_list),
            "combined_total": len(combined),
            "train_70": len(train_items),
            "val_30": len(val_items),
            "filter_audit": audit[syn],
        }
        summary["breeds"][syn] = b_sum
        tot_orig += len(orig_list)
        tot_extra += len(extra_list)
        tot_comb += len(combined)
        tot_train += len(train_items)
        tot_val += len(val_items)

        print(
            f"  [{syn} | {name:20s}] orig={len(orig_list):4d} + extra={len(extra_list):4d} "
            f"= {len(combined):4d}  ->  train={len(train_items):4d} (70%) / val={len(val_items):4d} (30%)",
            flush=True,
        )

    summary["totals"] = {
        "original_imagewoof": tot_orig,
        "verified_scraped": tot_extra,
        "combined_total": tot_comb,
        "train_70": tot_train,
        "val_30": tot_val,
    }
    (COMBINED_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nALL DONE in {time.time() - t0:.1f}s! "
        f"Combined: {tot_comb} images (train={tot_train}, val={tot_val}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
