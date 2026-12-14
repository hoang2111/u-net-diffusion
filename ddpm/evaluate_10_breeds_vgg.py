#!/usr/bin/env python3
"""
Milestone 4 Evaluation: Generate 1,000 images per breed from each of the 10
fine-tuned breed-specific diffusion models (standard 1,000-step DDPM sampling)
and classify them using pretrained VGG19-BN (vgg19_bn-c79401a0.pth) to measure
breed accuracy against the 10% random baseline (and optional real-grayscale
validation upper bound).

Example:
    python3 ddpm/evaluate_10_breeds_vgg.py \
        --models-dir ./outputs/breed_models \
        --vgg-weights ./vgg19_bn-c79401a0.pth \
        --output-dir ./outputs/vgg_eval \
        --num-images 1000 --batch-size 64
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
import torchvision.models as tv_models
from torchvision import transforms, utils as tv_utils

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from finetune_10_breeds import (
    BackboneDiffusionUNet,
    BreedImageDataset,
    DDPMScheduler,
    load_base_weights,
)

# (synset_id, slug, display_name, imagenet1k_class_idx)
BREED_SPECS: List[Tuple[str, str, str, int]] = [
    ("n02086240", "shih_tzu", "Shih-Tzu", 155),
    ("n02087394", "rhodesian_ridgeback", "Rhodesian Ridgeback", 159),
    ("n02088364", "beagle", "Beagle", 162),
    ("n02089973", "english_foxhound", "English Foxhound", 167),
    ("n02093754", "border_terrier", "Border Terrier", 182),
    ("n02096294", "australian_terrier", "Australian Terrier", 193),
    ("n02099601", "golden_retriever", "Golden Retriever", 207),
    ("n02105641", "old_english_sheepdog", "Old English Sheepdog", 229),
    ("n02111889", "samoyed", "Samoyed", 258),
    ("n02115641", "dingo", "Dingo", 273),
]
WOOF_IMAGENET_IDS = [spec[3] for spec in BREED_SPECS]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_vgg19_bn(weights_path: Path, device: torch.device) -> nn.Module:
    """Load pretrained ImageNet-1K VGG19-BN weights from a local ``.pth`` file.

    Args:
        weights_path: Path to ``vgg19_bn-c79401a0.pth`` (offline-compatible).
        device: Compute device onto which VGG19-BN is moved.

    Returns:
        Frozen ``vgg19_bn`` model in ``eval()`` mode.
    """
    model = tv_models.vgg19_bn(weights=None)
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print(f"Loaded pretrained VGG19-BN weights from {weights_path}", flush=True)
    return model


def preprocess_for_vgg(images_01: torch.Tensor) -> torch.Tensor:
    """Convert a batch of grayscale ``[0, 1]`` images into ImageNet-normalized RGB.

    Replicates the single grayscale channel to 3 channels, bilinearly resizes
    to ``224x224``, and standardizes with ``IMAGENET_MEAN`` / ``IMAGENET_STD``.

    Args:
        images_01: Tensor of shape ``(B, 1, H, W)`` or ``(B, 3, H, W)`` in ``[0, 1]``.

    Returns:
        Normalized tensor of shape ``(B, 3, 224, 224)`` ready for VGG19-BN.
    """
    if images_01.shape[1] == 1:
        x = images_01.repeat(1, 3, 1, 1)
    else:
        x = images_01
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def find_breed_checkpoint(models_dir: Path, synset: str, slug: str) -> Optional[Path]:
    """Locate the trained checkpoint for a specific breed under ``models_dir``.

    Searches standard subfolder layouts (``<synset>_<slug>/``, ``<synset>/``,
    ``<slug>/``) prioritizing ``final_epoch_*.pt`` over intermediate
    ``checkpoints/ckpt_epoch_*.pt``, with a fallback to flat files in
    ``models_dir``.

    Args:
        models_dir: Root directory holding fine-tuned breed models.
        synset: ImageNet synset ID (e.g., ``'n02086240'``).
        slug: Filesystem-safe breed slug (e.g., ``'shih_tzu'``).

    Returns:
        Path to the most recent matching checkpoint, or ``None`` if not found.
    """
    candidates = [
        models_dir / f"{synset}_{slug}",
        models_dir / synset,
        models_dir / slug,
    ]
    for folder in candidates:
        if folder.is_dir():
            finals = sorted(folder.glob("final_epoch_*.pt"))
            if finals:
                return finals[-1]
            ckpts = sorted((folder / "checkpoints").glob("ckpt_epoch_*.pt")) if (folder / "checkpoints").is_dir() else []
            if ckpts:
                return ckpts[-1]
            pts = sorted(folder.glob("*.pt")) + sorted(folder.glob("*.pth"))
            if pts:
                return pts[-1]

    # Direct file fallback: <models_dir>/<synset>.pt or <slug>.pt
    for pattern in (f"{synset}*.pt", f"{synset}*.pth", f"*{slug}*.pt", f"*{slug}*.pth"):
        matches = sorted(models_dir.glob(pattern))
        if matches:
            return matches[-1]
    return None


@torch.no_grad()
def classify_batch_vgg(
    vgg: nn.Module,
    images_01: torch.Tensor,
    target_woof_pos: int,
    target_imagenet_id: int,
    woof_idx_tensor: torch.Tensor,
) -> Dict:
    """Classify a batch of grayscale images with pretrained VGG19-BN.

    Computes both 10-breed ImageWoof restricted Top-1 accuracy (selecting the
    argmax across the 10 ImageWoof logits) and full 1,000-class ImageNet-1K
    Top-1 / Top-5 accuracy and target class probabilities.

    Args:
        vgg: Pretrained VGG19-BN model in ``eval()`` mode.
        images_01: Batch of images of shape ``(B, 1, H, W)`` in ``[0, 1]``.
        target_woof_pos: Ground-truth index in ``[0, 9]`` among the 10 breeds.
        target_imagenet_id: Ground-truth ImageNet-1K class ID (e.g., 155).
        woof_idx_tensor: 1D ``LongTensor`` of the 10 ImageWoof class IDs.

    Returns:
        Dict of batch counts, probability sums, and 10-breed prediction indices.
    """
    x = preprocess_for_vgg(images_01)
    logits = vgg(x)  # [B, 1000]
    probs_1k = torch.softmax(logits, dim=1)

    woof_logits = logits[:, woof_idx_tensor]  # [B, 10]
    woof_probs = torch.softmax(woof_logits, dim=1)
    woof_preds = woof_logits.argmax(dim=1)  # [B] in 0..9

    top1_1k = logits.argmax(dim=1)
    top5_1k = torch.topk(logits, k=5, dim=1).indices

    woof_correct = (woof_preds == target_woof_pos).sum().item()
    top1_1k_correct = (top1_1k == target_imagenet_id).sum().item()
    top5_1k_correct = (top5_1k == target_imagenet_id).any(dim=1).sum().item()

    return {
        "n": images_01.shape[0],
        "woof_correct": int(woof_correct),
        "top1_1k_correct": int(top1_1k_correct),
        "top5_1k_correct": int(top5_1k_correct),
        "sum_woof_target_prob": float(woof_probs[:, target_woof_pos].sum().item()),
        "sum_1k_target_prob": float(probs_1k[:, target_imagenet_id].sum().item()),
        "woof_preds": woof_preds.cpu().tolist(),
    }


def evaluate_breed_model(
    spec: Tuple[str, str, str, int],
    woof_pos: int,
    ckpt_path: Path,
    vgg: nn.Module,
    scheduler: DDPMScheduler,
    args: argparse.Namespace,
    device: torch.device,
    woof_idx_tensor: torch.Tensor,
) -> Tuple[Dict, List[int]]:
    """Sample ``args.num_images`` dogs from one breed model and score with VGG19-BN.

    Runs full 1,000-step DDPM sampling in batches, saves a 4x4 preview grid
    (``preview_16_samples.png``) and per-breed JSON (``vgg_metrics.json``),
    and accumulates a 10-class confusion-matrix row.

    Args:
        spec: 4-tuple ``(synset, slug, display_name, target_imagenet_id)``.
        woof_pos: Ground-truth index in ``[0, 9]`` for this breed.
        ckpt_path: Path to the breed's trained DDPM checkpoint.
        vgg: Pretrained VGG19-BN classifier.
        scheduler: ``DDPMScheduler`` configured for 1,000-step sampling.
        args: Parsed CLI arguments.
        device: Compute device for generation and classification.
        woof_idx_tensor: 1D ``LongTensor`` of the 10 ImageWoof class IDs.

    Returns:
        Tuple ``(result_dict, confusion_row)`` containing per-breed accuracy
        metrics and predicted-breed counts across the 10 breeds.
    """
    synset, slug, display_name, target_imagenet_id = spec
    print(f"\n[{synset} | {display_name}] Evaluating {ckpt_path.name} ({args.num_images} generated images)...", flush=True)

    model = BackboneDiffusionUNet(
        backbone_name=args.backbone,
        pretrained=False,
        in_channels=1,
        out_channels=1,
    ).to(device)
    load_base_weights(model, ckpt_path, device)
    model.eval()

    breed_out = Path(args.output_dir) / f"{synset}_{slug}"
    breed_out.mkdir(parents=True, exist_ok=True)
    save_img_dir = breed_out / "generated_images"
    if args.save_all_images:
        save_img_dir.mkdir(parents=True, exist_ok=True)

    totals = {
        "n": 0,
        "woof_correct": 0,
        "top1_1k_correct": 0,
        "top5_1k_correct": 0,
        "sum_woof_target_prob": 0.0,
        "sum_1k_target_prob": 0.0,
    }
    confusion_row = [0] * len(BREED_SPECS)
    preview_imgs = []

    t0 = time.time()
    remaining = args.num_images
    img_counter = 0
    num_batches = math.ceil(args.num_images / args.batch_size)
    pbar = tqdm(range(num_batches), desc=f"Gen+Eval {slug}", leave=False)

    for _ in pbar:
        bs = min(args.batch_size, remaining)
        remaining -= bs
        shape = (bs, 1, args.image_size, args.image_size)
        gen = scheduler.sample(model, shape, device)

        if len(preview_imgs) < 16:
            need = 16 - len(preview_imgs)
            preview_imgs.append(gen[:need].detach().cpu())

        if args.save_all_images:
            for j in range(bs):
                tv_utils.save_image(gen[j], save_img_dir / f"gen_{img_counter:04d}.png")
                img_counter += 1

        batch_stats = classify_batch_vgg(vgg, gen, woof_pos, target_imagenet_id, woof_idx_tensor)
        for k in totals:
            totals[k] += batch_stats[k]
        for p in batch_stats["woof_preds"]:
            confusion_row[p] += 1

        pbar.set_postfix(acc10=f"{100.0 * totals['woof_correct'] / max(totals['n'], 1):.1f}%")

    if preview_imgs:
        grid_tensor = torch.cat(preview_imgs, dim=0)[:16]
        tv_utils.save_image(grid_tensor, breed_out / "preview_16_samples.png", nrow=4)

    n = max(totals["n"], 1)
    result = {
        "synset": synset,
        "slug": slug,
        "breed": display_name,
        "imagenet_class_id": target_imagenet_id,
        "checkpoint": str(ckpt_path),
        "sampler": f"ddpm-{args.timesteps}",
        "num_generated": totals["n"],
        "woof10_top1_acc": round(100.0 * totals["woof_correct"] / n, 2),
        "imagenet1k_top1_acc": round(100.0 * totals["top1_1k_correct"] / n, 2),
        "imagenet1k_top5_acc": round(100.0 * totals["top5_1k_correct"] / n, 2),
        "mean_woof10_target_prob": round(totals["sum_woof_target_prob"] / n, 4),
        "mean_imagenet1k_target_prob": round(totals["sum_1k_target_prob"] / n, 4),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (breed_out / "vgg_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"  [{slug:20s}] 10-Breed Acc: {result['woof10_top1_acc']:6.2f}% (vs 10% random) | "
        f"IN1K Top-1: {result['imagenet1k_top1_acc']:6.2f}% | Top-5: {result['imagenet1k_top5_acc']:6.2f}% | "
        f"Mean Prob: {result['mean_woof10_target_prob']:.3f} ({result['elapsed_seconds']:.1f}s)",
        flush=True,
    )
    return result, confusion_row


@torch.no_grad()
def evaluate_real_val_upper_bound(
    val_root: Path,
    vgg: nn.Module,
    image_size: int,
    batch_size: int,
    device: torch.device,
    woof_idx_tensor: torch.Tensor,
) -> Dict[str, Dict]:
    """Evaluate VGG19-BN on real grayscale validation images as an upper bound.

    Args:
        val_root: Path to ``val/`` containing per-breed synset folders.
        vgg: Pretrained VGG19-BN classifier.
        image_size: Square spatial resolution matching generated samples.
        batch_size: Evaluation batch size.
        device: Compute device for inference.
        woof_idx_tensor: 1D ``LongTensor`` of the 10 ImageWoof class IDs.

    Returns:
        Dict mapping each synset ID to its real-grayscale accuracy metrics.
    """
    print(f"\nEvaluating real grayscale validation images in {val_root} (upper-bound reference)...", flush=True)
    real_summary = {}
    for woof_pos, (synset, slug, display_name, target_imagenet_id) in enumerate(BREED_SPECS):
        bdir = val_root / synset
        if not bdir.exists():
            continue
        ds = BreedImageDataset(bdir, image_size=image_size, augment=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
        tot_n = tot_w = tot_1k1 = tot_1k5 = 0
        for batch in dl:
            # Convert [-1, 1] -> [0, 1]
            imgs_01 = ((batch.to(device) + 1.0) * 0.5).clamp(0.0, 1.0)
            st = classify_batch_vgg(vgg, imgs_01, woof_pos, target_imagenet_id, woof_idx_tensor)
            tot_n += st["n"]
            tot_w += st["woof_correct"]
            tot_1k1 += st["top1_1k_correct"]
            tot_1k5 += st["top5_1k_correct"]
        acc10 = round(100.0 * tot_w / max(tot_n, 1), 2)
        acc1k1 = round(100.0 * tot_1k1 / max(tot_n, 1), 2)
        acc1k5 = round(100.0 * tot_1k5 / max(tot_n, 1), 2)
        real_summary[synset] = {
            "breed": display_name,
            "num_val_images": tot_n,
            "real_woof10_top1_acc": acc10,
            "real_imagenet1k_top1_acc": acc1k1,
            "real_imagenet1k_top5_acc": acc1k5,
        }
        print(f"  [REAL {slug:20s}] n={tot_n:4d} | 10-Breed Acc: {acc10:6.2f}% | IN1K Top-1: {acc1k1:6.2f}% | Top-5: {acc1k5:6.2f}%", flush=True)
    return real_summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 10-breed VGG19-BN evaluation.

    Returns:
        ``argparse.Namespace`` with checkpoint paths, VGG weights, sample count,
        and output directory settings.
    """
    ap = argparse.ArgumentParser(description="Generate 1,000 images per breed and evaluate with pretrained VGG19-BN.")
    ap.add_argument("--models-dir", type=str, default="./outputs/breed_models",
                    help="Directory containing the 10 fine-tuned breed model folders/checkpoints")
    ap.add_argument("--vgg-weights", type=str, default="./vgg19_bn-c79401a0.pth",
                    help="Path to pretrained VGG19-BN weights (.pth)")
    ap.add_argument("--output-dir", type=str, default="./outputs/vgg_eval",
                    help="Directory to write metrics JSON, confusion matrix CSV, and preview grids")
    ap.add_argument("--breeds", nargs="*", default=None,
                    help="Optional subset of synsets or slugs to evaluate (default: all 10)")
    ap.add_argument("--num-images", type=int, default=1000, help="Generated images per breed")
    ap.add_argument("--batch-size", type=int, default=64, help="Generation & VGG inference batch size")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--backbone", type=str, default="resnet34", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--save-all-images", action="store_true", help="Save all 1,000 generated PNGs per breed")
    ap.add_argument("--eval-real-val", type=str, default=None,
                    help="Optional path to val/ directory (e.g., ./data/combined_dogs/val) to compute real-grayscale upper bound")
    return ap.parse_args()


def main() -> None:
    """Evaluate all selected breed models, write summary JSON and confusion CSV."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Using device: {device}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vgg = load_vgg19_bn(Path(args.vgg_weights), device)
    scheduler = DDPMScheduler(num_timesteps=args.timesteps, schedule_type=args.schedule).to(device)
    woof_idx_tensor = torch.tensor(WOOF_IMAGENET_IDS, dtype=torch.long, device=device)

    models_dir = Path(args.models_dir)
    results = {}
    confusion_matrix = {}

    for woof_pos, spec in enumerate(BREED_SPECS):
        synset, slug, display_name, _ = spec
        if args.breeds and synset not in args.breeds and slug not in args.breeds:
            continue
        ckpt = find_breed_checkpoint(models_dir, synset, slug)
        if ckpt is None:
            print(f"[SKIP] No checkpoint found for {synset} ({display_name}) in {models_dir}", flush=True)
            continue
        res, conf_row = evaluate_breed_model(spec, woof_pos, ckpt, vgg, scheduler, args, device, woof_idx_tensor)
        results[synset] = res
        confusion_matrix[synset] = conf_row

    # Overall macro averages
    if results:
        macro_woof10 = round(sum(r["woof10_top1_acc"] for r in results.values()) / len(results), 2)
        macro_1k_top1 = round(sum(r["imagenet1k_top1_acc"] for r in results.values()) / len(results), 2)
        macro_1k_top5 = round(sum(r["imagenet1k_top5_acc"] for r in results.values()) / len(results), 2)
    else:
        macro_woof10 = macro_1k_top1 = macro_1k_top5 = 0.0

    real_val = None
    if args.eval_real_val:
        real_val = evaluate_real_val_upper_bound(Path(args.eval_real_val), vgg, args.image_size, args.batch_size, device, woof_idx_tensor)

    summary = {
        "vgg_weights": str(args.vgg_weights),
        "sampler": f"ddpm-{args.timesteps}",
        "num_images_per_breed": args.num_images,
        "random_baseline_acc": 10.0,
        "macro_avg": {
            "breeds_evaluated": len(results),
            "woof10_top1_acc": macro_woof10,
            "imagenet1k_top1_acc": macro_1k_top1,
            "imagenet1k_top5_acc": macro_1k_top5,
        },
        "per_breed": results,
        "real_val_upper_bound": real_val,
    }
    summary_path = out_dir / "vgg_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write 10x10 confusion matrix CSV
    if confusion_matrix:
        csv_path = out_dir / "confusion_matrix.csv"
        header = ["true_breed"] + [s[1] for s in BREED_SPECS]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for synset, slug, _, _ in BREED_SPECS:
                if synset in confusion_matrix:
                    writer.writerow([slug] + confusion_matrix[synset])
        print(f"Saved confusion matrix: {csv_path}", flush=True)

    print(
        f"\n{'=' * 72}\n"
        f"OVERALL VGG19-BN BREED EVALUATION ({len(results)} breeds, {args.num_images} imgs/breed)\n"
        f"  10-Breed Top-1 Accuracy:    {macro_woof10:.2f}%  (Random baseline: 10.00%)\n"
        f"  ImageNet-1K Top-1 Accuracy: {macro_1k_top1:.2f}%\n"
        f"  ImageNet-1K Top-5 Accuracy: {macro_1k_top5:.2f}%\n"
        f"  Summary JSON: {summary_path}\n"
        f"{'=' * 72}",
        flush=True,
    )


if __name__ == "__main__":
    main()
