#!/usr/bin/env python3
"""Modular DDPM evaluation suite for Milestones 1 and 3.

Implements three complementary evaluations for trained grayscale DDPM models:
    1. ``evaluate_backbone_on_50_images`` (``--eval-backbone``): Extracts and
       plots 5 multi-scale ResNet-34 feature maps across 50 balanced ImageWoof
       images.
    2. ``evaluate_val_timestep_buckets`` (``--eval-val-buckets``): Measures
       noise-prediction MSE on the held-out validation set partitioned into
       Low ``[0, 250)``, Mid ``[250, 750)``, and High ``[750, 1000)`` noise
       buckets plus a weighted overall score.
    3. ``evaluate_fid_and_memorization`` (``--eval-fid``): Generates
       ``--num-eval-samples`` images via 1,000-step DDPM sampling, computes
       Fréchet Inception Distance (FID) against validation images, and compares
       nearest-neighbor ResNet-34 cosine similarity (Generated-to-Train vs.
       Validation-to-Train) to verify generalization without memorization.

Usage:
    python3 ddpm/evaluate_ddpm.py --checkpoint ./outputs/min_snr/checkpoints/ckpt_epoch_0200.pt --all
"""

import argparse
import os
from pathlib import Path
from typing import Optional

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.linalg import sqrtm
from sklearn.metrics import pairwise_distances
from torch.utils.data import DataLoader
import torchvision.models as tv_models
from torchvision import transforms

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from diffusion_architecture import (
    BackboneDiffusionUNet,
    DDPMScheduler,
    TorchvisionResNetEncoder,
    configure_local_torch_cache,
    get_device,
    load_checkpoint_weights,
)
from download_imagewoof import BREED_NAMES, FlatImageDataset


def resolve_checkpoint(checkpoint_arg: Optional[str], ckpt_dir: Path) -> Path:
    """Resolve an explicit checkpoint path or locate the latest saved epoch.

    Args:
        checkpoint_arg: Optional path string passed via ``--checkpoint``.
        ckpt_dir: Directory searched for ``ckpt_epoch_*.pt`` when
            ``checkpoint_arg`` is ``None``.

    Returns:
        Validated ``Path`` to the checkpoint file.

    Raises:
        FileNotFoundError: If the explicit path or any matching checkpoint does
            not exist.
    """
    if checkpoint_arg:
        p = Path(checkpoint_arg)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    checkpoints = sorted(ckpt_dir.glob("ckpt_epoch_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}. Pass --checkpoint <path>.")
    return checkpoints[-1]


def evaluate_backbone_on_50_images(train_dir: Path, output_dir: Path, device: torch.device, image_size: int = 128) -> None:
    """Visualize and summarize 5-stage ResNet-34 feature maps on 50 dogs.

    Selects up to 5 images per breed from ``train_dir``, runs a forward pass
    through ``TorchvisionResNetEncoder``, writes per-stage mean/std logs to
    ``<output_dir>/metrics/backbone_features_metrics.txt``, and saves a
    6-breed activation grid to ``<output_dir>/backbone_features_50.png``.

    Args:
        train_dir: Directory containing per-breed ImageWoof training subfolders.
        output_dir: Root directory where plots and metric logs are written.
        device: Compute device for encoder inference.
        image_size: Square spatial resolution used to resize input images.
    """
    breed_dirs = sorted(d for d in train_dir.iterdir() if d.is_dir())
    selected_paths, breed_labels = [], []
    for bdir in breed_dirs:
        imgs = sorted(p for p in bdir.iterdir() if p.suffix.lower() in FlatImageDataset.EXTENSIONS)[:5]
        for p in imgs:
            selected_paths.append(p)
            breed_labels.append(BREED_NAMES.get(bdir.name, bdir.name))

    pil_tf = transforms.Compose([transforms.Resize(image_size), transforms.CenterCrop(image_size)])
    tensor_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    pil_images = [pil_tf(Image.open(p).convert("RGB")) for p in selected_paths[:50]]
    batch = torch.stack([tensor_tf(img) for img in pil_images], dim=0).to(device)

    encoder = TorchvisionResNetEncoder("resnet34", pretrained=True, in_channels=3).to(device).eval()
    with torch.no_grad():
        features = encoder(batch)

    stage_names = ["s1 (1/2)", "s2 (1/4)", "s3 (1/8)", "s4 (1/16)", "s5 (1/32)"]
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"[Backbone Feature Statistics on {len(pil_images)} Images (image_size={image_size})]"]
    for name, feat in zip(stage_names, features):
        f = feat.detach().cpu()
        line = f"{name:12s} | shape={str(tuple(f.shape)):18s} | mean={f.mean():+.4f} | std={f.std():.4f}"
        print(line)
        lines.append(line)
    (metrics_dir / "backbone_features_metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sample_indices = [i for i in (0, 5, 10, 20, 30, 40) if i < len(pil_images)]
    fig, axes = plt.subplots(len(sample_indices), 6, figsize=(15, 2.4 * len(sample_indices)))
    col_titles = [f"Input ({image_size}x{image_size})"] + stage_names
    for r, idx in enumerate(sample_indices):
        axes[r, 0].imshow(pil_images[idx])
        axes[r, 0].set_ylabel(breed_labels[idx], fontsize=9, fontweight="bold")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title(col_titles[0], fontsize=10, fontweight="bold")
        for s_idx, feat in enumerate(features):
            fmap = feat[idx].detach().cpu().abs().mean(dim=0).numpy()
            axes[r, s_idx + 1].imshow(fmap, cmap="magma", interpolation="nearest")
            axes[r, s_idx + 1].set_xticks([]); axes[r, s_idx + 1].set_yticks([])
            if r == 0:
                axes[r, s_idx + 1].set_title(col_titles[s_idx + 1], fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "backbone_features_50.png", dpi=150)
    plt.close(fig)
    print(f"Saved backbone visualization -> {output_dir / 'backbone_features_50.png'}")


@torch.no_grad()
def evaluate_val_timestep_buckets(
    weights_path: Path,
    val_dir: Path,
    output_dir: Path,
    device: torch.device,
    backbone: str = "resnet34",
    schedule: str = "cosine",
    timesteps: int = 1000,
    image_size: int = 128,
    batch_size: int = 32,
    timestep_stride: int = 1,
) -> None:
    """Compute held-out validation MSE stratified into Low, Mid, and High noise.

    Evaluates the U-Net noise prediction error across timesteps
    ``0, timestep_stride, ..., timesteps - 1`` and aggregates results into:
        - Low Noise ``[0, 250)`` (fine textures/details)
        - Mid Noise ``[250, 750)`` (anatomy/pose)
        - High Noise ``[750, 1000)`` (global silhouette)
    Writes results to ``<output_dir>/metrics/val_timestep_buckets_metrics.txt``.

    Args:
        weights_path: Path to the trained DDPM checkpoint.
        val_dir: Directory containing held-out validation images.
        output_dir: Root directory for saving metric logs.
        device: Compute device for evaluation.
        backbone: ResNet backbone name matching the checkpoint.
        schedule: Noise schedule type (``'cosine'`` or ``'linear'``).
        timesteps: Total diffusion timesteps ``T``.
        image_size: Square input resolution.
        batch_size: Evaluation batch size.
        timestep_stride: Step size between evaluated timesteps (1 = all 1,000).
    """
    model = BackboneDiffusionUNet(backbone_name=backbone, pretrained=False, in_channels=1, out_channels=1).to(device)
    loaded_key = load_checkpoint_weights(model, weights_path, device)
    model.eval()
    print(f"Loaded '{loaded_key}' weights from {weights_path} (schedule={schedule})")

    scheduler = DDPMScheduler(num_timesteps=timesteps, schedule_type=schedule).to(device)
    val_ds = FlatImageDataset(val_dir, image_size=image_size, augment=False)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    val_losses = {"low_t": [], "mid_t": [], "high_t": []}
    for images in tqdm(val_dl, desc="Val Loss Buckets"):
        images = images.to(device)
        b = images.shape[0]
        for t_val in range(0, timesteps, timestep_stride):
            t = torch.full((b,), t_val, device=device, dtype=torch.long)
            noisy_images, target_noise = scheduler.q_sample(images, t)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred_noise = model(noisy_images, t)
                loss = F.mse_loss(pred_noise, target_noise, reduction="mean").item()
            if t_val < 250:
                val_losses["low_t"].append(loss)
            elif t_val < 750:
                val_losses["mid_t"].append(loss)
            else:
                val_losses["high_t"].append(loss)

    low_m, mid_m, high_m = np.mean(val_losses["low_t"]), np.mean(val_losses["mid_t"]), np.mean(val_losses["high_t"])
    weighted = 0.25 * low_m + 0.50 * mid_m + 0.25 * high_m
    lines = [
        f"[Timestep Buckets Val Loss with {weights_path.name}]",
        f"Low Noise t in [0, 250) (Details/Textures):      {low_m:.5f}",
        f"Mid Noise t in [250, 750) (Anatomy/Pose):        {mid_m:.5f}",
        f"High Noise t in [750, 1000) (Global Silhouette): {high_m:.5f}",
        f"Weighted Overall Val MSE:                        {weighted:.5f}",
    ]
    print("\n" + "\n".join(lines))
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "val_timestep_buckets_metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def calculate_fid(act1: np.ndarray, act2: np.ndarray) -> float:
    """Compute Fréchet Inception Distance between two feature distributions.

    Fits multivariate Gaussians ``(mu1, sigma1)`` and ``(mu2, sigma2)`` to
    real and generated feature matrices and evaluates:
    ``||mu1 - mu2||_2^2 + Tr(sigma1 + sigma2 - 2 * sqrtm(sigma1 @ sigma2))``.

    Args:
        act1: Feature array of shape ``(N, D)`` from real validation images.
        act2: Feature array of shape ``(M, D)`` from generated images.

    Returns:
        Scalar FID score (lower indicates closer match in fidelity & diversity).
    """
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


@torch.no_grad()
def evaluate_fid_and_memorization(
    weights_path: Path,
    train_dir: Path,
    val_dir: Path,
    output_dir: Path,
    device: torch.device,
    backbone: str = "resnet34",
    schedule: str = "cosine",
    timesteps: int = 1000,
    image_size: int = 128,
    batch_size: int = 32,
    num_eval_samples: int = 1000,
) -> None:
    """Generate samples and compute FID + ResNet-34 memorization metrics.

    Draws ``num_eval_samples`` images via full 1,000-step DDPM sampling,
    extracts Inception-v3 features (for FID against ``val_dir``) and pooled
    ResNet-34 embeddings (for nearest-neighbor cosine similarity against
    ``train_dir``), and writes ``<output_dir>/metrics/benchmark_metrics.txt``.

    Args:
        weights_path: Path to the trained DDPM checkpoint.
        train_dir: Directory containing training images (reference for memorization).
        val_dir: Directory containing held-out validation images (reference for FID).
        output_dir: Root directory for saving benchmark outputs.
        device: Compute device for sampling and feature extraction.
        backbone: ResNet backbone name matching the checkpoint.
        schedule: Noise schedule type (``'cosine'`` or ``'linear'``).
        timesteps: Total diffusion timesteps ``T``.
        image_size: Square resolution of generated and reference images.
        batch_size: Batch size for sampling and feature extraction.
        num_eval_samples: Number of generated and real images to compare.
    """
    model = BackboneDiffusionUNet(backbone_name=backbone, pretrained=False, in_channels=1, out_channels=1).to(device)
    load_checkpoint_weights(model, weights_path, device)
    model.eval()

    scheduler = DDPMScheduler(num_timesteps=timesteps, schedule_type=schedule).to(device)
    inception_model = tv_models.inception_v3(weights=tv_models.InceptionV3_Weights.DEFAULT).to(device).eval()
    resnet_eval = TorchvisionResNetEncoder("resnet34", pretrained=True, in_channels=3).to(device).eval()

    def get_features(images_tensor: torch.Tensor):
        if images_tensor.shape[1] == 1:
            images_tensor = images_tensor.repeat(1, 3, 1, 1)
        images_299 = F.interpolate(images_tensor, size=(299, 299), mode="bilinear", align_corners=False)
        inc_feat = inception_model(images_299)
        if isinstance(inc_feat, tv_models.inception.InceptionOutputs):
            inc_feat = inc_feat.logits
        inc_feat = F.softmax(inc_feat, dim=-1).cpu().numpy()
        res_feat = F.adaptive_avg_pool2d(resnet_eval(images_tensor)[-1], (1, 1)).flatten(1).cpu().numpy()
        return inc_feat, res_feat

    print(f"Sampling {num_eval_samples} generated images for FID & memorization analysis...")
    gen_chunks = []
    rem = num_eval_samples
    while rem > 0:
        bs = min(batch_size, rem)
        rem -= bs
        gen_chunks.append(scheduler.sample(model, shape=(bs, 1, image_size, image_size), device=device).cpu())
    generated_imgs = torch.cat(gen_chunks, dim=0)
    generated_norm = (generated_imgs * 2.0) - 1.0

    gen_inc, gen_res = [], []
    for i in range(0, num_eval_samples, 20):
        inc_f, res_f = get_features(generated_norm[i : i + 20].to(device))
        gen_inc.append(inc_f)
        gen_res.append(res_f)
    gen_inc_feats = np.concatenate(gen_inc, axis=0)
    gen_res_feats = np.concatenate(gen_res, axis=0)

    val_ds = FlatImageDataset(val_dir, image_size=image_size, augment=False)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    val_inc, val_res = [], []
    for idx, imgs in enumerate(val_dl):
        if idx * batch_size >= num_eval_samples:
            break
        inc_f, res_f = get_features(imgs.to(device))
        val_inc.append(inc_f)
        val_res.append(res_f)
    val_inc_feats = np.concatenate(val_inc, axis=0)[:num_eval_samples]
    val_res_feats = np.concatenate(val_res, axis=0)[:num_eval_samples]

    train_ds = FlatImageDataset(train_dir, image_size=image_size, augment=False)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    train_res = []
    for idx, imgs in enumerate(train_dl):
        if idx * batch_size >= num_eval_samples:
            break
        _, res_f = get_features(imgs.to(device))
        train_res.append(res_f)
    train_res_feats = np.concatenate(train_res, axis=0)[:num_eval_samples]

    fid_score = calculate_fid(val_inc_feats, gen_inc_feats)
    val_nn_sim = 1.0 - pairwise_distances(val_res_feats, train_res_feats, metric="cosine").min(axis=1)
    gen_nn_sim = 1.0 - pairwise_distances(gen_res_feats, train_res_feats, metric="cosine").min(axis=1)

    lines = [
        f"[Benchmarking Outcomes with {weights_path.name} (num_eval_samples={num_eval_samples})]",
        f"Fréchet Inception Distance (FID): {fid_score:.4f}",
        f"Mean Validation-to-Train Cosine Similarity: {val_nn_sim.mean():.4f} (std: {val_nn_sim.std():.4f})",
        f"Mean Generated-to-Train Cosine Similarity:  {gen_nn_sim.mean():.4f} (std: {gen_nn_sim.std():.4f})",
    ]
    print("\n" + "\n".join(lines))
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "benchmark_metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments selecting which evaluation suites to execute.

    Returns:
        ``argparse.Namespace`` with paths, model config, and suite flags.
    """
    ap = argparse.ArgumentParser(description="Evaluate DDPM backbone, validation buckets, FID, and memorization.")
    ap.add_argument("--data-dir", type=str, default="./data/dogs")
    ap.add_argument("--output-dir", type=str, default="./outputs")
    ap.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (defaults to latest in outputs/checkpoints)")
    ap.add_argument("--backbone", type=str, default="resnet34", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    ap.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-eval-samples", type=int, default=1000)
    ap.add_argument("--timestep-stride", type=int, default=1, help="Evaluate every N-th timestep for val buckets (1=all 1000)")
    ap.add_argument("--eval-backbone", action="store_true", help="Run 50-image ResNet-34 feature visualization")
    ap.add_argument("--eval-val-buckets", action="store_true", help="Run timestep-bucketed validation MSE")
    ap.add_argument("--eval-fid", action="store_true", help="Run FID and nearest-neighbor memorization check")
    ap.add_argument("--all", action="store_true", help="Run all three evaluation suites")
    return ap.parse_args()


def main() -> None:
    """Configure offline cache, parse arguments, and run selected evaluations."""
    configure_local_torch_cache()
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_backbone = args.all or args.eval_backbone
    run_buckets = args.all or args.eval_val_buckets
    run_fid = args.all or args.eval_fid
    if not (run_backbone or run_buckets or run_fid):
        run_buckets = run_fid = True

    if run_backbone:
        evaluate_backbone_on_50_images(data_dir / "train", output_dir, device, image_size=args.image_size)

    if run_buckets or run_fid:
        ckpt = resolve_checkpoint(args.checkpoint, output_dir / "checkpoints")
        if run_buckets:
            evaluate_val_timestep_buckets(
                ckpt, data_dir / "val", output_dir, device,
                backbone=args.backbone, schedule=args.schedule, timesteps=args.timesteps,
                image_size=args.image_size, batch_size=args.batch_size, timestep_stride=args.timestep_stride,
            )
        if run_fid:
            evaluate_fid_and_memorization(
                ckpt, data_dir / "train", data_dir / "val", output_dir, device,
                backbone=args.backbone, schedule=args.schedule, timesteps=args.timesteps,
                image_size=args.image_size, batch_size=args.batch_size, num_eval_samples=args.num_eval_samples,
            )


if __name__ == "__main__":
    main()
