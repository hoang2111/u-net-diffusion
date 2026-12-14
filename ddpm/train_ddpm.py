#!/usr/bin/env python3
"""Train the unconditional grayscale dog DDPM model (Milestones 2 and 3).

Supports all training configurations used in the CSC 262 experiments:
    - Milestone 2: 50-image overfit sanity check (``--max-images 50 --image-size 64``)
      and 64x64 single-breed Golden Retriever convergence.
    - Milestone 3: 128x128 ImageWoof baseline (``--pretrained --schedule cosine --no-min-snr``),
      linear noise schedule ablation (``--schedule linear``), random-encoder ablation,
      and Min-SNR loss-weighted training (``--use-min-snr --snr-clamp 5.0``).

Outputs saved under ``--output-dir``:
    - ``metrics/training_metrics.txt``: Hyperparameter header and per-epoch MSE loss/LR log.
    - ``samples/sample_epoch_XXXX.png``: Periodic generated image grids.
    - ``checkpoints/ckpt_epoch_XXXX.pt``: Periodic model/optimizer checkpoints.

Usage:
    python3 ddpm/train_ddpm.py --data-dir ./data/dogs --epochs 200 --schedule cosine
"""

import argparse
import math
import os
from pathlib import Path

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import utils as tv_utils

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from diffusion_architecture import (
    BackboneDiffusionUNet,
    DDPMScheduler,
    EMA,
    configure_local_torch_cache,
    get_device,
)
from download_imagewoof import FlatImageDataset, download_imagewoof


def parse_args() -> argparse.Namespace:
    """Parse command-line hyperparameters for DDPM training.

    Returns:
        ``argparse.Namespace`` containing dataset paths, architecture flags,
        noise schedule, Min-SNR settings, and checkpoint/sampling intervals.
    """
    ap = argparse.ArgumentParser(description="Train grayscale dog DDPM model.")
    ap.add_argument("--data-dir", type=str, default="./data/dogs")
    ap.add_argument("--output-dir", type=str, default="./outputs")
    ap.add_argument("--download", action="store_true", help="Download ImageWoof if missing")
    ap.add_argument("--backbone", type=str, default="resnet34", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    ap.add_argument("--pretrained", action="store_true", default=False, help="Use ImageNet-pretrained encoder")
    ap.add_argument("--freeze-encoder", action="store_true", default=False)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument("--use-min-snr", action="store_true", default=True)
    ap.add_argument("--no-min-snr", action="store_false", dest="use_min_snr")
    ap.add_argument("--snr-clamp", type=float, default=5.0)
    ap.add_argument("--sample-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--max-images", type=int, default=None, help="Optional cap on training images (e.g. 50 for overfit test)")
    ap.add_argument("--num-workers", type=int, default=2)
    return ap.parse_args()


def main() -> None:
    """Run the end-to-end DDPM training loop, logging metrics and saving outputs.

    Sets up offline cache paths, builds ``FlatImageDataset`` and ``DataLoader``,
    initializes ``BackboneDiffusionUNet`` + ``DDPMScheduler`` + ``AdamW`` with
    ``CosineAnnealingLR`` and CUDA AMP, and trains for ``args.epochs`` epochs
    with optional Min-SNR loss weighting (``min(SNR(t), gamma) / SNR(t)``).
    """
    configure_local_torch_cache()
    args = parse_args()
    torch.set_grad_enabled(True)

    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_dir = Path(args.data_dir)
    if args.download:
        download_imagewoof(data_dir)
    train_dir = data_dir / "train" if (data_dir / "train").exists() else data_dir
    if not train_dir.exists():
        download_imagewoof(data_dir)
        train_dir = data_dir / "train"

    output_dir = Path(args.output_dir)
    samples_dir = output_dir / "samples"
    ckpt_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    for d in (samples_dir, ckpt_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    dataset = FlatImageDataset(train_dir, image_size=args.image_size, augment=True)
    if args.max_images is not None and args.max_images > 0:
        dataset.paths = dataset.paths[: args.max_images]
    dataloader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(dataset) >= args.batch_size),
    )
    print(f"Training on {len(dataset):,} dog images | {len(dataloader)} steps/epoch")

    model = BackboneDiffusionUNet(
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        in_channels=1,
        out_channels=1,
        freeze_encoder=args.freeze_encoder,
    ).to(device)
    ema = EMA(model, decay=args.ema_decay)
    scheduler = DDPMScheduler(num_timesteps=args.timesteps, schedule_type=args.schedule).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(dataloader), eta_min=1e-6
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_metrics_path = metrics_dir / "training_metrics.txt"
    with open(train_metrics_path, "w", encoding="utf-8") as f:
        f.write(
            f"[Training Metrics]\n"
            f"backbone={args.backbone} | pretrained={args.pretrained} | image_size={args.image_size} | "
            f"batch_size={args.batch_size} | epochs={args.epochs} | lr={args.lr} | "
            f"timesteps={args.timesteps} | schedule={args.schedule} | "
            f"use_min_snr={args.use_min_snr} | snr_clamp={args.snr_clamp} | num_images={len(dataset)}\n"
        )

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)

        for images in pbar:
            images = images.to(device, non_blocking=True)
            b = images.shape[0]
            t = torch.randint(0, scheduler.num_timesteps, (b,), device=device).long()
            noisy_images, target_noise = scheduler.q_sample(images, t)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_noise = model(noisy_images, t)
                if args.use_min_snr:
                    # Min-SNR-gamma weighting (Hang et al., 2023): dampens high-SNR
                    # low-noise timesteps so gradients stay balanced across all t.
                    alpha_bar = scheduler.alphas_cumprod[t]
                    snr = alpha_bar / (1.0 - alpha_bar)
                    snr_weight = torch.clamp(snr, max=args.snr_clamp) / snr
                    raw_loss = F.mse_loss(pred_noise, target_noise, reduction="none")
                    loss = (raw_loss.mean(dim=[1, 2, 3]) * snr_weight).mean()
                else:
                    # Standard uniform DDPM noise-prediction MSE objective
                    loss = F.mse_loss(pred_noise, target_noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            ema.update(model)

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / len(dataloader)
        epoch_line = f"Epoch {epoch + 1:03d}/{args.epochs:03d} | Avg MSE Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}"
        print(epoch_line)
        with open(train_metrics_path, "a", encoding="utf-8") as f:
            f.write(epoch_line + "\n")

        if args.sample_every > 0 and ((epoch + 1) % args.sample_every == 0 or (epoch + 1) == args.epochs):
            samples = scheduler.sample(ema.ema_model, shape=(args.num_samples, 1, args.image_size, args.image_size), device=device)
            nrow = int(math.isqrt(args.num_samples))
            tv_utils.save_image(samples, samples_dir / f"sample_epoch_{epoch + 1:04d}.png", nrow=nrow)

            grid = tv_utils.make_grid(samples.cpu(), nrow=nrow).permute(1, 2, 0).numpy()
            fig = plt.figure(figsize=(6, 6))
            plt.imshow(grid, cmap="gray")
            plt.title(f"Generated Dogs — Epoch {epoch + 1}")
            plt.axis("off")
            plt.savefig(samples_dir / f"sample_epoch_{epoch + 1:04d}_labeled.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        if args.save_every > 0 and ((epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs):
            ckpt_path = ckpt_dir / f"ckpt_epoch_{epoch + 1:04d}.pt"
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema.ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
