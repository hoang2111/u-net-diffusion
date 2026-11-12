"""
DDPM Training and Sampling Script for BackboneDiffusionUNet.

Features:
- Linear & Cosine noise schedules (Ho et al., 2020; Nichol & Dhariwal, 2021)
- Forward noise addition `q_sample` and reverse denoising `sample`
- Exponential Moving Average (EMA) of model weights
- Mixed-precision training (AMP), gradient clipping, and cosine LR schedule
- Supports custom image folders, torchvision CIFAR-10, or synthetic dummy data
"""

from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, utils as tv_utils
from PIL import Image

from unet_diffusion import BackboneDiffusionUNet


class DDPMScheduler(nn.Module):
    """
    Denoising Diffusion Probabilistic Model (DDPM) noise scheduler.
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule_type: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_timesteps = num_timesteps

        if schedule_type == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        elif schedule_type == "cosine":
            betas = self._cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"Unknown schedule_type '{schedule_type}'. Choose 'linear' or 'cosine'.")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Register buffers so they move automatically with .to(device)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # Calculations for forward diffusion q(x_t | x_0)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-4, 0.9999)

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        """Extracts coefficients at indices `t` and reshapes to `(B, 1, 1, 1)`."""
        batch_size = t.shape[0]
        out = coeff.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion step: samples `x_t ~ q(x_t | x_0)`.
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha_bar = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha_bar = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        x_noisy = sqrt_alpha_bar * x_start + sqrt_one_minus_alpha_bar * noise
        return x_noisy, noise

    @torch.no_grad()
    def p_sample(
        self, model: nn.Module, x_t: torch.Tensor, t_index: int
    ) -> torch.Tensor:
        """Single reverse denoising step `x_{t-1} ~ p_theta(x_{t-1} | x_t)`."""
        b = x_t.shape[0]
        t = torch.full((b,), t_index, device=x_t.device, dtype=torch.long)

        betas_t = self._extract(self.betas, t, x_t.shape)
        sqrt_one_minus_alpha_bar_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x_t.shape)

        # Predict noise using the U-Net
        pred_noise = model(x_t, t)

        # Compute mean of p_theta(x_{t-1} | x_t)
        model_mean = sqrt_recip_alphas_t * (
            x_t - betas_t * pred_noise / sqrt_one_minus_alpha_bar_t
        )

        if t_index == 0:
            return model_mean.clamp(-1.0, 1.0)

        posterior_var_t = self._extract(self.posterior_variance, t, x_t.shape)
        noise = torch.randn_like(x_t)
        return model_mean + torch.sqrt(posterior_var_t) * noise

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Full reverse diffusion loop starting from Gaussian noise x_T ~ N(0, I).
        Returns images scaled in [0, 1].
        """
        model.eval()
        img = torch.randn(shape, device=device)
        for i in reversed(range(0, self.num_timesteps)):
            img = self.p_sample(model, img, i)
        # Rescale from [-1, 1] to [0, 1]
        return ((img.clamp(-1.0, 1.0) + 1.0) * 0.5)


class EMA:
    """Exponential Moving Average for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema_model.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.copy_(ema_v * self.decay + (1.0 - self.decay) * model_v)
            else:
                ema_v.copy_(model_v)


class FlatImageDataset(Dataset):
    """Loads all images recursively from a directory."""

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, root: str, image_size: int = 128) -> None:
        super().__init__()
        self.paths = [
            p
            for p in Path(root).rglob("*")
            if p.suffix.lower() in self.EXTENSIONS
        ]
        if not self.paths:
            raise RuntimeError(f"No images found in directory: {root}")

        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), 0


class DummyImageDataset(Dataset):
    """Synthetic dataset for quick verification and debugging."""

    def __init__(self, length: int = 256, channels: int = 3, image_size: int = 64) -> None:
        self.length = length
        self.channels = channels
        self.image_size = image_size

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = torch.randn(self.channels, self.image_size, self.image_size).clamp(-1.0, 1.0)
        return x, 0


def build_dataloader(args: argparse.Namespace) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize(args.image_size),
            transforms.CenterCrop(args.image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * args.in_channels, std=[0.5] * args.in_channels),
        ]
    )

    if args.dataset == "cifar10":
        dataset: Dataset = datasets.CIFAR10(
            root=args.data_dir, train=True, download=True, transform=transform
        )
    elif args.dataset == "folder":
        dataset = FlatImageDataset(root=args.data_dir, image_size=args.image_size)
    elif args.dataset == "dummy":
        dataset = DummyImageDataset(
            length=args.batch_size * 10,
            channels=args.in_channels,
            image_size=args.image_size,
        )
    else:
        raise ValueError(f"Unsupported dataset type '{args.dataset}'.")

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def train(args: argparse.Namespace) -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    output_dir = Path(args.output_dir)
    samples_dir = output_dir / "samples"
    ckpt_dir = output_dir / "checkpoints"
    samples_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    dataloader = build_dataloader(args)

    # 1. Initialize Backbone Diffusion U-Net
    model = BackboneDiffusionUNet(
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        in_channels=args.in_channels,
        out_channels=args.in_channels,
        freeze_encoder=args.freeze_encoder,
        use_timm=args.use_timm,
        dropout=args.dropout,
    ).to(device)

    ema = EMA(model, decay=args.ema_decay)

    # 2. Initialize DDPM Scheduler
    scheduler = DDPMScheduler(
        num_timesteps=args.timesteps,
        schedule_type=args.schedule,
    ).to(device)

    # 3. Optimizer & LR Scheduler
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(dataloader), eta_min=1e-6
    )

    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    global_step = 0

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        print(f"Resumed from checkpoint '{args.resume}' at epoch {start_epoch}.")

    # 4. Training Loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0

        for step, (images, _) in enumerate(dataloader):
            images = images.to(device, non_blocking=True)
            b = images.shape[0]

            # Sample random timesteps uniformly for each image in the batch
            t = torch.randint(0, scheduler.num_timesteps, (b,), device=device).long()

            # Forward diffusion: add Gaussian noise
            noisy_images, target_noise = scheduler.q_sample(images, t)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_noise = model(noisy_images, t)
                if args.loss_type == "mse":
                    loss = F.mse_loss(pred_noise, target_noise)
                elif args.loss_type == "l1":
                    loss = F.l1_loss(pred_noise, target_noise)
                else:
                    loss = F.smooth_l1_loss(pred_noise, target_noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()

            ema.update(model)

            epoch_loss += loss.item()
            global_step += 1

            if global_step % args.log_every == 0:
                lr_val = optimizer.param_groups[0]["lr"]
                print(
                    f"[Epoch {epoch + 1}/{args.epochs}] "
                    f"Step {step + 1}/{len(dataloader)} | "
                    f"Loss: {loss.item():.4f} | LR: {lr_val:.2e}"
                )

        avg_loss = epoch_loss / max(len(dataloader), 1)
        print(f"===> Epoch {epoch + 1} Complete | Avg Loss: {avg_loss:.4f}")

        # Generate sample grid periodically using EMA weights
        if (epoch + 1) % args.sample_every == 0 or (epoch + 1) == args.epochs:
            sample_shape = (
                args.num_samples,
                args.in_channels,
                args.image_size,
                args.image_size,
            )
            samples = scheduler.sample(ema.ema_model, shape=sample_shape, device=device)
            nrow = int(math.isqrt(args.num_samples))
            sample_path = samples_dir / f"sample_epoch_{epoch + 1:04d}.png"
            tv_utils.save_image(samples, sample_path, nrow=nrow)
            print(f"Saved generated samples to {sample_path}")

        # Save checkpoint periodically
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            ckpt_path = ckpt_dir / f"ckpt_epoch_{epoch + 1:04d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "ema": ema.ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"Saved checkpoint to {ckpt_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Backbone-based Diffusion U-Net (DDPM)"
    )
    # Dataset arguments
    parser.add_argument(
        "--dataset",
        type=str,
        default="folder",
        choices=["cifar10", "folder", "dummy"],
        help="Dataset type: 'folder' (custom image folder), 'cifar10', or 'dummy'.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/dogs",
        help="Path to dataset directory.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Spatial resolution (H and W, must be divisible by 32).",
    )
    parser.add_argument(
        "--in-channels", type=int, default=3, help="Number of input image channels."
    )

    # Model arguments
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet34",
        help="Pretrained backbone name (e.g., resnet18, resnet34, resnet50).",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load pretrained ImageNet weights for the encoder backbone.",
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Freeze pretrained backbone encoder weights during training.",
    )
    parser.add_argument(
        "--use-timm",
        action="store_true",
        help="Load encoder backbone using timm instead of torchvision.",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.0, help="Dropout rate in decoder blocks."
    )

    # Diffusion arguments
    parser.add_argument(
        "--timesteps", type=int, default=1000, help="Number of diffusion timesteps."
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default="cosine",
        choices=["linear", "cosine"],
        help="Noise variance schedule.",
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        default="mse",
        choices=["mse", "l1", "huber"],
        help="Noise prediction objective loss function.",
    )

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument(
        "--grad-clip", type=float, default=1.0, help="Max gradient norm."
    )
    parser.add_argument(
        "--ema-decay", type=float, default=0.9995, help="EMA weight decay factor."
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic mixed precision on CUDA.",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="DataLoader worker processes."
    )

    # Logging & Checkpointing
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Directory to save samples and checkpoints.",
    )
    parser.add_argument(
        "--log-every", type=int, default=25, help="Print training loss every N steps."
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=5,
        help="Generate sample image grid every N epochs.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save model checkpoint every N epochs.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=16,
        help="Number of images to generate when sampling.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Path to checkpoint (.pt) to resume training from.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

