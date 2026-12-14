#!/usr/bin/env python3
"""
Milestone 4: Fine-tune 10 separate breed-specific 128x128 grayscale DDPM models
(100 epochs each) starting from the winning all-breeds checkpoint (e.g., random_encoder.pt).

Compatible with checkpoints saved by dog_diffusion_colab_new.py ("ema", "model", or raw state_dict).

Example (Google Colab / local GPU):
    python3 ddpm/finetune_10_breeds.py \
        --base-ckpt ./outputs/min_snr/checkpoints/ckpt_epoch_0200.pt \
        --data-dir ./data/combined_dogs \
        --output-dir ./outputs/breed_models \
        --epochs 100 --lr 5e-5 --batch-size 32
"""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models
from torchvision import transforms, utils as tv_utils
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


BREED_INFO: List[Tuple[str, str, str]] = [
    ("n02086240", "shih_tzu", "Shih-Tzu"),
    ("n02087394", "rhodesian_ridgeback", "Rhodesian Ridgeback"),
    ("n02088364", "beagle", "Beagle"),
    ("n02089973", "english_foxhound", "English Foxhound"),
    ("n02093754", "border_terrier", "Border Terrier"),
    ("n02096294", "australian_terrier", "Australian Terrier"),
    ("n02099601", "golden_retriever", "Golden Retriever"),
    ("n02105641", "old_english_sheepdog", "Old English Sheepdog"),
    ("n02111889", "samoyed", "Samoyed"),
    ("n02115641", "dingo", "Dingo"),
]

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim != 1:
            timesteps = timesteps.view(-1)
        half_dim = self.dim // 2
        exponent = -math.log(self.max_period) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
        ) / max(half_dim - 1, 1)
        freqs = torch.exp(exponent)
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TimeEmbedding(nn.Module):
    def __init__(self, base_dim: int, time_emb_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.mlp(timesteps)


def _valid_group_count(channels: int, max_groups: int = 32) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class TimeConditionedResBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: Optional[int] = None,
        dropout: float = 0.0,
        groups: int = 32,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_valid_group_count(in_channels, groups), in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_mlp = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_channels * 2))
            if time_emb_dim is not None
            else None
        )
        self.norm2 = nn.GroupNorm(_valid_group_count(out_channels, groups), out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.norm2(h)
        if self.time_mlp is not None and t_emb is not None:
            scale_shift = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
            scale, shift = scale_shift.chunk(2, dim=1)
            h = h * (1.0 + scale) + shift
        h = self.conv2(self.dropout(self.act2(h)))
        return h + self.shortcut(x)


class MLPBlock2d(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0, dropout: float = 0.0, groups: int = 32) -> None:
        super().__init__()
        hidden_dim = int(channels * mlp_ratio)
        self.norm = nn.GroupNorm(_valid_group_count(channels, groups), channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x).permute(0, 2, 3, 1)
        h = self.mlp(h).permute(0, 3, 1, 2)
        return residual + h


def _replace_batchnorm_with_groupnorm(module: nn.Module, num_groups: int = 32) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            g = _valid_group_count(child.num_features, num_groups)
            new_norm = nn.GroupNorm(num_groups=g, num_channels=child.num_features)
            if child.affine:
                with torch.no_grad():
                    new_norm.weight.copy_(child.weight)
                    new_norm.bias.copy_(child.bias)
            setattr(module, name, new_norm)
        else:
            _replace_batchnorm_with_groupnorm(child, num_groups)
    return module


class TorchvisionResNetEncoder(nn.Module):
    SUPPORTED_MODELS = {
        "resnet18": (tv_models.resnet18, tv_models.ResNet18_Weights.DEFAULT, [64, 64, 128, 256, 512]),
        "resnet34": (tv_models.resnet34, tv_models.ResNet34_Weights.DEFAULT, [64, 64, 128, 256, 512]),
        "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT, [64, 256, 512, 1024, 2048]),
        "resnet101": (tv_models.resnet101, tv_models.ResNet101_Weights.DEFAULT, [64, 256, 512, 1024, 2048]),
    }

    def __init__(self, backbone_name: str = "resnet34", pretrained: bool = False, in_channels: int = 1) -> None:
        super().__init__()
        constructor, default_weights, self.out_channels = self.SUPPORTED_MODELS[backbone_name]
        backbone = constructor(weights=default_weights if pretrained else None)
        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels, old_conv.out_channels,
                kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                padding=old_conv.padding, bias=old_conv.bias is not None,
            )
            if pretrained:
                with torch.no_grad():
                    new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))
            backbone.conv1 = new_conv
        backbone = _replace_batchnorm_with_groupnorm(backbone, num_groups=32)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        s1 = self.stem(x)
        s2 = self.layer1(self.maxpool(s1))
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        s5 = self.layer4(s4)
        return [s1, s2, s3, s4, s5]


class DecoderStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        time_emb_dim: int,
        use_mlp: bool = False,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.upsampleConv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.block1 = TimeConditionedResBlock(out_channels + skip_channels, out_channels, time_emb_dim=time_emb_dim, dropout=dropout)
        self.block2 = TimeConditionedResBlock(out_channels, out_channels, time_emb_dim=time_emb_dim, dropout=dropout)
        self.mlp_block = MLPBlock2d(out_channels, mlp_ratio=mlp_ratio, dropout=dropout) if use_mlp else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.upsampleConv(x)
        x = torch.cat([x, skip], dim=1)
        x = self.block1(x, t_emb)
        x = self.block2(x, t_emb)
        return self.mlp_block(x)


class BackboneDiffusionUNet(nn.Module):
    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = False,
        in_channels: int = 1,
        out_channels: Optional[int] = None,
        stem_channels: int = 64,
        decoder_channels: Sequence[int] = (256, 128, 64, 64, 64),
        time_emb_dim: int = 256,
        mlp_decoder_stages: Sequence[bool] = (True, False, False, False, False),
        mlp_ratio: float = 4.0,
        freeze_encoder: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.time_mlp = TimeEmbedding(base_dim=stem_channels, time_emb_dim=time_emb_dim)
        self.full_res_stem = TimeConditionedResBlock(in_channels, stem_channels, time_emb_dim=time_emb_dim, dropout=dropout)
        self.encoder = TorchvisionResNetEncoder(backbone_name=backbone_name, pretrained=pretrained, in_channels=in_channels)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        enc_channels = list(self.encoder.out_channels)
        bottleneck_ch = enc_channels[-1]
        self.mid_block1 = TimeConditionedResBlock(bottleneck_ch, bottleneck_ch, time_emb_dim=time_emb_dim, dropout=dropout)
        self.mid_mlp = MLPBlock2d(bottleneck_ch, mlp_ratio=mlp_ratio, dropout=dropout)
        self.mid_block2 = TimeConditionedResBlock(bottleneck_ch, bottleneck_ch, time_emb_dim=time_emb_dim, dropout=dropout)

        skip_channels_list = list(reversed(enc_channels[:-1])) + [stem_channels]
        self.decoder_stages = nn.ModuleList()
        prev_ch = bottleneck_ch
        for skip_ch, dec_ch, use_mlp in zip(skip_channels_list, decoder_channels, mlp_decoder_stages):
            self.decoder_stages.append(
                DecoderStage(prev_ch, skip_ch, dec_ch, time_emb_dim=time_emb_dim, use_mlp=use_mlp, mlp_ratio=mlp_ratio, dropout=dropout)
            )
            prev_ch = dec_ch

        self.final_norm = nn.GroupNorm(_valid_group_count(prev_ch), prev_ch)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(prev_ch, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.final_conv.weight)
        if self.final_conv.bias is not None:
            nn.init.zeros_(self.final_conv.bias)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(timesteps)
        s0 = self.full_res_stem(x, t_emb)
        enc_features = self.encoder(x)
        skips = list(reversed(enc_features[:-1])) + [s0]
        h = self.mid_block2(self.mid_mlp(self.mid_block1(enc_features[-1], t_emb)), t_emb)
        for stage, skip in zip(self.decoder_stages, skips):
            h = stage(h, skip, t_emb)
        return self.final_conv(self.final_act(self.final_norm(h)))


class DDPMScheduler(nn.Module):
    def __init__(self, num_timesteps: int = 1000, schedule_type: str = "cosine", beta_start: float = 1e-4, beta_end: float = 0.02) -> None:
        super().__init__()
        self.num_timesteps = num_timesteps
        if schedule_type == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        elif schedule_type == "cosine":
            betas = self._cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"Unknown schedule_type '{schedule_type}'.")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("posterior_variance", betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-4, 0.9999)

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        return coeff.gather(-1, t).reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            self._extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise,
            noise,
        )

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, t_index: int) -> torch.Tensor:
        t = torch.full((x_t.shape[0],), t_index, device=x_t.device, dtype=torch.long)
        pred_noise = model(x_t, t)
        pred_x_0 = (
            self._extract(torch.sqrt(1.0 / self.alphas_cumprod), t, x_t.shape) * x_t
            - self._extract(torch.sqrt(1.0 / self.alphas_cumprod - 1.0), t, x_t.shape) * pred_noise
        ).clamp(-1.0, 1.0)
        mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * pred_x_0
            + self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        if t_index == 0:
            return mean
        return mean + torch.sqrt(self._extract(self.posterior_variance, t, x_t.shape)) * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(self, model: nn.Module, shape: Tuple[int, int, int, int], device: torch.device) -> torch.Tensor:
        model.eval()
        img = torch.randn(shape, device=device)
        for i in tqdm(reversed(range(self.num_timesteps)), total=self.num_timesteps, desc="Sampling", leave=False):
            img = self.p_sample(model, img, i)
        return (img.clamp(-1.0, 1.0) + 1.0) * 0.5


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema_model.state_dict().items():
            mv = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.copy_(ema_v * self.decay + (1.0 - self.decay) * mv)
            else:
                ema_v.copy_(mv)


class BreedImageDataset(Dataset):
    """Single-breed PyTorch Dataset that loads grayscale images scaled to ``[-1, 1]``.

    Attributes:
        EXTENSIONS (set[str]): Supported lowercase image file extensions.
        paths (list[Path]): Sorted list of discovered image paths under ``root``.
        transform (transforms.Compose): Resize, crop, optional flip, grayscale,
            and ``[-1, 1]`` normalization pipeline.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, root: Path, image_size: int = 128, augment: bool = True) -> None:
        """Index all images in a breed folder and build the transform pipeline.

        Args:
            root: Path to a breed's ``train/<synset>`` or ``val/<synset>`` folder.
            image_size: Square spatial resolution (height and width).
            augment: If ``True``, enables ``RandomHorizontalFlip``.

        Raises:
            RuntimeError: If no supported image files are found under ``root``.
        """
        self.paths = sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in self.EXTENSIONS)
        if not self.paths:
            raise RuntimeError(f"No images found in {root}")
        tfms = [transforms.Resize(image_size), transforms.CenterCrop(image_size)]
        if augment:
            tfms.append(transforms.RandomHorizontalFlip())
        tfms.extend([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        self.transform = transforms.Compose(tfms)

    def __len__(self) -> int:
        """Return the number of images in this breed split."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Load and preprocess a single image as a ``(1, H, W)`` tensor in ``[-1, 1]``.

        Args:
            idx: Zero-based index into ``self.paths``.

        Returns:
            Preprocessed grayscale image tensor of shape ``(1, image_size, image_size)``.
        """
        with Image.open(self.paths[idx]) as im:
            return self.transform(im.convert("RGB"))


# ---------------------------------------------------------------------------
# Checkpoint Loading & Bucketed Validation
# ---------------------------------------------------------------------------

def load_base_weights(model: nn.Module, ckpt_path: Path, device: torch.device) -> None:
    """Load base or fine-tuned U-Net weights from a checkpoint file into ``model``.

    Supports checkpoints saved with ``'ema'``, ``'model'``, ``'state_dict'``,
    or raw ``state_dict`` keys.

    Args:
        model: Target ``BackboneDiffusionUNet`` instance.
        ckpt_path: Path to the ``.pt`` / ``.pth`` checkpoint file.
        device: Compute device onto which weights are mapped.

    Raises:
        ValueError: If the loaded object is not a recognized checkpoint dictionary.
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict):
        if "ema" in ckpt:
            state = ckpt["ema"]
            src_key = "ema"
        elif "model" in ckpt:
            state = ckpt["model"]
            src_key = "model"
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
            src_key = "state_dict"
        else:
            state = ckpt
            src_key = "raw_dict"
    else:
        raise ValueError(f"Unrecognized checkpoint format at {ckpt_path}")
    model.load_state_dict(state, strict=True)
    print(f"  Loaded base weights from {ckpt_path} (key='{src_key}')", flush=True)


@torch.no_grad()
def evaluate_bucketed_val_mse(
    model: nn.Module,
    scheduler: DDPMScheduler,
    val_loader: DataLoader,
    device: torch.device,
    samples_per_bucket: int = 4,
) -> Dict[str, float]:
    """Estimate held-out validation MSE across Low, Mid, and High noise buckets.

    Samples ``samples_per_bucket`` random timesteps per batch inside each bucket
    (``[0, 250)``, ``[250, 750)``, ``[750, 1000)``) and computes both per-bucket
    means and the ``0.25 / 0.50 / 0.25`` weighted overall validation MSE.

    Args:
        model: Fine-tuned U-Net in evaluation mode.
        scheduler: ``DDPMScheduler`` matching the model's noise schedule.
        val_loader: ``DataLoader`` over the breed's held-out validation split.
        device: Compute device for inference.
        samples_per_bucket: Number of random timestep draws per batch per bucket.

    Returns:
        Dictionary with keys ``'low'``, ``'mid'``, ``'high'``, and
        ``'weighted_overall'``.
    """
    model.eval()
    buckets = {"low": (0, 250), "mid": (250, 750), "high": (750, 1000)}
    sums = {k: 0.0 for k in buckets}
    counts = {k: 0 for k in buckets}

    for images in val_loader:
        images = images.to(device, non_blocking=True)
        b = images.shape[0]
        for bname, (lo, hi) in buckets.items():
            for _ in range(samples_per_bucket):
                t = torch.randint(lo, hi, (b,), device=device).long()
                noisy, target = scheduler.q_sample(images, t)
                pred = model(noisy, t)
                sums[bname] += F.mse_loss(pred, target).item() * b
                counts[bname] += b

    res = {k: sums[k] / max(counts[k], 1) for k in buckets}
    res["weighted_overall"] = 0.25 * res["low"] + 0.50 * res["mid"] + 0.25 * res["high"]
    return res


# ---------------------------------------------------------------------------
# Single-Breed Fine-Tuning Routine
# ---------------------------------------------------------------------------

def finetune_single_breed(
    synset: str,
    slug: str,
    display_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict:
    """Fine-tune one breed-specific DDPM model and save its checkpoint and metrics.

    Supports automatic resumption from intermediate ``ckpt_epoch_*.pt`` files
    and skips already-completed breeds unless ``--overwrite`` is set. Saves
    periodic sample grids, ``final_epoch_XXXX.pt``, and ``metrics.json`` under
    ``<output_dir>/<synset>_<slug>/``.

    Args:
        synset: ImageNet synset ID (e.g., ``'n02111889'``).
        slug: Filesystem-safe breed name (e.g., ``'samoyed'``).
        display_name: Human-readable breed name (e.g., ``'Samoyed'``).
        args: Parsed CLI arguments controlling LR, epochs, Min-SNR, and paths.
        device: Compute device for training and validation.

    Returns:
        Summary dictionary recording dataset sizes, training losses, bucketed
        validation MSE, elapsed runtime, and final checkpoint path.
    """
    breed_out = Path(args.output_dir) / f"{synset}_{slug}"
    ckpt_dir = breed_out / "checkpoints"
    samples_dir = breed_out / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    final_ckpt = breed_out / f"final_epoch_{args.epochs:04d}.pt"
    metrics_json = breed_out / "metrics.json"
    if final_ckpt.exists() and metrics_json.exists() and not args.overwrite:
        print(f"\n[{synset} | {display_name}] Already completed ({final_ckpt.name}), skipping.", flush=True)
        return json.loads(metrics_json.read_text(encoding="utf-8"))

    train_dir = Path(args.data_dir) / "train" / synset
    val_dir = Path(args.data_dir) / "val" / synset
    train_ds = BreedImageDataset(train_dir, image_size=args.image_size, augment=True)
    val_ds = BreedImageDataset(val_dir, image_size=args.image_size, augment=False) if val_dir.exists() else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) > args.batch_size),
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
        if val_ds is not None
        else None
    )

    print(
        f"\n{'=' * 72}\n"
        f"Fine-Tuning [{synset} | {display_name}]\n"
        f"  Train images: {len(train_ds):,} ({len(train_loader)} steps/epoch) | "
        f"Val images: {len(val_ds) if val_ds else 0:,} | Epochs: {args.epochs} | LR: {args.lr}\n"
        f"{'=' * 72}",
        flush=True,
    )

    model = BackboneDiffusionUNet(
        backbone_name=args.backbone,
        pretrained=False,
        in_channels=1,
        out_channels=1,
        freeze_encoder=args.freeze_encoder,
    ).to(device)

    if args.base_ckpt and not args.from_scratch:
        load_base_weights(model, Path(args.base_ckpt), device)
    else:
        print("  Training from scratch (no base checkpoint loaded).", flush=True)

    ema = EMA(model, decay=args.ema_decay)
    scheduler = DDPMScheduler(num_timesteps=args.timesteps, schedule_type=args.schedule).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, args.epochs * len(train_loader))
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.min_lr)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Resume from latest intermediate checkpoint inside this breed folder if present
    start_epoch = 0
    existing_ckpts = sorted(ckpt_dir.glob("ckpt_epoch_*.pt"))
    if existing_ckpts and not args.overwrite:
        latest = existing_ckpts[-1]
        state = torch.load(latest, map_location=device)
        model.load_state_dict(state["model"])
        ema.ema_model.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        if "lr_scheduler" in state:
            lr_scheduler.load_state_dict(state["lr_scheduler"])
        start_epoch = int(state["epoch"]) + 1
        print(f"  Resuming from {latest.name} at epoch {start_epoch + 1}/{args.epochs}", flush=True)

    loss_history = []
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"{slug} Ep {epoch + 1}/{args.epochs}", leave=False)

        for images in pbar:
            images = images.to(device, non_blocking=True)
            b = images.shape[0]
            t = torch.randint(0, scheduler.num_timesteps, (b,), device=device).long()
            noisy_images, target_noise = scheduler.q_sample(images, t)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_noise = model(noisy_images, t)
                if args.use_min_snr:
                    alpha_bar = scheduler.alphas_cumprod[t]
                    snr = alpha_bar / (1.0 - alpha_bar)
                    snr_weight = torch.clamp(snr, max=args.snr_clamp) / snr
                    raw_loss = F.mse_loss(pred_noise, target_noise, reduction="none")
                    loss = (raw_loss.mean(dim=[1, 2, 3]) * snr_weight).mean()
                else:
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

        avg_loss = epoch_loss / max(len(train_loader), 1)
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0 or epoch == start_epoch or (epoch + 1) == args.epochs:
            print(
                f"  [{slug}] Epoch {epoch + 1:03d}/{args.epochs:03d} | "
                f"Avg Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )

        if args.sample_every > 0 and ((epoch + 1) % args.sample_every == 0 or (epoch + 1) == args.epochs):
            samples = scheduler.sample(ema.ema_model, shape=(args.num_samples, 1, args.image_size, args.image_size), device=device)
            nrow = int(math.isqrt(args.num_samples))
            tv_utils.save_image(samples, samples_dir / f"sample_epoch_{epoch + 1:04d}.png", nrow=nrow)
            grid = tv_utils.make_grid(samples.cpu(), nrow=nrow).permute(1, 2, 0).numpy()
            fig = plt.figure(figsize=(6, 6))
            plt.imshow(grid, cmap="gray")
            plt.title(f"{display_name} — Epoch {epoch + 1}")
            plt.axis("off")
            plt.savefig(samples_dir / f"sample_epoch_{epoch + 1:04d}_labeled.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        if args.save_every > 0 and (epoch + 1) % args.save_every == 0 and (epoch + 1) < args.epochs:
            torch.save({
                "epoch": epoch,
                "synset": synset,
                "breed": display_name,
                "model": model.state_dict(),
                "ema": ema.ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
            }, ckpt_dir / f"ckpt_epoch_{epoch + 1:04d}.pt")

    # Save final checkpoint
    torch.save({
        "epoch": args.epochs - 1,
        "synset": synset,
        "breed": display_name,
        "model": model.state_dict(),
        "ema": ema.ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, final_ckpt)
    print(f"  Saved final checkpoint: {final_ckpt}", flush=True)

    # Evaluate bucketed validation MSE
    val_metrics = None
    if val_loader is not None and not args.skip_val:
        val_metrics = evaluate_bucketed_val_mse(ema.ema_model, scheduler, val_loader, device)
        print(
            f"  [{slug}] Val MSE -> Low: {val_metrics['low']:.5f} | Mid: {val_metrics['mid']:.5f} | "
            f"High: {val_metrics['high']:.5f} | Weighted: {val_metrics['weighted_overall']:.5f}",
            flush=True,
        )

    elapsed = time.time() - t0
    result = {
        "synset": synset,
        "slug": slug,
        "breed": display_name,
        "train_images": len(train_ds),
        "val_images": len(val_ds) if val_ds else 0,
        "epochs": args.epochs,
        "lr": args.lr,
        "base_ckpt": str(args.base_ckpt) if (args.base_ckpt and not args.from_scratch) else None,
        "final_train_loss": loss_history[-1] if loss_history else None,
        "min_train_loss": min(loss_history) if loss_history else None,
        "val_mse": val_metrics,
        "elapsed_seconds": round(elapsed, 1),
        "final_checkpoint": str(final_ckpt),
    }
    metrics_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 10-breed Milestone 4 fine-tuning.

    Returns:
        ``argparse.Namespace`` with base checkpoint, dataset/output directories,
        breed filter, optimization hyperparameters, and resume/overwrite flags.
    """
    ap = argparse.ArgumentParser(description="Fine-tune 10 breed-specific DDPM models (100 epochs each).")
    ap.add_argument("--base-ckpt", type=str, default="./outputs/min_snr/checkpoints/ckpt_epoch_0200.pt",
                    help="Path to base all-breeds checkpoint (e.g., Min-SNR ckpt_epoch_0200.pt)")
    ap.add_argument("--from-scratch", action="store_true", help="Train from scratch instead of loading --base-ckpt")
    ap.add_argument("--data-dir", type=str, default="./data/combined_dogs",
                    help="Root dataset directory containing train/<synset>/ and val/<synset>/")
    ap.add_argument("--output-dir", type=str, default="./outputs/breed_models",
                    help="Directory to save per-breed checkpoints, samples, and metrics")
    ap.add_argument("--breeds", nargs="*", default=None,
                    help="Optional subset of synsets or slugs to train (default: all 10 breeds)")
    ap.add_argument("--backbone", type=str, default="resnet34", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5, help="Initial fine-tuning learning rate")
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--use-min-snr", action="store_true", default=True)
    ap.add_argument("--no-min-snr", action="store_false", dest="use_min_snr")
    ap.add_argument("--snr-clamp", type=float, default=5.0)
    ap.add_argument("--freeze-encoder", action="store_true", default=False)
    ap.add_argument("--sample-every", type=int, default=25, help="Generate sample grid every N epochs (0 to disable)")
    ap.add_argument("--save-every", type=int, default=25, help="Save resumable checkpoint every N epochs")
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--skip-val", action="store_true", help="Skip post-training bucketed validation MSE")
    ap.add_argument("--overwrite", action="store_true", help="Re-train even if final checkpoint already exists")
    return ap.parse_args()


def main() -> None:
    """Iterate over selected dog breeds, fine-tune each model, and write summary JSON."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    selected = []
    for syn, slug, name in BREED_INFO:
        if not args.breeds or syn in args.breeds or slug in args.breeds:
            selected.append((syn, slug, name))
    if not selected:
        raise ValueError(f"No matching breeds for --breeds {args.breeds}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    summary = {}
    summary_path = Path(args.output_dir) / "finetune_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    t_all = time.time()
    for syn, slug, name in selected:
        res = finetune_single_breed(syn, slug, name, args, device)
        summary[syn] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nFinished {len(selected)} breed models in {(time.time() - t_all) / 60:.1f} min.", flush=True)
    print(f"Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
