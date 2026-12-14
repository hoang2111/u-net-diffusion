"""Core DDPM architecture, noise scheduler, and checkpoint utilities.

This module implements the complete neural network and diffusion process for
128x128 grayscale dog generation:
    - ``SinusoidalPosEmb`` & ``TimeEmbedding``: Sinusoidal timestep encodings
      projected through a 2-layer SiLU MLP.
    - ``TimeConditionedResBlock``: GroupNorm residual block with Adaptive Group
      Normalization (FiLM scale and shift) conditioned on timestep embeddings.
    - ``MLPBlock2d``: Channel-mixing 2D MLP block used at the bottleneck and
      coarsest decoder stage.
    - ``TorchvisionResNetEncoder``: Multi-scale ResNet encoder with GroupNorm
      replacing BatchNorm2d and grayscale 1-channel input adaptation.
    - ``DecoderStage`` & ``BackboneDiffusionUNet``: Full 5-stage U-Net with
      skip connections from the ResNet encoder and full-resolution stem.
    - ``DDPMScheduler``: Forward noising (``q_sample``) and 1,000-step reverse
      sampling (``p_sample`` / ``sample``) with cosine or linear beta schedules
      and per-step ``[-1, 1]`` clean-image clamping.
    - ``EMA`` & ``load_checkpoint_weights``: Shadow-weight averaging and
      checkpoint loading utilities.
"""

import copy
import math
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


def configure_local_torch_cache() -> None:
    """Configure ``TORCH_HOME`` and ``torch.hub`` to use a local offline cache.

    Searches candidate ``torch_cache/`` directories next to this package and in
    the project root so pretrained torchvision weights (ResNet-34, Inception-v3)
    load without internet access on air-gapped compute clusters.
    """
    for candidate in (
        Path(__file__).resolve().parent.parent / "torch_cache",
        Path(__file__).resolve().parent / "torch_cache",
        Path("./torch_cache").resolve(),
    ):
        if candidate.exists():
            os.environ.setdefault("TORCH_HOME", str(candidate))
            torch.hub.set_dir(str(candidate / "hub"))
            return


def get_device() -> torch.device:
    """Return the fastest available PyTorch compute device.

    Returns:
        ``torch.device`` prioritized as CUDA GPU, then Apple Silicon MPS, then CPU.
    """
    return torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )


class SinusoidalPosEmb(nn.Module):
    """Transformer-style sinusoidal positional embedding for diffusion timesteps.

    Maps integer timesteps ``t`` into a fixed-dimension vector of sine and
    cosine frequencies spanning ``[1, 1 / max_period]``.
    """

    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        """Initialize the sinusoidal embedding layer.

        Args:
            dim: Output embedding dimensionality.
            max_period: Maximum wavelength controlling the lowest frequency.
        """
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Compute sinusoidal embeddings for a batch of timesteps.

        Args:
            timesteps: 1D integer or float tensor of shape ``(B,)``.

        Returns:
            Float tensor of shape ``(B, dim)``.
        """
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
    """Maps scalar diffusion timesteps to a learned dense conditioning vector."""

    def __init__(self, base_dim: int, time_emb_dim: int) -> None:
        """Initialize the sinusoidal encoder + 2-layer SiLU MLP.

        Args:
            base_dim: Dimensionality of the raw sinusoidal encoding.
            time_emb_dim: Dimensionality of the projected timestep embedding.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Project integer timesteps to conditioning vectors.

        Args:
            timesteps: Tensor of shape ``(B,)`` with values in ``[0, T-1]``.

        Returns:
            Float tensor of shape ``(B, time_emb_dim)``.
        """
        return self.mlp(timesteps)


def _valid_group_count(channels: int, max_groups: int = 32) -> int:
    """Return the largest divisor of ``channels`` that does not exceed ``max_groups``.

    Args:
        channels: Number of feature channels to normalize with GroupNorm.
        max_groups: Upper bound on the number of channel groups.

    Returns:
        Integer group count guaranteed to evenly divide ``channels``.
    """
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class TimeConditionedResBlock(nn.Module):
    """Residual block with Adaptive Group Normalization (FiLM scale & shift).

    Conditioning injects timestep information via channel-wise modulation
    ``h = norm(h) * (1 + scale) + shift`` between the two 3x3 convolutions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: Optional[int] = None,
        dropout: float = 0.0,
        groups: int = 32,
    ) -> None:
        """Initialize the time-conditioned residual block.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            time_emb_dim: Dimension of timestep embedding; ``None`` disables FiLM.
            dropout: Dropout probability applied before the second convolution.
            groups: Maximum number of groups for GroupNorm layers.
        """
        super().__init__()
        self.norm1 = nn.GroupNorm(_valid_group_count(in_channels, groups), in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Outputs concatenated (scale, shift) vectors of size out_channels each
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
        """Run the residual block with optional FiLM timestep modulation.

        Args:
            x: Feature map tensor of shape ``(B, in_channels, H, W)``.
            t_emb: Optional timestep embedding of shape ``(B, time_emb_dim)``.

        Returns:
            Output feature map tensor of shape ``(B, out_channels, H, W)``.
        """
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.norm2(h)
        if self.time_mlp is not None and t_emb is not None:
            scale, shift = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
            h = h * (1.0 + scale) + shift
        h = self.conv2(self.dropout(self.act2(h)))
        return h + self.shortcut(x)


class MLPBlock2d(nn.Module):
    """2D channel-mixing MLP block with GroupNorm and residual skip connection.

    Operates independently at every spatial pixel ``(h, w)`` by permuting to
    channels-last layout, expanding channels by ``mlp_ratio``, applying SiLU,
    and projecting back to ``channels``.
    """

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        groups: int = 32,
    ) -> None:
        """Initialize the 2D channel-mixing MLP block.

        Args:
            channels: Number of input and output feature channels.
            mlp_ratio: Hidden-layer expansion multiplier.
            dropout: Dropout probability inside the MLP.
            groups: Maximum number of groups for GroupNorm.
        """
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
        """Apply channel-wise MLP mixing with a residual connection.

        Args:
            x: Feature map tensor of shape ``(B, C, H, W)``.

        Returns:
            Tensor of identical shape ``(B, C, H, W)``.
        """
        residual = x
        h = self.norm(x).permute(0, 2, 3, 1)
        h = self.mlp(h).permute(0, 3, 1, 2)
        return residual + h


def _replace_batchnorm_with_groupnorm(module: nn.Module, num_groups: int = 32) -> nn.Module:
    """Recursively replace all ``BatchNorm2d`` layers with ``GroupNorm``.

    In diffusion models, batch-level statistics are unstable across mixed
    timesteps in a mini-batch; GroupNorm normalizes each image independently.
    Learned affine weight/bias parameters are copied when present.

    Args:
        module: Root ``nn.Module`` to transform in-place.
        num_groups: Maximum number of groups per ``GroupNorm`` layer.

    Returns:
        The modified ``module`` with all ``BatchNorm2d`` layers replaced.
    """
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
    # Wraps a torchvision ResNet backbone with GroupNorm to return 5 multi-scale feature maps.

    SUPPORTED_MODELS = {
        "resnet18": (tv_models.resnet18, tv_models.ResNet18_Weights.DEFAULT, [64, 64, 128, 256, 512]),
        "resnet34": (tv_models.resnet34, tv_models.ResNet34_Weights.DEFAULT, [64, 64, 128, 256, 512]),
        "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT, [64, 256, 512, 1024, 2048]),
        "resnet101": (tv_models.resnet101, tv_models.ResNet101_Weights.DEFAULT, [64, 256, 512, 1024, 2048]),
    }

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = False,
        in_channels: int = 1,
    ) -> None:
        """Initialize the ResNet encoder with GroupNorm and custom input channels.

        Args:
            backbone_name: One of ``'resnet18'``, ``'resnet34'``, ``'resnet50'``,
                or ``'resnet101'``.
            pretrained: If ``True``, loads ImageNet-1K weights (averaging RGB
                filters across channels when ``in_channels == 1``).
            in_channels: Number of input image channels (1 for grayscale).

        Raises:
            ValueError: If ``backbone_name`` is not in ``SUPPORTED_MODELS``.
        """
        super().__init__()
        if backbone_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported torchvision ResNet '{backbone_name}'. "
                f"Choose from {list(self.SUPPORTED_MODELS.keys())}."
            )

        constructor, default_weights, self.out_channels = self.SUPPORTED_MODELS[backbone_name]
        backbone = constructor(weights=default_weights if pretrained else None)

        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
            if pretrained:
                with torch.no_grad():
                    mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1))
            backbone.conv1 = new_conv

        backbone = _replace_batchnorm_with_groupnorm(backbone, num_groups=32)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract 5 hierarchical feature maps from input image ``x``.

        Args:
            x: Input image tensor of shape ``(B, in_channels, H, W)``.

        Returns:
            List ``[s1, s2, s3, s4, s5]`` at spatial strides 1/2, 1/4, 1/8,
            1/16, and 1/32 of the input resolution.
        """
        s1 = self.stem(x)
        s2 = self.layer1(self.maxpool(s1))
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        s5 = self.layer4(s4)
        return [s1, s2, s3, s4, s5]


class DecoderStage(nn.Module):
    # Upsampling stage with skip concatenation, two TimeConditionedResBlocks, and optional MLPBlock2d.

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
        """Initialize one U-Net upsampling stage.

        Args:
            in_channels: Channels arriving from the previous (coarser) stage.
            skip_channels: Channels from the matching encoder skip connection.
            out_channels: Output channels produced by this decoder stage.
            time_emb_dim: Dimensionality of the timestep conditioning vector.
            use_mlp: Whether to append an ``MLPBlock2d`` after the residual blocks.
            mlp_ratio: Hidden expansion ratio for ``MLPBlock2d``.
            dropout: Dropout probability inside residual and MLP blocks.
        """
        super().__init__()
        self.upsampleConv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.block1 = TimeConditionedResBlock(
            out_channels + skip_channels, out_channels, time_emb_dim=time_emb_dim, dropout=dropout
        )
        self.block2 = TimeConditionedResBlock(
            out_channels, out_channels, time_emb_dim=time_emb_dim, dropout=dropout
        )
        self.mlp_block = MLPBlock2d(out_channels, mlp_ratio=mlp_ratio, dropout=dropout) if use_mlp else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """Upsample ``x``, fuse with ``skip``, and refine with time conditioning.

        Args:
            x: Coarser feature map of shape ``(B, in_channels, H_low, W_low)``.
            skip: Encoder skip feature map of shape ``(B, skip_channels, H, W)``.
            t_emb: Timestep embedding of shape ``(B, time_emb_dim)``.

        Returns:
            Refined feature map of shape ``(B, out_channels, H, W)``.
        """
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.upsampleConv(x)
        x = torch.cat([x, skip], dim=1)
        x = self.block1(x, t_emb)
        x = self.block2(x, t_emb)
        return self.mlp_block(x)


class BackboneDiffusionUNet(nn.Module):
    # Diffusion U-Net combining a ResNet encoder backbone and time-conditioned bottleneck + decoder.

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
        """Initialize the full ResNet-encoder + 5-stage decoder DDPM U-Net.

        Args:
            backbone_name: Torchvision ResNet variant for the encoder.
            pretrained: Whether to initialize the ResNet encoder from ImageNet.
            in_channels: Number of input image channels (1 for grayscale).
            out_channels: Number of predicted noise channels (defaults to ``in_channels``).
            stem_channels: Channels in the full-resolution skip stem.
            decoder_channels: Output channel widths for the 5 decoder stages.
            time_emb_dim: Dimensionality of the projected timestep embedding.
            mlp_decoder_stages: Per-stage flags enabling ``MLPBlock2d``.
            mlp_ratio: Expansion ratio for bottleneck and decoder MLP blocks.
            freeze_encoder: If ``True``, freezes ResNet encoder weights.
            dropout: Dropout probability across residual and MLP blocks.
        """
        super().__init__()
        out_channels = out_channels or in_channels

        self.time_mlp = TimeEmbedding(base_dim=stem_channels, time_emb_dim=time_emb_dim)
        self.full_res_stem = TimeConditionedResBlock(
            in_channels=in_channels, out_channels=stem_channels, time_emb_dim=time_emb_dim, dropout=dropout
        )
        self.encoder = TorchvisionResNetEncoder(
            backbone_name=backbone_name, pretrained=pretrained, in_channels=in_channels
        )

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        enc_channels = list(self.encoder.out_channels)
        bottleneck_ch = enc_channels[-1]

        self.mid_block1 = TimeConditionedResBlock(
            bottleneck_ch, bottleneck_ch, time_emb_dim=time_emb_dim, dropout=dropout
        )
        self.mid_mlp = MLPBlock2d(bottleneck_ch, mlp_ratio=mlp_ratio, dropout=dropout)
        self.mid_block2 = TimeConditionedResBlock(
            bottleneck_ch, bottleneck_ch, time_emb_dim=time_emb_dim, dropout=dropout
        )

        skip_channels_list = list(reversed(enc_channels[:-1])) + [stem_channels]
        self.decoder_stages = nn.ModuleList()
        prev_ch = bottleneck_ch
        for skip_ch, dec_ch, use_mlp in zip(skip_channels_list, decoder_channels, mlp_decoder_stages):
            self.decoder_stages.append(
                DecoderStage(
                    in_channels=prev_ch,
                    skip_channels=skip_ch,
                    out_channels=dec_ch,
                    time_emb_dim=time_emb_dim,
                    use_mlp=use_mlp,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
            )
            prev_ch = dec_ch

        self.final_norm = nn.GroupNorm(_valid_group_count(prev_ch), prev_ch)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(prev_ch, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.final_conv.weight)
        if self.final_conv.bias is not None:
            nn.init.zeros_(self.final_conv.bias)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Predict the Gaussian noise ``epsilon`` added to ``x`` at ``timesteps``.

        Args:
            x: Noisy input images of shape ``(B, in_channels, H, W)``.
            timesteps: Integer diffusion timesteps of shape ``(B,)``.

        Returns:
            Predicted noise tensor of shape ``(B, out_channels, H, W)``.
        """
        t_emb = self.time_mlp(timesteps)
        s0 = self.full_res_stem(x, t_emb)
        enc_features = self.encoder(x)
        skips = list(reversed(enc_features[:-1])) + [s0]

        # Bottleneck at 1/32 spatial resolution (4x4 for 128x128 inputs)
        h = self.mid_block1(enc_features[-1], t_emb)
        h = self.mid_mlp(h)
        h = self.mid_block2(h, t_emb)

        # Progressive upsampling back to full resolution using encoder skips
        for stage, skip in zip(self.decoder_stages, skips):
            h = stage(h, skip, t_emb)

        return self.final_conv(self.final_act(self.final_norm(h)))


class DDPMScheduler(nn.Module):
    """DDPM variance schedule, forward noising, and reverse denoising sampler.

    Precomputes closed-form forward diffusion coefficients ``alpha_bar_t`` and
    reverse posterior mean/variance coefficients as registered PyTorch buffers,
    and clamps predicted clean images ``x_0`` to ``[-1, 1]`` at every reverse
    step to prevent variance explosion.
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule_type: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> None:
        """Initialize the DDPM schedule buffers.

        Args:
            num_timesteps: Total number of discrete diffusion steps ``T``.
            schedule_type: ``'cosine'`` (Nichol & Dhariwal) or ``'linear'`` (Ho et al.).
            beta_start: Starting variance for the linear schedule.
            beta_end: Ending variance for the linear schedule.

        Raises:
            ValueError: If ``schedule_type`` is not ``'cosine'`` or ``'linear'``.
        """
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
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)

        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        """Compute the cosine noise schedule from Nichol & Dhariwal (2021).

        Args:
            timesteps: Total number of diffusion steps ``T``.
            s: Small offset preventing ``beta_t`` from being too small near ``t = 0``.

        Returns:
            1D tensor of ``betas`` of shape ``(timesteps,)`` clipped to ``[1e-4, 0.9999]``.
        """
        x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-4, 0.9999)

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        """Gather per-timestep schedule values and reshape for broadcasting.

        Args:
            coeff: 1D buffer of length ``T``.
            t: Batch of timestep indices of shape ``(B,)``.
            x_shape: Target image tensor shape ``(B, C, H, W)``.

        Returns:
            Tensor of shape ``(B, 1, 1, 1)`` broadcastable against ``x_shape``.
        """
        return coeff.gather(-1, t).reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion: sample ``x_t`` directly from clean image ``x_0``.

        Uses the closed-form identity
        ``x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise``.

        Args:
            x_start: Clean images of shape ``(B, C, H, W)`` in ``[-1, 1]``.
            t: Integer timesteps of shape ``(B,)`` in ``[0, T-1]``.
            noise: Optional pre-sampled Gaussian noise; drawn from ``N(0, I)`` if ``None``.

        Returns:
            Tuple ``(x_t, noise)`` of the noisy images and the ground-truth noise.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha_bar = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alpha_bar * x_start + sqrt_one_minus_alpha_bar * noise, noise

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, t_index: int) -> torch.Tensor:
        """Execute one reverse DDPM denoising step ``x_t -> x_{t-1}``.

        Reconstructs ``pred_x_0`` from the U-Net's noise prediction, clamps it
        to ``[-1, 1]`` for numerical stability, computes the posterior mean,
        and adds scaled Gaussian noise for ``t_index > 0``.

        Args:
            model: Trained noise-prediction U-Net.
            x_t: Current noisy batch of shape ``(B, C, H, W)``.
            t_index: Current integer timestep ``t`` in ``[0, T-1]``.

        Returns:
            Denoised batch ``x_{t-1}`` of shape ``(B, C, H, W)``.
        """
        t = torch.full((x_t.shape[0],), t_index, device=x_t.device, dtype=torch.long)
        sqrt_recip_ab = self._extract(torch.sqrt(1.0 / self.alphas_cumprod), t, x_t.shape)
        sqrt_recip_ab_m1 = self._extract(torch.sqrt(1.0 / self.alphas_cumprod - 1.0), t, x_t.shape)

        pred_noise = model(x_t, t)
        pred_x_0 = (sqrt_recip_ab * x_t - sqrt_recip_ab_m1 * pred_noise).clamp(-1.0, 1.0)

        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        model_mean = coef1 * pred_x_0 + coef2 * x_t

        if t_index == 0:
            return model_mean
        posterior_var_t = self._extract(self.posterior_variance, t, x_t.shape)
        return model_mean + torch.sqrt(posterior_var_t) * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(self, model: nn.Module, shape: Tuple[int, int, int, int], device: torch.device) -> torch.Tensor:
        """Generate a batch of images from pure Gaussian noise over ``T`` steps.

        Args:
            model: Trained noise-prediction U-Net.
            shape: Output batch shape ``(B, C, H, W)``.
            device: Target compute device for sampling.

        Returns:
            Generated image tensor of shape ``shape`` rescaled to ``[0, 1]``.
        """
        model.eval()
        img = torch.randn(shape, device=device)
        for i in tqdm(reversed(range(self.num_timesteps)), total=self.num_timesteps, desc="Sampling", leave=False):
            img = self.p_sample(model, img, i)
        return (img.clamp(-1.0, 1.0) + 1.0) * 0.5


class EMA:
    """Exponential Moving Average (EMA) shadow-weight tracker for training."""

    def __init__(self, model: nn.Module, decay: float = 0.9995) -> None:
        """Create a frozen shadow copy of ``model``.

        Args:
            model: Live model whose weights will be tracked.
            decay: Smoothing factor in ``(0, 1)`` applied on each update step.
        """
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Blend live ``model`` parameters into ``self.ema_model`` in-place.

        Args:
            model: Live model after an optimizer step.
        """
        msd = model.state_dict()
        for k, ema_v in self.ema_model.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.copy_(ema_v * self.decay + (1.0 - self.decay) * model_v)
            else:
                ema_v.copy_(model_v)


def load_checkpoint_weights(model: nn.Module, ckpt_path: Path, device: torch.device) -> str:
    """Load saved weights into ``model`` from a checkpoint dictionary or raw state dict.

    Checks for keys in priority order: ``'ema'``, ``'model'``, or a flat
    ``state_dict``.

    Args:
        model: Instantiated ``nn.Module`` to populate.
        ckpt_path: Path to the ``.pt`` / ``.pth`` checkpoint file.
        device: Device to map loaded tensors onto.

    Returns:
        String tag indicating which weight source was loaded (``'ema'``,
        ``'model'``, or ``'raw'``).
    """
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "ema" in checkpoint:
        model.load_state_dict(checkpoint["ema"])
        return "ema"
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
        return "model"
    model.load_state_dict(checkpoint)
    return "raw"
