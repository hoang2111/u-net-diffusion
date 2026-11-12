"""
Diffusion U-Net with a Pretrained Backbone Encoder (torchvision / timm).

Architecture Overview:
- Encoder: Extracts hierarchical multi-scale features using an existing pretrained
  backbone (e.g., ResNet-18/34/50 from `torchvision` or any `timm` backbone with
  `features_only=True`). A full-resolution stem block also captures 1x spatial
  features so the diffusion model preserves pixel-level fidelity.
- Time Embedding: Sinusoidal timestep positional encoding followed by a 2-layer MLP.
- Bottleneck: Time-conditioned residual blocks with a 2D MLP block at the
  lowest spatial resolution (no self-attention).
- Decoder: Progressive upsampling stages that concatenate encoder skip connections
  and inject timestep embeddings into every residual block via Adaptive GroupNorm
  (FiLM scale-and-shift modulation), plus optional 2D MLP blocks.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timesteps: 1D tensor of shape (B,) containing integer or float timesteps.
        Returns:
            Tensor of shape (B, dim).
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
    """Maps scalar timesteps to a dense conditioning vector."""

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
    """Finds the largest divisor of `channels` that is <= `max_groups`."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class TimeConditionedResBlock(nn.Module):
    """
    Residual block with Adaptive Group Normalization (FiLM scale & shift)
    for injecting diffusion timestep embeddings.
    """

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
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_channels * 2),
            )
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

    def forward(
        self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))

        h = self.norm2(h)
        if self.time_mlp is not None and t_emb is not None:
            scale_shift = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
            scale, shift = scale_shift.chunk(2, dim=1)
            h = h * (1.0 + scale) + shift

        h = self.conv2(self.dropout(self.act2(h)))
        return h + self.shortcut(x)


class MLPBlock2d(nn.Module):
    """
    2D MLP block with GroupNorm and residual connection for bottleneck and
    decoder stages (no self-attention).
    """

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        groups: int = 32,
    ) -> None:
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
        x_norm = self.norm(x)
        # Permute (B, C, H, W) -> (B, H, W, C) for Linear layers, then back
        h = x_norm.permute(0, 2, 3, 1)
        h = self.mlp(h)
        h = h.permute(0, 3, 1, 2)
        return residual + h


class TorchvisionResNetEncoder(nn.Module):
    """
    Wraps a torchvision ResNet backbone to return multi-scale feature maps:
    [s1 (1/2), s2 (1/4), s3 (1/8), s4 (1/16), s5 (1/32)].
    """

    SUPPORTED_MODELS = {
        "resnet18": (tv_models.resnet18, tv_models.ResNet18_Weights.DEFAULT, [64, 64, 128, 256, 512]),
        "resnet34": (tv_models.resnet34, tv_models.ResNet34_Weights.DEFAULT, [64, 64, 128, 256, 512]),
        "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT, [64, 256, 512, 1024, 2048]),
        "resnet101": (tv_models.resnet101, tv_models.ResNet101_Weights.DEFAULT, [64, 256, 512, 1024, 2048]),
    }

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = True,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if backbone_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported torchvision ResNet '{backbone_name}'. "
                f"Choose from {list(self.SUPPORTED_MODELS.keys())} or set use_timm=True."
            )

        constructor, default_weights, self.out_channels = self.SUPPORTED_MODELS[backbone_name]
        weights = default_weights if pretrained else None
        backbone = constructor(weights=weights)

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
                    # Initialize from mean of RGB weights
                    mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1))
            backbone.conv1 = new_conv

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 1/2 scale
        self.maxpool = backbone.maxpool  # 1/4 scale
        self.layer1 = backbone.layer1    # 1/4 scale
        self.layer2 = backbone.layer2    # 1/8 scale
        self.layer3 = backbone.layer3    # 1/16 scale
        self.layer4 = backbone.layer4    # 1/32 scale

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        s1 = self.stem(x)              # (B, C1, H/2, W/2)
        s2 = self.layer1(self.maxpool(s1))  # (B, C2, H/4, W/4)
        s3 = self.layer2(s2)           # (B, C3, H/8, W/8)
        s4 = self.layer3(s3)           # (B, C4, H/16, W/16)
        s5 = self.layer4(s4)           # (B, C5, H/32, W/32)
        return [s1, s2, s3, s4, s5]


class TimmBackboneEncoder(nn.Module):
    """
    Wraps any `timm` backbone with `features_only=True` to extract multi-scale
    feature maps.
    """

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = True,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "Please install `timm` (`pip install timm`) to use TimmBackboneEncoder, "
                "or set `use_timm=False` to use torchvision models."
            ) from exc

        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            in_chans=in_channels,
        )
        self.out_channels: List[int] = list(self.encoder.feature_info.channels())

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self.encoder(x)


class DecoderStage(nn.Module):
    """
    Single decoder upsampling stage:
    1. Bilinear upsample + 3x3 Conv to match skip spatial size
    2. Concatenate encoder skip features
    3. Two time-conditioned residual blocks + optional 2D MLP block
    """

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
        self.block1 = TimeConditionedResBlock(
            out_channels + skip_channels,
            out_channels,
            time_emb_dim=time_emb_dim,
            dropout=dropout,
        )
        self.block2 = TimeConditionedResBlock(
            out_channels,
            out_channels,
            time_emb_dim=time_emb_dim,
            dropout=dropout,
        )
        self.mlp_block = (
            MLPBlock2d(out_channels, mlp_ratio=mlp_ratio, dropout=dropout)
            if use_mlp
            else nn.Identity()
        )

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor
    ) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.upsampleConv(x)
        x = torch.cat([x, skip], dim=1)
        x = self.block1(x, t_emb)
        x = self.block2(x, t_emb)
        x = self.mlp_block(x)
        return x


class BackboneDiffusionUNet(nn.Module):
    """
    Diffusion U-Net using an existing pretrained encoder backbone and a
    time-conditioned bottleneck + decoder (using MLPs instead of attention).

    Args:
        backbone_name: Name of the backbone (e.g., 'resnet34', 'resnet50', or any
            timm model name if `use_timm=True`).
        pretrained: Whether to load pretrained ImageNet weights for the backbone.
        in_channels: Number of input image/latent channels (e.g., 3 for RGB).
        out_channels: Number of output channels (defaults to `in_channels`).
        stem_channels: Channels for the full-resolution (1x scale) stem skip path.
        decoder_channels: Channels at each decoder stage from deepest (1/16) to
            shallowest (1/1). Defaults to (256, 128, 64, 64, 64).
        time_emb_dim: Dimension of the MLP timestep embedding.
        mlp_decoder_stages: Tuple of booleans indicating which decoder stages
            include a 2D MLP block (ordered from deepest to shallowest).
        mlp_ratio: Hidden dimension expansion ratio inside `MLPBlock2d`.
        freeze_encoder: If True, freezes the pretrained encoder weights.
        use_timm: If True, loads the backbone via `timm.create_model`.
        dropout: Dropout probability in decoder residual and MLP blocks.
    """

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = True,
        in_channels: int = 3,
        out_channels: Optional[int] = None,
        stem_channels: int = 64,
        decoder_channels: Sequence[int] = (256, 128, 64, 64, 64),
        time_emb_dim: int = 256,
        mlp_decoder_stages: Sequence[bool] = (True, False, False, False, False),
        mlp_ratio: float = 4.0,
        freeze_encoder: bool = False,
        use_timm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels

        # 1. Timestep embedding MLP
        self.time_mlp = TimeEmbedding(base_dim=stem_channels, time_emb_dim=time_emb_dim)

        # 2. Full-resolution (1x) stem to preserve high-frequency spatial details
        self.full_res_stem = TimeConditionedResBlock(
            in_channels=in_channels,
            out_channels=stem_channels,
            time_emb_dim=time_emb_dim,
            dropout=dropout,
        )

        # 3. Pretrained Backbone Encoder (extracts 5 stages: 1/2, 1/4, 1/8, 1/16, 1/32)
        if use_timm:
            self.encoder: nn.Module = TimmBackboneEncoder(
                backbone_name=backbone_name,
                pretrained=pretrained,
                in_channels=in_channels,
            )
        else:
            self.encoder = TorchvisionResNetEncoder(
                backbone_name=backbone_name,
                pretrained=pretrained,
                in_channels=in_channels,
            )

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        enc_channels: List[int] = list(self.encoder.out_channels)
        num_enc_stages = len(enc_channels)

        if len(decoder_channels) != num_enc_stages:
            raise ValueError(
                f"Expected `decoder_channels` of length {num_enc_stages} to match "
                f"encoder stages, got {len(decoder_channels)}."
            )
        if len(mlp_decoder_stages) != num_enc_stages:
            raise ValueError(
                f"Expected `mlp_decoder_stages` of length {num_enc_stages}, "
                f"got {len(mlp_decoder_stages)}."
            )

        # 4. Bottleneck at the deepest encoder feature map (e.g., 1/32 resolution)
        bottleneck_ch = enc_channels[-1]
        self.mid_block1 = TimeConditionedResBlock(
            bottleneck_ch, bottleneck_ch, time_emb_dim=time_emb_dim, dropout=dropout
        )
        self.mid_mlp = MLPBlock2d(
            bottleneck_ch, mlp_ratio=mlp_ratio, dropout=dropout
        )
        self.mid_block2 = TimeConditionedResBlock(
            bottleneck_ch, bottleneck_ch, time_emb_dim=time_emb_dim, dropout=dropout
        )

        # 5. Decoder stages:
        # Skips ordered from deepest skip (1/16) down to full-resolution stem (1/1)
        skip_channels_list = list(reversed(enc_channels[:-1])) + [stem_channels]

        self.decoder_stages = nn.ModuleList()
        prev_ch = bottleneck_ch
        for skip_ch, dec_ch, use_mlp in zip(
            skip_channels_list, decoder_channels, mlp_decoder_stages
        ):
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

        # 6. Final prediction head (zero-initialized for stable diffusion training)
        self.final_norm = nn.GroupNorm(_valid_group_count(prev_ch), prev_ch)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(prev_ch, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.final_conv.weight)
        if self.final_conv.bias is not None:
            nn.init.zeros_(self.final_conv.bias)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Forward pass predicting noise (or velocity) at timestep `t`.

        Args:
            x: Noisy input tensor of shape (B, C, H, W). Spatial dimensions H and W
               should be divisible by 32 (or will be automatically interpolated per stage).
            timesteps: 1D tensor of shape (B,) with diffusion timesteps.

        Returns:
            Predicted noise tensor of shape (B, out_channels, H, W).
        """
        t_emb = self.time_mlp(timesteps)

        # Full-resolution (1x) skip feature
        s0 = self.full_res_stem(x, t_emb)

        # Multi-scale backbone features: [s1 (1/2), s2 (1/4), s3 (1/8), s4 (1/16), s5 (1/32)]
        enc_features = self.encoder(x)
        deepest_feat = enc_features[-1]
        skips = list(reversed(enc_features[:-1])) + [s0]

        # Bottleneck with time conditioning and 2D MLP block
        h = self.mid_block1(deepest_feat, t_emb)
        h = self.mid_mlp(h)
        h = self.mid_block2(h, t_emb)

        # Progressive upsampling with skip connections and time conditioning
        for stage, skip in zip(self.decoder_stages, skips):
            h = stage(h, skip, t_emb)

        return self.final_conv(self.final_act(self.final_norm(h)))


if __name__ == "__main__":
    # Quick sanity check (use pretrained=False for offline testing)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BackboneDiffusionUNet(
        backbone_name="resnet34",
        pretrained=False,
        in_channels=3,
        out_channels=3,
    ).to(device)

    x_noisy = torch.randn(2, 3, 128, 128, device=device)
    t = torch.randint(0, 1000, (2,), device=device)
    pred_noise = model(x_noisy, t)
    print(f"Input shape:  {tuple(x_noisy.shape)}")
    print(f"Output shape: {tuple(pred_noise.shape)}")
    assert pred_noise.shape == x_noisy.shape

