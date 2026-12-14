"""Milestone 1 feasibility check for the ResNet-34 visual encoder backbone.

Passes 50 ImageWoof training images (5 per breed across all 10 breeds) through
``TorchvisionResNetEncoder`` from ``diffusion_architecture.py`` and outputs:
    1. Multi-scale feature map visualizations across stages ``s1`` (1/2) to
       ``s5`` (1/32) saved to ``outputs/backbone_results/backbone_multiscale_features.png``.
    2. A 5x10 grid of all 50 images overlaid with Stage-3 activation heatmaps
       saved to ``outputs/backbone_results/backbone_50_images_grid.png``.
    3. Stage-wise activation L2 norms and a 50x50 Stage-5 cosine similarity
       matrix comparing intra-breed vs. inter-breed clustering saved to
       ``outputs/backbone_results/backbone_stage_statistics.png`` and
       ``outputs/backbone_results/summary.json``.

Usage:
    python3 ddpm/run_backbone_eval.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from diffusion_architecture import TorchvisionResNetEncoder, configure_local_torch_cache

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


def load_50_training_images(
    train_dir: Path, image_size: int = 128
) -> Tuple[torch.Tensor, List[Image.Image], List[str], List[Path]]:
    """Select 50 balanced ImageWoof training images (5 per breed) for inspection.

    Args:
        train_dir: Path to the ImageWoof ``train/`` directory containing one
            subdirectory per synset ID.
        image_size: Target square spatial resolution (height and width).

    Returns:
        A 4-tuple ``(batch, pil_images, breed_labels, selected_paths)`` where:
            - ``batch``: Float tensor of shape ``(50, 3, image_size, image_size)``
              normalized to ``[-1, 1]``.
            - ``pil_images``: Resized RGB ``PIL.Image`` objects for plotting.
            - ``breed_labels``: Human-readable breed name for each image.
            - ``selected_paths``: Source file path for each selected image.
    """
    
    breed_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    selected_paths: List[Path] = []
    breed_labels: List[str] = []

    for bdir in breed_dirs:
        imgs = sorted(bdir.glob("*.JPEG"))[:5]
        for p in imgs:
            selected_paths.append(p)
            breed_labels.append(BREED_NAMES.get(bdir.name, bdir.name))

    selected_paths = selected_paths[:50]
    breed_labels = breed_labels[:50]

    pil_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
        ]
    )
    tensor_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    pil_images: List[Image.Image] = []
    tensors: List[torch.Tensor] = []
    for p in selected_paths:
        img = Image.open(p).convert("RGB")
        img_resized = pil_transform(img)
        pil_images.append(img_resized)
        tensors.append(tensor_transform(img_resized))

    batch = torch.stack(tensors, dim=0)  # (50, 3, H, W)
    return batch, pil_images, breed_labels, selected_paths


def main() -> None:
    """Execute the 50-image ResNet-34 backbone analysis and save plots/JSON.

    Loads 50 ImageWoof training images, runs a forward pass through the
    GroupNorm ResNet-34 encoder, logs per-stage activation statistics and
    Stage-5 intra/inter-breed cosine similarity, and writes three diagnostic
    PNG figures plus ``summary.json`` into ``outputs/backbone_results/``.
    """
    train_dir = Path("data/dogs/train")
    out_dir = Path("outputs/backbone_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_local_torch_cache()

    # Select best available accelerator: Apple Silicon MPS, CUDA GPU, or CPU
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Running visual backbone on device: {device}")

    image_size = 128
    batch, pil_images, breed_labels, paths = load_50_training_images(
        train_dir, image_size=image_size
    )
    print(f"Loaded {len(pil_images)} training images of shape {tuple(batch.shape)}")

    # Initialize the visual backbone from diffusion_architecture.py
    try:
        encoder = TorchvisionResNetEncoder(
            backbone_name="resnet34", pretrained=True, in_channels=3
        ).to(device)
        weights_status = "ImageNet Pretrained (ResNet-34)"
    except Exception as exc:
        print(f"Pretrained download unavailable ({exc}), falling back to random init.")
        encoder = TorchvisionResNetEncoder(
            backbone_name="resnet34", pretrained=False, in_channels=3
        ).to(device)
        weights_status = "Initialized (ResNet-34)"

    encoder.eval()
    with torch.no_grad():
        features = encoder(batch.to(device))

    stage_names = [
        "Stage 1 (Stem, 1/2)",
        "Stage 2 (Layer1, 1/4)",
        "Stage 3 (Layer2, 1/8)",
        "Stage 4 (Layer3, 1/16)",
        "Stage 5 (Layer4, 1/32)",
    ]

    summary_stats = []
    print("\n--- Multi-Scale Backbone Feature Summary (50 Images) ---")
    for idx, (name, feat) in enumerate(zip(stage_names, features), start=1):
        f_cpu = feat.detach().cpu()
        mean_val = float(f_cpu.mean().item())
        std_val = float(f_cpu.std().item())
        max_val = float(f_cpu.max().item())
        l2_norm = float(f_cpu.norm(dim=1).mean().item())
        active_frac = float((f_cpu.abs() > 1e-3).float().mean().item() * 100.0)
        stat = {
            "stage": name,
            "shape": list(f_cpu.shape),
            "channels": int(f_cpu.shape[1]),
            "spatial": f"{f_cpu.shape[2]}x{f_cpu.shape[3]}",
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "max": round(max_val, 4),
            "mean_channel_l2": round(l2_norm, 4),
            "active_pct": round(active_frac, 2),
        }
        summary_stats.append(stat)
        print(
            f"{name:24s} | shape={str(tuple(f_cpu.shape)):18s} | "
            f"mean={mean_val:+.4f} | std={std_val:.4f} | "
            f"L2={l2_norm:.2f} | active={active_frac:.1f}%"
        )

    # Compute intra-breed vs inter-breed cosine similarity in Stage 5 pooled embeddings
    s5_pooled = F.normalize(features[-1].detach().cpu().mean(dim=(-2, -1)), dim=-1)  # (50, 512)
    sim_matrix = s5_pooled @ s5_pooled.T
    intra_sims, inter_sims = [], []
    for i in range(50):
        for j in range(i + 1, 50):
            if breed_labels[i] == breed_labels[j]:
                intra_sims.append(float(sim_matrix[i, j].item()))
            else:
                inter_sims.append(float(sim_matrix[i, j].item()))

    avg_intra = sum(intra_sims) / max(len(intra_sims), 1)
    avg_inter = sum(inter_sims) / max(len(inter_sims), 1)
    print(f"\nStage 5 Cosine Similarity (Intra-breed): {avg_intra:.4f}")
    print(f"Stage 5 Cosine Similarity (Inter-breed): {avg_inter:.4f}")

    # -------------------------------------------------------------------------
    # Figure 1: Multi-scale feature maps for 6 representative dog breeds
    # -------------------------------------------------------------------------
    sample_indices = [0, 5, 10, 20, 30, 40]  # 6 distinct breeds
    fig, axes = plt.subplots(
        len(sample_indices), 6, figsize=(16, 2.6 * len(sample_indices)), dpi=150
    )
    fig.suptitle(
        f"Visual Backbone Multi-Scale Feature Maps ({weights_status})\n"
        "Channel-Mean Activation Magnitude Across Encoder Stages s1 (1/2) → s5 (1/32)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    col_titles = [
        "Input Image\n(128×128×3)",
        "s1: Stem\n(64×64×64)",
        "s2: Layer1\n(32×32×64)",
        "s3: Layer2\n(16×16×128)",
        "s4: Layer3\n(8×8×256)",
        "s5: Layer4\n(4×4×512)",
    ]

    for row_idx, img_idx in enumerate(sample_indices):
        ax_img = axes[row_idx, 0]
        ax_img.imshow(pil_images[img_idx])
        ax_img.set_ylabel(
            f"{breed_labels[img_idx]}\n(#{img_idx + 1})",
            fontsize=10,
            fontweight="bold",
        )
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        if row_idx == 0:
            ax_img.set_title(col_titles[0], fontsize=10, fontweight="bold")

        for s_idx, feat in enumerate(features):
            ax = axes[row_idx, s_idx + 1]
            # Mean absolute activation across channels
            fmap = feat[img_idx].detach().cpu().abs().mean(dim=0).numpy()
            ax.imshow(fmap, cmap="magma", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[s_idx + 1], fontsize=10, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig1_path = out_dir / "backbone_multiscale_features.png"
    plt.savefig(fig1_path)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: All 50 Training Images + Top-Activated Stage-3 Feature Map Overlay
    # -------------------------------------------------------------------------
    fig2, axes2 = plt.subplots(5, 10, figsize=(18, 9.5), dpi=140)
    fig2.suptitle(
        "50 Dog Training Images Processed by the Visual Backbone (with Stage-3 Spatial Activation Contours)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    s3_cpu = features[2].detach().cpu()  # (50, 128, 16, 16)
    for idx in range(50):
        r, c = divmod(idx, 10)
        ax = axes2[r, c]
        ax.imshow(pil_images[idx])

        # Upsample Stage-3 activation energy to 128x128 and overlay subtle heatmap
        heat = s3_cpu[idx].abs().mean(dim=0, keepdim=True).unsqueeze(0)
        heat_up = (
            F.interpolate(heat, size=(image_size, image_size), mode="bilinear", align_corners=False)
            .squeeze()
            .numpy()
        )
        ax.imshow(heat_up, cmap="jet", alpha=0.32)
        ax.set_title(f"#{idx + 1} {breed_labels[idx][:12]}", fontsize=7.5)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2_path = out_dir / "backbone_50_images_grid.png"
    plt.savefig(fig2_path)
    plt.close(fig2)

    # -------------------------------------------------------------------------
    # Figure 3: Stage-wise Activation Distributions & Cosine Similarity Matrix
    # -------------------------------------------------------------------------
    fig3, (ax_bar, ax_sim) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    stages_short = ["s1 (1/2)", "s2 (1/4)", "s3 (1/8)", "s4 (1/16)", "s5 (1/32)"]
    means = [s["mean"] for s in summary_stats]
    stds = [s["std"] for s in summary_stats]
    l2s = [s["mean_channel_l2"] for s in summary_stats]

    x_pos = range(len(stages_short))
    bars = ax_bar.bar(x_pos, l2s, color=["#3b82f6", "#6366f1", "#8b5cf6", "#ec4899", "#f43f5e"], width=0.55)
    ax_bar.set_xticks(list(x_pos))
    ax_bar.set_xticklabels(stages_short, fontsize=10)
    ax_bar.set_ylabel("Mean Channel L2 Norm", fontsize=11)
    ax_bar.set_title("Feature Vector L2 Norm Across Backbone Stages (50 Images)", fontsize=11, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, m, s in zip(bars, means, stds):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"μ={m:.2f}\nσ={s:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    im = ax_sim.imshow(sim_matrix.numpy(), cmap="viridis", vmin=0.3, vmax=1.0)
    ax_sim.set_title(
        f"Stage-5 Feature Cosine Similarity (50 Images, 10 Breeds)\n"
        f"Intra-Breed Avg: {avg_intra:.3f} vs Inter-Breed Avg: {avg_inter:.3f}",
        fontsize=11,
        fontweight="bold",
    )
    ax_sim.set_xlabel("Image Index (Grouped 5 per Breed)", fontsize=10)
    ax_sim.set_ylabel("Image Index (Grouped 5 per Breed)", fontsize=10)
    plt.colorbar(im, ax=ax_sim, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig3_path = out_dir / "backbone_stage_statistics.png"
    plt.savefig(fig3_path)
    plt.close(fig3)

    results_json = {
        "weights_status": weights_status,
        "device": str(device),
        "num_images": 50,
        "image_size": image_size,
        "stages": summary_stats,
        "intra_breed_cosine_sim": round(avg_intra, 4),
        "inter_breed_cosine_sim": round(avg_inter, 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(results_json, indent=2))
    print(f"\nSaved visual figures and summary.json to {out_dir}")


if __name__ == "__main__":
    main()

