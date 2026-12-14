#!/usr/bin/env python3
"""Interactive CLI for generating breed-specific grayscale dog images.

Loads any of the 10 fine-tuned breed-specific DDPM checkpoints and generates
128x128 grayscale dog grids using standard 1,000-step DDPM sampling. Works
100% offline in any terminal (including headless compute clusters).

Usage:
    # Interactive numbered breed menu
    python3 ddpm/breed_generator_app.py --models-dir ./outputs/breed_models

    # Non-interactive one-shot generation
    python3 ddpm/breed_generator_app.py --models-dir ./outputs/breed_models \\
        --breed samoyed --num-images 4 --seed 42
"""

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms, utils as tv_utils

from evaluate_10_breeds_vgg import BREED_SPECS, find_breed_checkpoint
from finetune_10_breeds import BackboneDiffusionUNet, DDPMScheduler, load_base_weights


class BreedGeneratorEngine:
    """Manages breed checkpoint lookup, lazy model caching, and 1,000-step DDPM sampling."""

    def __init__(
        self,
        models_dir: Path,
        backbone: str = "resnet34",
        image_size: int = 128,
        timesteps: int = 1000,
        schedule: str = "cosine",
    ) -> None:
        """Scan ``models_dir`` for breed checkpoints and initialize the DDPM sampler.

        Args:
            models_dir: Directory containing fine-tuned per-breed checkpoints.
            backbone: ResNet backbone name matching the checkpoints.
            image_size: Square output resolution (default 128).
            timesteps: Number of reverse DDPM sampling steps (default 1000).
            schedule: Noise schedule type (``'cosine'`` or ``'linear'``).
        """
        self.models_dir = Path(models_dir)
        self.backbone = backbone
        self.image_size = image_size
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.scheduler = DDPMScheduler(num_timesteps=timesteps, schedule_type=schedule).to(self.device)
        self._loaded_synset: Optional[str] = None
        self._model: Optional[BackboneDiffusionUNet] = None

        self.breeds_map: Dict[str, Tuple[str, str, Optional[Path]]] = {}
        for synset, slug, display_name, _ in BREED_SPECS:
            ckpt = find_breed_checkpoint(self.models_dir, synset, slug)
            self.breeds_map[synset] = (slug, display_name, ckpt)

    def list_breeds(self) -> List[Dict[str, object]]:
        """Return metadata and checkpoint availability for all 10 ImageWoof breeds.

        Returns:
            List of dicts with keys ``synset``, ``slug``, ``name``,
            ``available``, and ``checkpoint``.
        """
        return [
            {
                "synset": synset,
                "slug": slug,
                "name": display_name,
                "available": ckpt is not None,
                "checkpoint": str(ckpt) if ckpt else None,
            }
            for synset, slug, display_name, _ in BREED_SPECS
            for ckpt in [self.breeds_map[synset][2]]
        ]

    def resolve_synset(self, query: str) -> str:
        """Resolve a synset ID, breed slug, or display name to its canonical synset ID.

        Args:
            query: Synset ID (e.g., ``'n02111889'``), slug (``'samoyed'``), or
                case-insensitive breed name (``'Samoyed'``).

        Returns:
            Canonical ImageNet synset ID string.

        Raises:
            ValueError: If ``query`` does not match any of the 10 ImageWoof breeds.
        """
        q = query.strip().lower()
        for synset, slug, display_name, _ in BREED_SPECS:
            if q in (synset.lower(), slug.lower(), display_name.lower()):
                return synset
        valid = ", ".join(slug for _, slug, _, _ in BREED_SPECS)
        raise ValueError(f"Unknown breed '{query}'. Choose one of: {valid}")

    def _ensure_loaded(self, synset: str) -> BackboneDiffusionUNet:
        """Lazily load and cache the fine-tuned U-Net for ``synset``.

        Keeps only one breed model in GPU/RAM at a time so switching breeds
        stays lightweight.

        Args:
            synset: ImageNet synset ID of the requested breed.

        Returns:
            Loaded ``BackboneDiffusionUNet`` in ``eval()`` mode.

        Raises:
            ValueError: If ``synset`` is not a recognized ImageWoof breed.
            FileNotFoundError: If no trained checkpoint exists for ``synset``.
        """
        if synset not in self.breeds_map:
            raise ValueError(f"Unknown breed synset: {synset}")
        _, display_name, ckpt = self.breeds_map[synset]
        if ckpt is None:
            raise FileNotFoundError(
                f"No trained checkpoint found for {display_name} ({synset}) in {self.models_dir}"
            )

        if self._loaded_synset == synset and self._model is not None:
            return self._model

        model = BackboneDiffusionUNet(
            backbone_name=self.backbone,
            pretrained=False,
            in_channels=1,
            out_channels=1,
        ).to(self.device)
        load_base_weights(model, ckpt, self.device)
        model.eval()
        self._model = model
        self._loaded_synset = synset
        return model

    def generate_pil(
        self, synset: str, num_images: int = 4, seed: Optional[int] = None
    ) -> Tuple[Image.Image, str, str, float]:
        """Sample ``num_images`` grayscale dogs for ``synset`` and return a PIL grid image.

        Args:
            synset: ImageNet synset ID of the breed to generate.
            num_images: Number of images to sample (clamped to ``[1, 16]``).
            seed: Optional integer RNG seed for reproducible sampling.

        Returns:
            4-tuple ``(pil_img, slug, display_name, elapsed_seconds)``.
        """
        num_images = max(1, min(int(num_images), 16))
        t0 = time.time()
        model = self._ensure_loaded(synset)

        if seed is not None:
            torch.manual_seed(int(seed))
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))

        samples = self.scheduler.sample(
            model,
            shape=(num_images, 1, self.image_size, self.image_size),
            device=self.device,
        )
        nrow = int(math.ceil(math.sqrt(num_images)))
        grid = tv_utils.make_grid(samples.cpu(), nrow=nrow, padding=4, pad_value=1.0)
        pil_img = transforms.ToPILImage()(grid)
        elapsed = round(time.time() - t0, 2)
        slug, display_name, _ = self.breeds_map[synset]
        return pil_img, slug, display_name, elapsed


def run_cli_menu(engine: BreedGeneratorEngine, save_dir: Path) -> None:
    """Run an interactive numbered terminal menu for breed-specific generation.

    Prompts the user to select a breed (1-10), number of images, and optional
    random seed, then writes the generated PNG grid to ``save_dir``.

    Args:
        engine: Initialized ``BreedGeneratorEngine``.
        save_dir: Output directory where generated PNG grids are saved.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    breeds = engine.list_breeds()
    print(f"\n=== Grayscale Dog Breed Generator (CLI | device: {engine.device}) ===")

    while True:
        print("\nSelect a dog breed:")
        for idx, b in enumerate(breeds, start=1):
            status = "ready" if b["available"] else "weights not found"
            print(f"  {idx:2d}. {b['name']:22s} ({b['synset']}) [{status}]")
        print("   0. Quit")

        choice = input("\nEnter breed number (0-10): ").strip().lower()
        if choice in ("0", "q", "quit", "exit"):
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(breeds)):
            print("Invalid choice. Please enter a number from 0 to 10.")
            continue

        selected = breeds[int(choice) - 1]
        if not selected["available"]:
            print(f"Weights not found for {selected['name']} in {engine.models_dir}.")
            continue

        num_str = input("Number of images [1, 4, 9, 16] (default 4): ").strip()
        num_images = int(num_str) if num_str.isdigit() else 4
        seed_str = input("Random seed (press Enter for random): ").strip()
        seed = int(seed_str) if seed_str.lstrip("-").isdigit() else None

        print(f"Generating {num_images} {selected['name']} image(s)...")
        pil_img, slug, display_name, elapsed = engine.generate_pil(
            str(selected["synset"]), num_images=num_images, seed=seed
        )
        out_path = save_dir / f"{slug}_{num_images}imgs_{int(time.time())}.png"
        pil_img.save(out_path)
        print(f"Saved {display_name} grid -> {out_path} ({elapsed}s)")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for interactive or one-shot breed generation.

    Returns:
        ``argparse.Namespace`` with checkpoint folder, output folder, optional
        one-shot breed/count/seed flags, and DDPM model settings.
    """
    ap = argparse.ArgumentParser(description="CLI tool for breed-specific DDPM dog generation.")
    ap.add_argument(
        "--models-dir",
        type=str,
        default="./outputs/breed_models",
        help="Directory containing trained per-breed checkpoints",
    )
    ap.add_argument(
        "--save-dir",
        type=str,
        default="./outputs/generated_cli",
        help="Output folder for saved PNG grids",
    )
    ap.add_argument(
        "--breed",
        type=str,
        default=None,
        help="Optional breed slug or synset for one-shot generation (skips interactive menu)",
    )
    ap.add_argument("--num-images", type=int, default=4, help="Images to generate in one-shot mode (1-16)")
    ap.add_argument("--seed", type=int, default=None, help="Optional random seed in one-shot mode")
    ap.add_argument("--backbone", type=str, default="resnet34", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "linear"])
    return ap.parse_args()


def main() -> None:
    """Instantiate ``BreedGeneratorEngine`` and run one-shot or interactive CLI generation."""
    args = parse_args()
    engine = BreedGeneratorEngine(
        models_dir=Path(args.models_dir),
        backbone=args.backbone,
        image_size=args.image_size,
        timesteps=args.timesteps,
        schedule=args.schedule,
    )
    save_dir = Path(args.save_dir)

    if args.breed:
        save_dir.mkdir(parents=True, exist_ok=True)
        synset = engine.resolve_synset(args.breed)
        pil_img, slug, display_name, elapsed = engine.generate_pil(
            synset, num_images=args.num_images, seed=args.seed
        )
        out_path = save_dir / f"{slug}_{args.num_images}imgs_{int(time.time())}.png"
        pil_img.save(out_path)
        print(f"Saved {display_name} grid -> {out_path} ({elapsed}s)")
    else:
        run_cli_menu(engine, save_dir=save_dir)


if __name__ == "__main__":
    main()
