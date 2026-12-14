# Grayscale Dog Image Generation via DDPM

From-scratch PyTorch implementation of Denoising Diffusion Probabilistic Models (DDPM) for generating 128x128 grayscale dog images across the 10 ImageWoof breeds, using a ResNet-34 GroupNorm encoder and a custom 5-stage U-Net decoder with additive sinusoidal timestep conditioning and per-step [-1, 1] clean-image clipping.

## Directory Contents

- `download_imagewoof.py`: Downloads and extracts ImageWoof (12,954 images) and provides `FlatImageDataset` and `BREED_NAMES`.
- `download_golden_cv.py`: Merges the bundled `ddpm/GoldenRetrieversExtra/` (1,439 Images.cv photos) with ImageWoof's 949 Golden Retrievers into `data/golden_64/` (2,388 images) for Milestone 2.
- `GoldenRetrieversExtra/`: Bundled Images.cv Golden Retriever images (1,439 photos) for offline Milestone 2 replication.
- `scrape_extra_dogs.py`: Scrapes additional breed-specific dog images (Bing Image Search and iNaturalist) outside ImageWoof.
- `filter_and_combine_dogs.py`: Deduplicates against ImageWoof (SHA-256 and 64-bit perceptual dHash), verifies breeds with pretrained ImageNet-1K ResNet-34, and builds the combined `data/combined_dogs/` split (19,835 images, 85/15 train/val).
- `diffusion_architecture.py`: Core U-Net (`BackboneDiffusionUNet`, `TorchvisionResNetEncoder`, `DecoderStage`, `MLPBlock2d`), `DDPMScheduler` (cosine/linear schedules with [-1, 1] clipping), and offline `torch_cache` setup.
- `run_backbone_eval.py`: Milestone 1 feasibility script that extracts and visualizes 5 multi-scale ResNet-34 feature maps on 50 dog images.
- `train_ddpm.py`: Trains the unconditional DDPM model (supports `--pretrained`, `--schedule cosine/linear`, `--use-min-snr`, `--max-images`, AMP, and checkpointing).
- `evaluate_ddpm.py`: Evaluates trained checkpoints (50-image backbone check `--eval-backbone`, timestep-bucketed validation MSE `--eval-val-buckets`, and FID + ResNet-34 nearest-neighbor memorization check `--eval-fid`).
- `finetune_10_breeds.py`: Milestone 4 script to fine-tune 10 separate breed-specific models (100 epochs each, auto-resumable) from a base checkpoint.
- `evaluate_10_breeds_vgg.py`: Milestone 4 evaluation script that generates 1,000 images per breed (1,000-step DDPM) and classifies them with pretrained `vgg19_bn-c79401a0.pth` against the 10% random baseline.
- `breed_generator_app.py`: Interactive terminal CLI (plus one-shot `--breed` mode) to generate breed-specific dog grids from the 10 trained checkpoints.
- `run_all_milestones.sh`: One-command offline master bash script that sets `PYTHONPATH`, builds `data/golden_64/` from `ddpm/GoldenRetrieversExtra/`, and replicates all 4 milestones sequentially.
- `torch_cache/`: Cached offline `torchvision` pretrained checkpoints (`resnet34-b627a593.pth` and `inception_v3_google-0cc3c7bd.pth`), auto-detected by `configure_local_torch_cache()`.
- `packages/`: Pre-installed offline Python dependencies for running on an air-gapped cluster via `PYTHONPATH=./ddpm/packages`.
- `requirements.txt`: Pip dependency list for standard online installation.

## Setup

Run all commands from the project root (one directory above `ddpm/`).

Standard online install:
```bash
pip install -r ddpm/requirements.txt
```

Offline cluster setup (no internet required):
- Cached weights in `ddpm/torch_cache/` are auto-detected by `configure_local_torch_cache()`.
- Add bundled packages to `PYTHONPATH`:
  ```bash
  export PYTHONPATH="$(pwd)/ddpm/packages:${PYTHONPATH}"
  ```
- Place pretrained VGG19-BN weights at `./vgg19_bn-c79401a0.pth` (or pass `--vgg-weights <path>`) for Milestone 4 evaluation.

## Running All Milestones

### One-Command Full Replication (Offline Cluster)
Make sure `./data/dogs/`, `./data/combined_dogs/`, and `./vgg19_bn-c79401a0.pth` are in the project root alongside `./ddpm/`, then run:
```bash
bash ddpm/run_all_milestones.sh
```
This script automatically configures `PYTHONPATH`, merges `ddpm/GoldenRetrieversExtra/` + ImageWoof into `./data/golden_64/` (2,388 images), and executes Milestones 1, 2, 3 (all 4 ablations + evaluations), and 4 (10 breed models + 10,000-image VGG19-BN evaluation + sample CLI grid) end-to-end.

Or run each milestone individually:

### Milestone 1: Dataset & Backbone Feasibility
```bash
python3 ddpm/download_imagewoof.py --data-dir ./data/dogs
python3 ddpm/run_backbone_eval.py
```

### Milestone 2: Small-Scale Convergence
```bash
# 1. 50-image overfit sanity check (64x64)
python3 ddpm/train_ddpm.py --data-dir ./data/dogs --output-dir ./outputs/overfit_50 \
  --max-images 50 --image-size 64 --batch-size 16 --epochs 200 --lr 2e-4 --schedule cosine --no-min-snr

# 2. 64x64 Golden Retriever baseline (ImageWoof only, 949 images, 150 epochs)
python3 ddpm/train_ddpm.py --data-dir ./data/dogs/train/n02099601 --output-dir ./outputs/golden_64_baseline \
  --image-size 64 --batch-size 32 --epochs 150 --lr 2e-4 --schedule cosine --no-min-snr

# 3. 64x64 Golden Retriever expanded run (ImageWoof + Images.cv combined, 2,388 images, 200 epochs)
python3 ddpm/download_golden_cv.py
python3 ddpm/train_ddpm.py --data-dir ./data/golden_64 --output-dir ./outputs/golden_64_expanded \
  --image-size 64 --batch-size 32 --epochs 200 --lr 2e-4 --schedule cosine --no-min-snr
```

### Milestone 3: Full 128x128 Training, Ablations & Evaluation
```bash
# Baseline (Pretrained ResNet-34 + Cosine)
python3 ddpm/train_ddpm.py --data-dir ./data/dogs --output-dir ./outputs/baseline \
  --epochs 200 --batch-size 32 --lr 2e-4 --schedule cosine --pretrained --no-min-snr

# Ablation 1: Linear Noise Schedule
python3 ddpm/train_ddpm.py --data-dir ./data/dogs --output-dir ./outputs/linear \
  --epochs 200 --batch-size 32 --lr 2e-4 --schedule linear --pretrained --no-min-snr

# Ablation 2: Randomly Initialized ResNet-34 Encoder
python3 ddpm/train_ddpm.py --data-dir ./data/dogs --output-dir ./outputs/random \
  --epochs 200 --batch-size 32 --lr 2e-4 --schedule cosine --no-min-snr

# Ablation 3: Min-SNR Loss Weighting
python3 ddpm/train_ddpm.py --data-dir ./data/dogs --output-dir ./outputs/min_snr \
  --epochs 200 --batch-size 32 --lr 2e-4 --schedule cosine --use-min-snr --snr-clamp 5.0

# Evaluate any checkpoint (Validation Buckets + FID + Memorization Check)
python3 ddpm/evaluate_ddpm.py \
  --checkpoint ./outputs/min_snr/checkpoints/ckpt_epoch_0200.pt \
  --data-dir ./data/dogs --schedule cosine --all
```


### Milestone 4: 10 Breed-Specific Models, VGGNet Evaluation & Interactive Demo
```bash
# 1. Scrape, verify, deduplicate, and split 19,835 images (85/15)
python3 ddpm/scrape_extra_dogs.py --target 1000
python3 ddpm/filter_and_combine_dogs.py

# 2. Fine-tune 10 separate breed models
python3 ddpm/finetune_10_breeds.py \
  --base-ckpt ./outputs/min_snr/checkpoints/ckpt_epoch_0200.pt \
  --data-dir ./data/combined_dogs \
  --output-dir ./outputs/breed_models \
  --epochs 100 --lr 5e-5 --batch-size 32

# 3. Evaluate all 10 breeds (1,000 generated images/breed via pretrained VGG19-BN)
python3 ddpm/evaluate_10_breeds_vgg.py \
  --models-dir ./outputs/breed_models \
  --vgg-weights ./vgg19_bn-c79401a0.pth \
  --output-dir ./outputs/vgg_eval \
  --eval-real-val ./data/combined_dogs/val \
  --num-images 1000 --batch-size 64

# 4. Interactive CLI Breed Generator (or pass --breed samoyed --num-images 4 for one-shot)
python3 ddpm/breed_generator_app.py --models-dir ./outputs/breed_models
```

## ImageWoof Synset Mapping

| Synset ID | Breed | ImageNet-1K Class ID |
| --- | --- | --- |
| n02086240 | Shih-Tzu | 155 |
| n02087394 | Rhodesian Ridgeback | 159 |
| n02088364 | Beagle | 162 |
| n02089973 | English Foxhound | 167 |
| n02093754 | Border Terrier | 182 |
| n02096294 | Australian Terrier | 193 |
| n02099601 | Golden Retriever | 207 |
| n02105641 | Old English Sheepdog | 229 |
| n02111889 | Samoyed | 258 |
| n02115641 | Dingo | 273 |
