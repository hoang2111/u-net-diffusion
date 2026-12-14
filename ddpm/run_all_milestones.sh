#!/usr/bin/env bash
# ==============================================================================
# CSC 262 DDPM Full Replication Pipeline
#
# Runs all 4 milestones sequentially from the project root (one directory above
# ddpm/) using the bundled offline packages (ddpm/packages/) and cached weights
# (ddpm/torch_cache/).
#
# Prerequisites on an offline cluster:
#   - ./ddpm/                    (this folder, including packages/ & torch_cache/)
#   - ./data/dogs/               (ImageWoof train/ & val/, 12,954 images)
#   - ./data/golden_64/          (Optional: ImageWoof + Images.cv Golden Retrievers,
#                                 2,388 images; falls back to combined_dogs/train/n02099601)
#   - ./data/combined_dogs/      (Curated M4 train/ & val/, 19,835 images)
#   - ./vgg19_bn-c79401a0.pth    (Pretrained VGG19-BN weights for M4 eval)
#
# Usage:
#   bash ddpm/run_all_milestones.sh
# ==============================================================================

set -euo pipefail

# Always run from the project root (parent of ddpm/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Configure offline Python packages and local module imports
export PYTHONPATH="${PROJECT_ROOT}/ddpm:${PROJECT_ROOT}/ddpm/packages:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "======================================================================"
echo "CSC 262 DDPM Full Replication Pipeline"
echo "  Project root : ${PROJECT_ROOT}"
echo "  Python       : $(command -v "${PYTHON_BIN}")"
echo "  PYTHONPATH   : ${PYTHONPATH}"
echo "======================================================================"

# Verify required offline inputs exist before starting long GPU runs
for req in "data/dogs/train" "data/dogs/val" "data/combined_dogs/train" "data/combined_dogs/val" "vgg19_bn-c79401a0.pth"; do
  if [[ ! -e "${req}" ]]; then
    echo "ERROR: Missing required path '${req}' in ${PROJECT_ROOT}."
    echo "Upload data/dogs, data/combined_dogs, and vgg19_bn-c79401a0.pth before running."
    exit 1
  fi
done

# ------------------------------------------------------------------------------
# Milestone 1: ResNet-34 Visual Backbone Feasibility (50 balanced dogs)
# ------------------------------------------------------------------------------
echo ""
echo "[Milestone 1] Running 50-image ResNet-34 backbone evaluation..."
"${PYTHON_BIN}" ddpm/run_backbone_eval.py

# ------------------------------------------------------------------------------
# Milestone 2: Small-Scale Convergence (64x64 Overfit + Single Breed)
# ------------------------------------------------------------------------------
echo ""
echo "[Milestone 2.1] Running 50-image 64x64 overfit sanity check..."
"${PYTHON_BIN}" ddpm/train_ddpm.py \
  --data-dir ./data/dogs \
  --output-dir ./outputs/overfit_50 \
  --max-images 50 \
  --image-size 64 \
  --batch-size 16 \
  --epochs 200 \
  --lr 2e-4 \
  --schedule cosine \
  --no-min-snr

echo ""
echo "[Milestone 2.2] Running 64x64 Golden Retriever baseline (ImageWoof only, 150 ep)..."
"${PYTHON_BIN}" ddpm/train_ddpm.py \
  --data-dir ./data/dogs/train/n02099601 \
  --output-dir ./outputs/golden_64_baseline \
  --image-size 64 \
  --batch-size 32 \
  --epochs 150 \
  --lr 2e-4 \
  --schedule cosine \
  --no-min-snr

GOLDEN_CV_DIR="${GOLDEN_CV_DIR:-./data/golden_64}"
if [[ ! -d "${GOLDEN_CV_DIR}" ]] && [[ -d "./ddpm/GoldenRetrieversExtra" ]]; then
  echo ""
  echo "[Milestone 2.3 Prep] Building ${GOLDEN_CV_DIR} from ddpm/GoldenRetrieversExtra + ImageWoof..."
  "${PYTHON_BIN}" ddpm/download_golden_cv.py --src-dir ./ddpm/GoldenRetrieversExtra --output-dir "${GOLDEN_CV_DIR}"
fi
if [[ ! -d "${GOLDEN_CV_DIR}" ]]; then
  echo "  Note: '${GOLDEN_CV_DIR}' not found; using ./data/combined_dogs/train/n02099601 instead."
  GOLDEN_CV_DIR="./data/combined_dogs/train/n02099601"
fi

echo ""
echo "[Milestone 2.3] Running 64x64 Golden Retriever expanded run (${GOLDEN_CV_DIR}, 200 ep)..."
"${PYTHON_BIN}" ddpm/train_ddpm.py \
  --data-dir "${GOLDEN_CV_DIR}" \
  --output-dir ./outputs/golden_64_expanded \
  --image-size 64 \
  --batch-size 32 \
  --epochs 200 \
  --lr 2e-4 \
  --schedule cosine \
  --no-min-snr

# ------------------------------------------------------------------------------
# Milestone 3: 128x128 Controlled Ablations (200 epochs each) & Benchmarking
# ------------------------------------------------------------------------------
echo ""
echo "[Milestone 3.1] Training Baseline (Pretrained ResNet-34 + Cosine)..."
"${PYTHON_BIN}" ddpm/train_ddpm.py \
  --data-dir ./data/dogs \
  --output-dir ./outputs/baseline \
  --epochs 200 --batch-size 32 --lr 2e-4 \
  --schedule cosine --pretrained --no-min-snr

echo ""
echo "[Milestone 3.2] Training Linear Schedule Ablation (Pretrained + Linear)..."
"${PYTHON_BIN}" ddpm/train_ddpm.py \
  --data-dir ./data/dogs \
  --output-dir ./outputs/linear \
  --epochs 200 --batch-size 32 --lr 2e-4 \
  --schedule linear --pretrained --no-min-snr

echo ""
echo "[Milestone 3.3] Training Random Encoder Ablation (Random + Cosine)..."
"${PYTHON_BIN}" ddpm/train_ddpm.py \
  --data-dir ./data/dogs \
  --output-dir ./outputs/random \
  --epochs 200 --batch-size 32 --lr 2e-4 \
  --schedule cosine --no-min-snr

echo ""
echo "[Milestone 3.4] Training Best Model: Min-SNR (Random + Cosine + gamma=5.0)..."
"${PYTHON_BIN}" ddpm/train_ddpm.py \
  --data-dir ./data/dogs \
  --output-dir ./outputs/min_snr \
  --epochs 200 --batch-size 32 --lr 2e-4 \
  --schedule cosine --use-min-snr --snr-clamp 5.0

echo ""
echo "[Milestone 3.5] Evaluating all 4 Milestone 3 models (Val Buckets + FID + Memorization)..."
"${PYTHON_BIN}" ddpm/evaluate_ddpm.py \
  --checkpoint ./outputs/baseline/checkpoints/ckpt_epoch_0200.pt \
  --output-dir ./outputs/baseline --data-dir ./data/dogs \
  --schedule cosine --eval-val-buckets --eval-fid

"${PYTHON_BIN}" ddpm/evaluate_ddpm.py \
  --checkpoint ./outputs/linear/checkpoints/ckpt_epoch_0200.pt \
  --output-dir ./outputs/linear --data-dir ./data/dogs \
  --schedule linear --eval-val-buckets --eval-fid

"${PYTHON_BIN}" ddpm/evaluate_ddpm.py \
  --checkpoint ./outputs/random/checkpoints/ckpt_epoch_0200.pt \
  --output-dir ./outputs/random --data-dir ./data/dogs \
  --schedule cosine --eval-val-buckets --eval-fid

"${PYTHON_BIN}" ddpm/evaluate_ddpm.py \
  --checkpoint ./outputs/min_snr/checkpoints/ckpt_epoch_0200.pt \
  --output-dir ./outputs/min_snr --data-dir ./data/dogs \
  --schedule cosine --eval-val-buckets --eval-fid

# ------------------------------------------------------------------------------
# Milestone 4: 10 Breed-Specific Models (100 ep each) & VGG19-BN Evaluation
# ------------------------------------------------------------------------------
echo ""
echo "[Milestone 4.1] Fine-tuning 10 breed-specific models from Min-SNR base..."
"${PYTHON_BIN}" ddpm/finetune_10_breeds.py \
  --base-ckpt ./outputs/min_snr/checkpoints/ckpt_epoch_0200.pt \
  --data-dir ./data/combined_dogs \
  --output-dir ./outputs/breed_models \
  --epochs 100 --lr 5e-5 --batch-size 32

echo ""
echo "[Milestone 4.2] Generating 1,000 images/breed (10,000 total) & scoring with VGG19-BN..."
"${PYTHON_BIN}" ddpm/evaluate_10_breeds_vgg.py \
  --models-dir ./outputs/breed_models \
  --vgg-weights ./vgg19_bn-c79401a0.pth \
  --output-dir ./outputs/vgg_eval \
  --num-images 1000 --batch-size 64

echo ""
echo "[Milestone 4.3] Generating sample verification grid via CLI generator (Samoyed)..."
"${PYTHON_BIN}" ddpm/breed_generator_app.py \
  --models-dir ./outputs/breed_models \
  --save-dir ./outputs/generated_cli \
  --breed samoyed --num-images 4 --seed 42

echo ""
echo "======================================================================"
echo "ALL 4 MILESTONES COMPLETED SUCCESSFULLY!"
echo "  M1 outputs : ./outputs/backbone_results/"
echo "  M2 outputs : ./outputs/overfit_50/, ./outputs/golden_64_baseline/, ./outputs/golden_64_expanded/"
echo "  M3 outputs : ./outputs/{baseline,linear,random,min_snr}/metrics/"
echo "  M4 models  : ./outputs/breed_models/finetune_summary.json"
echo "  M4 VGG19   : ./outputs/vgg_eval/vgg_eval_summary.json"
echo "  CLI demo   : python3 ddpm/breed_generator_app.py --models-dir ./outputs/breed_models"
echo "======================================================================"
