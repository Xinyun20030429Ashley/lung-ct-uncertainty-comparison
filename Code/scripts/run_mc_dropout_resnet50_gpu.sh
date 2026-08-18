#!/bin/bash
#SBATCH --job-name=ct_mc_dropout_resnet50
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --output=Code/slurm_outputs/%x_%j.log
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=FAIL

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/Code"

eval "$($CONDA_EXE shell.bash hook)"

CONDA_ENV="${CONDA_ENV:-torch270}"

conda run --no-capture-output -n "$CONDA_ENV" python -u run_experiment.py \
  --data-dir ChestCT-Scan \
  --output-dir results/mc_dropout_resnet50_gpu \
  --model resnet50_mc_dropout \
  --weights imagenet \
  --preprocess torch \
  --image-size 350 \
  --epochs 20 \
  --batch-size 16 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --optimizer adam \
  --scheduler none \
  --augment none \
  --class-weights none \
  --label-smoothing 0.0 \
  --patience 3 \
  --dropout-p 0.2 \
  --mc-passes 50 \
  --target-auto-accuracy 0.90 \
  --freeze-strategy paper \
  --num-workers 4 \
  --device cuda
