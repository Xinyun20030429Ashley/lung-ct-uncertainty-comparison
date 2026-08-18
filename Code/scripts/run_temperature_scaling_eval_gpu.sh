#!/bin/bash
#SBATCH --job-name=ct_ts_eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --output=Code/slurm_outputs/%x_%j.log
#SBATCH --time=02:00:00
#SBATCH --mail-type=FAIL

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/Code"

eval "$($CONDA_EXE shell.bash hook)"

CONDA_ENV="${CONDA_ENV:-torch270}"
PY=(conda run --no-capture-output -n "$CONDA_ENV" python -u)
COMMON=(
  --data-dir ChestCT-Scan
  --weights imagenet
  --preprocess torch
  --image-size 350
  --epochs 1
  --batch-size 16
  --weight-decay 1e-4
  --patience 1
  --target-auto-accuracy 0.90
  --num-workers 4
  --device cuda
  --skip-train
)

"${PY[@]}" run_experiment.py "${COMMON[@]}" \
  --output-dir results/temperature_scaling/det_resnet50_paper \
  --checkpoint results/ablation/det_resnet50_paper/best.pt \
  --model resnet50 \
  --lr 1e-4 \
  --optimizer adam \
  --scheduler none \
  --augment none \
  --class-weights none \
  --label-smoothing 0.0 \
  --freeze-strategy paper \
  --mc-passes 1

"${PY[@]}" run_experiment.py "${COMMON[@]}" \
  --output-dir results/temperature_scaling/mc_dropout_p01_aug \
  --checkpoint results/ablation/bayes_p01_aug/best.pt \
  --model resnet50_mc_dropout \
  --dropout-p 0.1 \
  --lr 1e-4 \
  --optimizer adamw \
  --scheduler plateau \
  --augment light \
  --class-weights none \
  --label-smoothing 0.0 \
  --freeze-strategy paper \
  --mc-passes 50
