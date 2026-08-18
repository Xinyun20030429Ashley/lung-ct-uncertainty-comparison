#!/bin/bash
#SBATCH --job-name=ct_ablation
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
PY=(conda run --no-capture-output -n "$CONDA_ENV" python -u)
COMMON=(
  --data-dir ChestCT-Scan
  --weights imagenet
  --preprocess torch
  --image-size 350
  --epochs 20
  --batch-size 16
  --weight-decay 1e-4
  --patience 4
  --target-auto-accuracy 0.90
  --num-workers 4
  --device cuda
)

run_exp() {
  local name="$1"
  shift
  echo "===== RUN ${name} ====="
  "${PY[@]}" run_experiment.py "${COMMON[@]}" --output-dir "results/ablation/${name}" "$@"
}

run_exp "det_resnet50_paper" \
  --model resnet50 \
  --lr 1e-4 \
  --optimizer adam \
  --scheduler none \
  --augment none \
  --class-weights none \
  --label-smoothing 0.0 \
  --freeze-strategy paper \
  --mc-passes 1

run_exp "mc_dropout_p02_paper" \
  --model resnet50_mc_dropout \
  --dropout-p 0.2 \
  --lr 1e-4 \
  --optimizer adam \
  --scheduler none \
  --augment none \
  --class-weights none \
  --label-smoothing 0.0 \
  --freeze-strategy paper \
  --mc-passes 50

run_exp "mc_dropout_p01_paper" \
  --model resnet50_mc_dropout \
  --dropout-p 0.1 \
  --lr 1e-4 \
  --optimizer adam \
  --scheduler none \
  --augment none \
  --class-weights none \
  --label-smoothing 0.0 \
  --freeze-strategy paper \
  --mc-passes 50

run_exp "mc_dropout_p01_aug" \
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

run_exp "mc_dropout_p01_aug_weighted" \
  --model resnet50_mc_dropout \
  --dropout-p 0.1 \
  --lr 1e-4 \
  --optimizer adamw \
  --scheduler plateau \
  --augment light \
  --class-weights balanced \
  --label-smoothing 0.05 \
  --freeze-strategy paper \
  --mc-passes 50

run_exp "mc_dropout_p01_aug_weighted_all" \
  --model resnet50_mc_dropout \
  --dropout-p 0.1 \
  --lr 3e-5 \
  --optimizer adamw \
  --scheduler plateau \
  --augment light \
  --class-weights balanced \
  --label-smoothing 0.05 \
  --freeze-strategy all \
  --mc-passes 50

run_exp "det_resnet50_aug_weighted_all" \
  --model resnet50 \
  --lr 3e-5 \
  --optimizer adamw \
  --scheduler plateau \
  --augment light \
  --class-weights balanced \
  --label-smoothing 0.05 \
  --freeze-strategy all \
  --mc-passes 1

"${PY[@]}" analyze_results.py \
  --inputs results/mc_dropout_resnet50_gpu results/ablation \
  --output-dir results/ablation_report
