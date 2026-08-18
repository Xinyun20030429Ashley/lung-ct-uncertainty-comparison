#!/bin/bash
#SBATCH --job-name=ct_inference_benchmark
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --array=0-4%4
#SBATCH --output=Code/slurm_outputs/%x_%A_%a.log
#SBATCH --time=01:00:00
#SBATCH --mail-type=FAIL

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
CONDA_ENV="${CONDA_ENV:-torch270}"
SEEDS=(42 43 44 45 46)
index="${SLURM_ARRAY_TASK_ID:-0}"
if (( index < 0 || index >= ${#SEEDS[@]} )); then
  echo "Invalid array task ${index}" >&2
  exit 2
fi
seed="${SEEDS[$index]}"

if [[ -z "${CONDA_EXE:-}" ]]; then
  echo "CONDA_EXE is not set" >&2
  exit 2
fi
eval "$("${CONDA_EXE}" shell.bash hook)"
mkdir -p "${PROJECT_ROOT}/Code/slurm_outputs"

ensemble=()
for member_seed in 101 102 103 104 105; do
  checkpoint="${PROJECT_ROOT}/results/deep_ensemble/split_seed_${seed}/member_seed_${member_seed}/best.pt"
  test -s "${checkpoint}"
  ensemble+=("${checkpoint}")
done

output_dir="${PROJECT_ROOT}/results/inference_benchmark/seed_${seed}"
mkdir -p "${output_dir}"
conda run --no-capture-output -n "${CONDA_ENV}" python -u \
  "${PROJECT_ROOT}/Code/benchmark_inference_methods.py" \
  --data-dir "${PROJECT_ROOT}/data/clean_splits/seed_${seed}" \
  --baseline-checkpoint "${PROJECT_ROOT}/results/clean_repeated/seed_${seed}/baseline/best.pt" \
  --mc-checkpoint "${PROJECT_ROOT}/results/clean_repeated/seed_${seed}/mc_dropout/best.pt" \
  --ensemble-checkpoints "${ensemble[@]}" \
  --output-dir "${output_dir}" \
  --batch-size 16 \
  --num-workers 4 \
  --mc-passes 50 \
  --repeats 3 \
  --seed "${seed}" \
  --device cuda

test -s "${output_dir}/summary.json"
touch "${output_dir}/.complete"
