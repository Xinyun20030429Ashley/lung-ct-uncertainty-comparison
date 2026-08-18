#!/bin/bash
#SBATCH --job-name=ct_corrupt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --array=42-46%4
#SBATCH --output=Code/slurm_outputs/%x_%A_%a.log
#SBATCH --time=08:00:00
#SBATCH --mail-type=FAIL

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
CONDA_ENV="${CONDA_ENV:-torch270}"
SEED="${SLURM_ARRAY_TASK_ID:-${1:-}}"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "No valid seed was selected; use sbatch or pass one seed for a local shell run" >&2
  exit 2
fi
DATA_DIR="data/clean_splits/seed_${SEED}"
DET_CHECKPOINT="results/clean_repeated/seed_${SEED}/baseline/best.pt"
MC_CHECKPOINT="results/clean_repeated/seed_${SEED}/mc_dropout/best.pt"
OUTPUT_DIR="results/clean_corruptions/seed_${SEED}"
COMPLETION_MARKER="${OUTPUT_DIR}/.complete_six_method_ts"

for required_path in \
  "$DATA_DIR" \
  "results/clean_repeated/seed_${SEED}/.paired_complete" \
  "$DET_CHECKPOINT" \
  "$MC_CHECKPOINT"; do
  if [[ ! -e "$required_path" ]]; then
    echo "Required input does not exist: $required_path" >&2
    exit 1
  fi
done

if [[ -f "$COMPLETION_MARKER" ]]; then
  echo "Six-method corruption evaluation for seed ${SEED} is already complete; skipping"
  exit 0
fi

if [[ -z "${CONDA_EXE:-}" ]]; then
  echo "CONDA_EXE is not set; load Conda before launching this evaluation" >&2
  exit 2
fi
eval "$("${CONDA_EXE}" shell.bash hook)"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

conda run --no-capture-output -n "$CONDA_ENV" \
  python -u Code/evaluate_corruptions.py \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --det-checkpoint "$DET_CHECKPOINT" \
  --mc-checkpoint "$MC_CHECKPOINT" \
  --batch-size 16 \
  --num-workers 4 \
  --mc-passes 50 \
  --n-bins 15 \
  --seed "$SEED" \
  --device cuda \
  --risk-coverage \
  --no-save-predictions

for required_output in \
  "${OUTPUT_DIR}/config.json" \
  "${OUTPUT_DIR}/temperature_scaling.json" \
  "${OUTPUT_DIR}/corruption_summary.csv" \
  "${OUTPUT_DIR}/corruption_summary.json"; do
  if [[ ! -s "$required_output" ]]; then
    echo "Evaluation finished without required output: $required_output" >&2
    exit 2
  fi
done

python - "$OUTPUT_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
expected_methods = {
    "deterministic",
    "temperature_scaled",
    "mc_dropout_single",
    "mc_dropout_single_ts",
    "mc_dropout",
    "mc_dropout_ts",
}
with (output_dir / "corruption_summary.csv").open(newline="", encoding="utf-8") as handle:
    methods = {row["method"] for row in csv.DictReader(handle)}
if methods != expected_methods:
    raise SystemExit(
        f"Unexpected method schema: expected {sorted(expected_methods)}, got {sorted(methods)}"
    )
with (output_dir / "temperature_scaling.json").open(encoding="utf-8") as handle:
    temperature_report = json.load(handle)
expected_temperatures = {
    "temperature_scaled",
    "mc_dropout_single_ts",
    "mc_dropout_ts",
}
temperatures = set(temperature_report.get("temperatures", {}))
if temperatures != expected_temperatures:
    raise SystemExit(
        "Unexpected temperature schema: "
        f"expected {sorted(expected_temperatures)}, got {sorted(temperatures)}"
    )
PY

touch "$COMPLETION_MARKER"

# After all five array tasks finish:
# python Code/summarize_corruptions.py
