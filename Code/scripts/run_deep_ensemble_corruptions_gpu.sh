#!/bin/bash
#SBATCH --job-name=ct_de_corrupt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --array=0-4%4
#SBATCH --output=Code/slurm_outputs/%x_%A_%a.log
#SBATCH --time=02:00:00
#SBATCH --mail-type=FAIL

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONDA_ENV="${CONDA_ENV:-torch270}"
SEEDS=(42 43 44 45 46)
index="${SLURM_ARRAY_TASK_ID:-${1:-0}}"
if (( index < 0 || index >= ${#SEEDS[@]} )); then
  echo "Invalid array index: ${index}" >&2
  exit 2
fi
seed="${SEEDS[$index]}"
cd "$PROJECT_ROOT"
mkdir -p Code/slurm_outputs

if [[ -z "${CONDA_EXE:-}" ]]; then
  echo "CONDA_EXE is not set; load Conda before submission" >&2
  exit 2
fi
eval "$("${CONDA_EXE}" shell.bash hook)"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

run_dirs=()
for member_seed in 101 102 103 104 105; do
  run_dir="results/deep_ensemble/split_seed_${seed}/member_seed_${member_seed}"
  test -s "${run_dir}/best.pt"
  test -s "${run_dir}/valid_deterministic_predictions.csv"
  run_dirs+=("${run_dir}")
done

data_dir="data/clean_splits/seed_${seed}"
output_dir="results/deep_ensemble_corruptions/seed_${seed}"
marker="${output_dir}/.complete"
if [[ -f "$marker" ]]; then
  echo "Deep Ensemble corruption evaluation for seed ${seed} is complete; skipping"
  exit 0
fi

conda run --no-capture-output -n "$CONDA_ENV" \
  python -u Code/evaluate_deep_ensemble_corruptions.py \
  --data-dir "$data_dir" \
  --run-dirs "${run_dirs[@]}" \
  --output-dir "$output_dir" \
  --weight-metric inverse_nll \
  --batch-size 16 \
  --num-workers 4 \
  --n-bins 15 \
  --seed "$seed" \
  --device cuda \
  --risk-coverage \
  --no-save-predictions

python - "$output_dir" "results/deep_ensemble/split_seed_${seed}/combined" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
clean_dir = Path(sys.argv[2])
with (output_dir / "corruption_summary.csv").open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
methods = {row["method"] for row in rows}
expected = {"unweighted_soft", "weighted_soft", "unweighted_hard", "weighted_hard"}
if methods != expected or len(rows) != 84:
    raise SystemExit(f"Expected 84 rows and {sorted(expected)}, got {len(rows)} and {sorted(methods)}")

clean = next(
    row for row in rows
    if row["corruption"] == "clean" and row["method"] == "weighted_soft"
)
with (clean_dir / "weighted_soft_metrics.json").open(encoding="utf-8") as handle:
    reference = json.load(handle)
for metric in ("accuracy", "macro_f1", "nll", "brier_score", "ece"):
    if not math.isclose(float(clean[metric]), float(reference[metric]), rel_tol=1e-5, abs_tol=1e-6):
        raise SystemExit(
            f"Clean weighted-soft mismatch for {metric}: {clean[metric]} versus {reference[metric]}"
        )
with (output_dir / "config.json").open(encoding="utf-8") as handle:
    config = json.load(handle)
if config.get("test_labels_used_for_weighting") is not False:
    raise SystemExit("Weighting leakage audit failed")
PY

touch "$marker"

# After all five tasks complete:
# python Code/summarize_deep_ensemble_corruptions.py
