#!/bin/bash
#SBATCH --job-name=ct_de_fraction
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --array=0-7%4
#SBATCH --output=Code/slurm_outputs/%x_%A_%a.log
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=FAIL

# Train one deterministic member for one corrected split/training fraction.
# The complete grid contains 5 splits x 4 fractions x 5 members = 100 tasks.
# Submit in slices of at most eight tasks if the cluster enforces that limit.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
CODE_DIR="${CODE_DIR:-${PROJECT_ROOT}/Code}"
CLEAN_DATA_ROOT="${CLEAN_DATA_ROOT:-${PROJECT_ROOT}/data/clean_splits}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/deep_ensemble_reduced_train_fraction}"
CONDA_ENV="${CONDA_ENV:-torch270}"

SPLIT_SEEDS=(42 43 44 45 46)
FRACTIONS=(0.80 0.60 0.50 0.20)
MEMBER_SEEDS=(101 102 103 104 105)
task_id="${SLURM_ARRAY_TASK_ID:-${1:-}}"
if [[ ! "$task_id" =~ ^[0-9]+$ ]] || (( task_id < 0 || task_id >= 100 )); then
  echo "Task id must be an integer from 0 to 99" >&2
  exit 2
fi

members_per_fraction=${#MEMBER_SEEDS[@]}
fractions_per_split=${#FRACTIONS[@]}
tasks_per_split=$(( members_per_fraction * fractions_per_split ))
split_index=$(( task_id / tasks_per_split ))
within_split=$(( task_id % tasks_per_split ))
fraction_index=$(( within_split / members_per_fraction ))
member_index=$(( within_split % members_per_fraction ))

split_seed="${SPLIT_SEEDS[$split_index]}"
train_fraction="${FRACTIONS[$fraction_index]}"
member_seed="${MEMBER_SEEDS[$member_index]}"
fraction_tag="$(python - "$train_fraction" <<'PY'
import sys
print(f"f{round(float(sys.argv[1]) * 100):02d}")
PY
)"

data_dir="${CLEAN_DATA_ROOT}/seed_${split_seed}"
manifest="${data_dir}/manifest.csv"
for split in train valid test; do
  test -d "${data_dir}/${split}"
  find -L "${data_dir}/${split}" -type f -print -quit | grep -q .
done
test -s "$manifest"
manifest_hash="$(sha256sum "$manifest" | cut -d' ' -f1)"

output_dir="${RESULTS_ROOT}/seed_${split_seed}/${fraction_tag}/member_seed_${member_seed}"
marker="${output_dir}/.complete"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run passed: task=${task_id}; split=${split_seed}; fraction=${train_fraction}; member=${member_seed}; output=${output_dir}"
  exit 0
fi
if [[ -f "$marker" ]]; then
  echo "Completed result already exists: ${output_dir}"
  exit 0
fi
if [[ -d "$output_dir" ]] && [[ -n "$(find "$output_dir" -mindepth 1 -print -quit)" ]]; then
  if [[ "${RESTART_INCOMPLETE:-0}" != "1" ]]; then
    echo "Incomplete output exists at ${output_dir}; inspect it and set RESTART_INCOMPLETE=1 to continue" >&2
    exit 3
  fi
fi
if [[ -z "${CONDA_EXE:-}" ]]; then
  echo "CONDA_EXE is not set; load Conda before submission" >&2
  exit 2
fi
eval "$("${CONDA_EXE}" shell.bash hook)"
mkdir -p "$output_dir" "${CODE_DIR}/slurm_outputs"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

printf '%s  %s\n' "$manifest_hash" "$manifest" > "${output_dir}/split_manifest.sha256"
conda run --no-capture-output -n "$CONDA_ENV" \
  python -u "${CODE_DIR}/run_experiment.py" \
  --data-dir "$data_dir" \
  --output-dir "$output_dir" \
  --model resnet50 \
  --weights imagenet \
  --cache-dir "${PROJECT_ROOT}/.cache/torch" \
  --preprocess torch \
  --image-size 350 \
  --epochs 20 \
  --batch-size 16 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --optimizer adamw \
  --scheduler plateau \
  --augment light \
  --class-weights none \
  --label-smoothing 0.0 \
  --patience 4 \
  --freeze-strategy paper \
  --num-workers 4 \
  --n-bins 15 \
  --target-auto-accuracy 0.90 \
  --train-fraction "$train_fraction" \
  --subset-seed "$split_seed" \
  --dropout-p 0.0 \
  --mc-passes 1 \
  --seed "$member_seed" \
  --deterministic \
  --device cuda

for filename in \
  best.pt \
  config.json \
  dataset_counts.json \
  history.csv \
  summary.json \
  valid_deterministic_predictions.csv \
  test_deterministic_predictions.csv; do
  test -s "${output_dir}/${filename}"
done
final_hash="$(sha256sum "$manifest" | cut -d' ' -f1)"
if [[ "$final_hash" != "$manifest_hash" ]]; then
  echo "Clean-split manifest changed during training" >&2
  exit 5
fi
python - "$output_dir" "$split_seed" "$member_seed" "$train_fraction" <<'PY'
import json
import math
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
split_seed = int(sys.argv[2])
member_seed = int(sys.argv[3])
fraction = float(sys.argv[4])
config = json.loads((output_dir / "config.json").read_text())
if int(config["seed"]) != member_seed:
    raise SystemExit("Saved training seed does not match the member seed")
if int(config["subset_seed"]) != split_seed:
    raise SystemExit("Subset seed must match the corrected outer split")
if not math.isclose(float(config["train_fraction"]), fraction):
    raise SystemExit("Saved training fraction does not match the task")
PY

touch "$marker"
echo "Completed task=${task_id}; split=${split_seed}; fraction=${train_fraction}; member=${member_seed}"

# Example submission slices:
# sbatch --array=0-7%4 Code/scripts/run_deep_ensemble_reduced_train_fraction_gpu.sh
# sbatch --array=8-15%4 Code/scripts/run_deep_ensemble_reduced_train_fraction_gpu.sh
# Continue in eight-task slices through 88-95, then submit 96-99.
