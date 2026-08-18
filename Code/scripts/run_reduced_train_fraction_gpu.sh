#!/bin/bash
#SBATCH --job-name=ct_train_fraction
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --array=0-19%4
#SBATCH --output=Code/slurm_outputs/%x_%A_%a.log
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=FAIL

# For each corrected outer split, train matched Baseline and MC-Dropout models
# on nested 80%, 60%, 50%, and 20% class-stratified training subsets. Validation
# and test partitions remain unchanged.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
CODE_DIR="${CODE_DIR:-${PROJECT_ROOT}/Code}"
CLEAN_DATA_ROOT="${CLEAN_DATA_ROOT:-${PROJECT_ROOT}/data/clean_splits}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/reduced_train_fraction}"
CONDA_ENV="${CONDA_ENV:-torch270}"

SPLIT_SPEC="${FRACTION_SPLIT_SEEDS:-42:43:44:45:46}"
SPLIT_SPEC="${SPLIT_SPEC//,/ }"
SPLIT_SPEC="${SPLIT_SPEC//:/ }"
read -r -a SPLIT_SEEDS <<< "${SPLIT_SPEC}"

FRACTION_SPEC="${TRAIN_FRACTIONS:-0.80:0.60:0.50:0.20}"
FRACTION_SPEC="${FRACTION_SPEC//,/ }"
FRACTION_SPEC="${FRACTION_SPEC//:/ }"
read -r -a FRACTIONS <<< "${FRACTION_SPEC}"

if (( ${#SPLIT_SEEDS[@]} == 0 || ${#FRACTIONS[@]} == 0 )); then
  echo "Split-seed and fraction lists must be non-empty" >&2
  exit 2
fi

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  combination_count=$(( ${#SPLIT_SEEDS[@]} * ${#FRACTIONS[@]} ))
  if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= combination_count )); then
    echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} is outside ${combination_count} combinations" >&2
    exit 2
  fi
  split_index=$(( SLURM_ARRAY_TASK_ID / ${#FRACTIONS[@]} ))
  fraction_index=$(( SLURM_ARRAY_TASK_ID % ${#FRACTIONS[@]} ))
  SPLIT_SEED="${SPLIT_SEEDS[$split_index]}"
  TRAIN_FRACTION="${FRACTIONS[$fraction_index]}"
else
  SPLIT_SEED="${1:-}"
  TRAIN_FRACTION="${2:-}"
  if [[ -z "${SPLIT_SEED}" || -z "${TRAIN_FRACTION}" ]]; then
    echo "Outside SLURM, pass <split-seed> <train-fraction>" >&2
    exit 2
  fi
fi

if [[ ! "${SPLIT_SEED}" =~ ^[0-9]+$ ]]; then
  echo "Split seed must be a non-negative integer" >&2
  exit 2
fi
python - "${TRAIN_FRACTION}" <<'PY'
import sys
value = float(sys.argv[1])
if not 0.0 < value < 1.0:
    raise SystemExit("Training fraction must lie strictly between 0 and 1")
PY

DATA_DIR="${CLEAN_DATA_ROOT}/seed_${SPLIT_SEED}"
for split in train valid test; do
  if [[ ! -d "${DATA_DIR}/${split}" ]]; then
    echo "Missing clean split directory: ${DATA_DIR}/${split}" >&2
    exit 2
  fi
  if ! find -L "${DATA_DIR}/${split}" -type f -print -quit | grep -q .; then
    echo "Clean split contains no files: ${DATA_DIR}/${split}" >&2
    exit 2
  fi
done
SPLIT_MANIFEST="${DATA_DIR}/manifest.csv"
if [[ ! -s "${SPLIT_MANIFEST}" ]]; then
  echo "Missing clean-split manifest: ${SPLIT_MANIFEST}" >&2
  exit 2
fi
SPLIT_MANIFEST_HASH="$(sha256sum "${SPLIT_MANIFEST}" | cut -d' ' -f1)"

fraction_tag="$(python - "${TRAIN_FRACTION}" <<'PY'
import sys
print(f"f{round(float(sys.argv[1]) * 100):02d}")
PY
)"
FRACTION_DIR="${RESULTS_ROOT}/seed_${SPLIT_SEED}/${fraction_tag}"
SUBSET_SEED="${SUBSET_SEED:-${SPLIT_SEED}}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run passed: split=${SPLIT_SEED}; fraction=${TRAIN_FRACTION}; subset_seed=${SUBSET_SEED}; data=${DATA_DIR}; output=${FRACTION_DIR}"
  exit 0
fi

if [[ -z "${CONDA_EXE:-}" ]]; then
  echo "CONDA_EXE is not set; load Conda before launching this job" >&2
  exit 2
fi
eval "$("${CONDA_EXE}" shell.bash hook)"

mkdir -p "${FRACTION_DIR}" "${CODE_DIR}/slurm_outputs"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PY=(conda run --no-capture-output -n "${CONDA_ENV}" python -u)

# Match the corrected full-data recipe.
IMAGE_SIZE="${IMAGE_SIZE:-350}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
OPTIMIZER="${OPTIMIZER:-adamw}"
SCHEDULER="${SCHEDULER:-plateau}"
AUGMENT="${AUGMENT:-light}"
CLASS_WEIGHTS="${CLASS_WEIGHTS:-none}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.0}"
PATIENCE="${PATIENCE:-4}"
FREEZE_STRATEGY="${FREEZE_STRATEGY:-paper}"
NUM_WORKERS="${NUM_WORKERS:-4}"
N_BINS="${N_BINS:-15}"
DROPOUT_P="${DROPOUT_P:-0.1}"
MC_PASSES="${MC_PASSES:-50}"

COMMON=(
  --data-dir "${DATA_DIR}"
  --weights imagenet
  --cache-dir "${PROJECT_ROOT}/.cache/torch"
  --preprocess torch
  --image-size "${IMAGE_SIZE}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --lr "${LEARNING_RATE}"
  --weight-decay "${WEIGHT_DECAY}"
  --optimizer "${OPTIMIZER}"
  --scheduler "${SCHEDULER}"
  --augment "${AUGMENT}"
  --class-weights "${CLASS_WEIGHTS}"
  --label-smoothing "${LABEL_SMOOTHING}"
  --patience "${PATIENCE}"
  --freeze-strategy "${FREEZE_STRATEGY}"
  --num-workers "${NUM_WORKERS}"
  --n-bins "${N_BINS}"
  --target-auto-accuracy 0.90
  --train-fraction "${TRAIN_FRACTION}"
  --subset-seed "${SUBSET_SEED}"
  --seed "${SPLIT_SEED}"
  --deterministic
  --device cuda
)

run_one() {
  local method="$1"
  shift
  local output_dir="${FRACTION_DIR}/${method}"
  local complete_marker="${output_dir}/.complete"

  if [[ -f "${complete_marker}" ]]; then
    echo "Split ${SPLIT_SEED}, fraction ${TRAIN_FRACTION}, ${method} already complete; skipping"
    return 0
  fi
  if [[ -d "${output_dir}" ]] && [[ -n "$(find "${output_dir}" -mindepth 1 -print -quit)" ]]; then
    if [[ "${RESTART_INCOMPLETE:-0}" != "1" ]]; then
      echo "Incomplete output exists at ${output_dir}; set RESTART_INCOMPLETE=1 after inspection" >&2
      exit 3
    fi
    echo "Restarting incomplete output in place: ${output_dir}"
  fi

  mkdir -p "${output_dir}"
  echo "Starting split ${SPLIT_SEED}, fraction ${TRAIN_FRACTION}, ${method}"
  "${PY[@]}" "${CODE_DIR}/run_experiment.py" \
    "${COMMON[@]}" \
    --output-dir "${output_dir}" \
    "$@"

  required=(
    best.pt
    config.json
    dataset_counts.json
    history.csv
    summary.json
    test_deterministic_predictions.csv
    test_temperature_scaled_predictions.csv
  )
  if [[ "${method}" == "mc_dropout" ]]; then
    required+=(
      valid_mc_predictions.csv
      test_mc_predictions.csv
      test_mc_temperature_scaled_predictions.csv
    )
  fi
  for filename in "${required[@]}"; do
    if [[ ! -s "${output_dir}/${filename}" ]]; then
      echo "Missing required output: ${output_dir}/${filename}" >&2
      exit 4
    fi
  done
  touch "${complete_marker}"
}

printf '%s  %s\n' "${SPLIT_MANIFEST_HASH}" "${SPLIT_MANIFEST}" > "${FRACTION_DIR}/split_manifest.sha256"
run_one baseline \
  --model resnet50 \
  --dropout-p 0.0 \
  --mc-passes 1
run_one mc_dropout \
  --model resnet50_mc_dropout \
  --dropout-p "${DROPOUT_P}" \
  --mc-passes "${MC_PASSES}"

FINAL_MANIFEST_HASH="$(sha256sum "${SPLIT_MANIFEST}" | cut -d' ' -f1)"
if [[ "${FINAL_MANIFEST_HASH}" != "${SPLIT_MANIFEST_HASH}" ]]; then
  echo "Clean-split manifest changed during training; results are invalid" >&2
  exit 5
fi
touch "${FRACTION_DIR}/.paired_complete"
echo "Completed split ${SPLIT_SEED}, fraction ${TRAIN_FRACTION}"
