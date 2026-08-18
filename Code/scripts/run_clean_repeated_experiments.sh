#!/bin/bash
#SBATCH --job-name=ct_clean_paired
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --array=0-4%4
#SBATCH --output=Code/slurm_outputs/%x_%A_%a.log
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=FAIL

# Run one paired seed per SLURM array task.  The deterministic and MC-Dropout
# models deliberately share every training setting below; only the model's
# dropout layers and its inference-time MC sampling differ.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
CODE_DIR="${CODE_DIR:-${PROJECT_ROOT}/Code}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/clean_repeated}"
CLEAN_DATA_ROOT="${CLEAN_DATA_ROOT:-${PROJECT_ROOT}/data/clean_splits}"
SPLIT_TEMPLATE="${SPLIT_TEMPLATE:-${CLEAN_DATA_ROOT}/seed_{seed}}"
CONDA_ENV="${CONDA_ENV:-torch270}"

# A colon-separated value is easiest to pass through `sbatch --export`.
# Commas and whitespace are accepted for interactive/local invocation too.
SEED_SPEC="${PAIRED_SEEDS:-42:43:44:45:46}"
SEED_SPEC="${SEED_SPEC//,/ }"
SEED_SPEC="${SEED_SPEC//:/ }"
read -r -a SEEDS <<< "${SEED_SPEC}"

if [[ ${#SEEDS[@]} -eq 0 ]]; then
  echo "PAIRED_SEEDS did not contain any seeds" >&2
  exit 2
fi

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#SEEDS[@]} )); then
    echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} is outside the seed list (n=${#SEEDS[@]})" >&2
    exit 2
  fi
  SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
else
  SEED="${1:-}"
  if [[ -z "${SEED}" ]]; then
    echo "Outside SLURM, pass exactly one seed: bash $0 <seed>" >&2
    exit 2
  fi
fi

if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer, got: ${SEED}" >&2
  exit 2
fi

DATA_DIR="${SPLIT_TEMPLATE//\{seed\}/${SEED}}"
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

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run passed for paired seed ${SEED}; data=${DATA_DIR}; results=${RESULTS_ROOT}/seed_${SEED}"
  exit 0
fi

if [[ -z "${CONDA_EXE:-}" ]]; then
  echo "CONDA_EXE is not set; load Conda before launching this job" >&2
  exit 2
fi
eval "$("${CONDA_EXE}" shell.bash hook)"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PY=(conda run --no-capture-output -n "${CONDA_ENV}" python -u)

# Matched recipe. Environment variables permit a planned sensitivity run, but
# a single array invocation always applies the same values to both models.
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
  --seed "${SEED}"
  --deterministic
  --device cuda
)

run_one() {
  local method="$1"
  local output_dir="$2"
  shift 2
  local complete_marker="${output_dir}/.complete"

  if [[ -f "${complete_marker}" ]]; then
    echo "Seed ${SEED}: ${method} is already complete; skipping"
    return 0
  fi

  if [[ -d "${output_dir}" ]] && [[ -n "$(find "${output_dir}" -mindepth 1 -print -quit)" ]]; then
    if [[ "${RESTART_INCOMPLETE:-0}" != "1" ]]; then
      echo "Incomplete output exists at ${output_dir}. Move it aside or resubmit with RESTART_INCOMPLETE=1." >&2
      exit 3
    fi
    echo "Seed ${SEED}: restarting incomplete ${method} output in place"
  fi

  mkdir -p "${output_dir}"
  echo "Seed ${SEED}: starting ${method}"
  "${PY[@]}" "${CODE_DIR}/run_experiment.py" \
    "${COMMON[@]}" \
    --output-dir "${output_dir}" \
    "$@"

  local required=(
    config.json
    dataset_counts.json
    summary.json
    test_deterministic_metrics.json
    test_deterministic_predictions.csv
    test_temperature_scaled_metrics.json
    test_temperature_scaled_predictions.csv
  )
  if [[ "${method}" == "mc_dropout" ]]; then
    required+=(test_mc_metrics.json test_mc_predictions.csv)
  fi
  local filename
  for filename in "${required[@]}"; do
    if [[ ! -s "${output_dir}/${filename}" ]]; then
      echo "${method} finished without required output: ${output_dir}/${filename}" >&2
      exit 4
    fi
  done
  touch "${complete_marker}"
  echo "Seed ${SEED}: completed ${method}"
}

SEED_OUTPUT="${RESULTS_ROOT}/seed_${SEED}"
mkdir -p "${SEED_OUTPUT}"
printf '%s  %s\n' "${SPLIT_MANIFEST_HASH}" "${SPLIT_MANIFEST}" > "${SEED_OUTPUT}/split_manifest.sha256"
run_one baseline "${SEED_OUTPUT}/baseline" \
  --model resnet50 \
  --dropout-p 0.0 \
  --mc-passes 1

run_one mc_dropout "${SEED_OUTPUT}/mc_dropout" \
  --model resnet50_mc_dropout \
  --dropout-p "${DROPOUT_P}" \
  --mc-passes "${MC_PASSES}"

FINAL_MANIFEST_HASH="$(sha256sum "${SPLIT_MANIFEST}" | cut -d' ' -f1)"
if [[ "${FINAL_MANIFEST_HASH}" != "${SPLIT_MANIFEST_HASH}" ]]; then
  echo "Clean-split manifest changed during paired seed ${SEED}; results are invalid" >&2
  exit 5
fi
touch "${SEED_OUTPUT}/.paired_complete"
echo "Seed ${SEED}: paired experiment complete"
