#!/bin/bash
#SBATCH --job-name=ct_deep_ensemble
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=16G
#SBATCH --partition=gpu4090
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --array=0-24%4
#SBATCH --output=Code/slurm_outputs/%x_%A_%a.log
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=FAIL

# Train five independently initialised deterministic ResNet-50 members on each
# of the five corrected, group-disjoint outer splits.  One array task trains one
# member; aggregation is deliberately performed only after all 25 tasks finish.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
CODE_DIR="${CODE_DIR:-${PROJECT_ROOT}/Code}"
CLEAN_DATA_ROOT="${CLEAN_DATA_ROOT:-${PROJECT_ROOT}/data/clean_splits}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/deep_ensemble}"
CONDA_ENV="${CONDA_ENV:-torch270}"

SPLIT_SPEC="${ENSEMBLE_SPLIT_SEEDS:-42:43:44:45:46}"
SPLIT_SPEC="${SPLIT_SPEC//,/ }"
SPLIT_SPEC="${SPLIT_SPEC//:/ }"
read -r -a SPLIT_SEEDS <<< "${SPLIT_SPEC}"

MEMBER_SPEC="${ENSEMBLE_MEMBER_SEEDS:-101:102:103:104:105}"
MEMBER_SPEC="${MEMBER_SPEC//,/ }"
MEMBER_SPEC="${MEMBER_SPEC//:/ }"
read -r -a MEMBER_SEEDS <<< "${MEMBER_SPEC}"

if (( ${#SPLIT_SEEDS[@]} == 0 )); then
  echo "ENSEMBLE_SPLIT_SEEDS did not contain any seeds" >&2
  exit 2
fi
if (( ${#MEMBER_SEEDS[@]} < 5 )); then
  echo "Deep Ensemble requires at least 5 members; got ${#MEMBER_SEEDS[@]}" >&2
  exit 2
fi

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  combination_count=$(( ${#SPLIT_SEEDS[@]} * ${#MEMBER_SEEDS[@]} ))
  if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= combination_count )); then
    echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} is outside ${combination_count} combinations" >&2
    exit 2
  fi
  split_index=$(( SLURM_ARRAY_TASK_ID / ${#MEMBER_SEEDS[@]} ))
  member_index=$(( SLURM_ARRAY_TASK_ID % ${#MEMBER_SEEDS[@]} ))
  SPLIT_SEED="${SPLIT_SEEDS[$split_index]}"
  MEMBER_SEED="${MEMBER_SEEDS[$member_index]}"
else
  SPLIT_SEED="${1:-}"
  MEMBER_SEED="${2:-}"
  if [[ -z "${SPLIT_SEED}" || -z "${MEMBER_SEED}" ]]; then
    echo "Outside SLURM, pass <split-seed> <member-seed>" >&2
    exit 2
  fi
fi

if [[ ! "${SPLIT_SEED}" =~ ^[0-9]+$ || ! "${MEMBER_SEED}" =~ ^[0-9]+$ ]]; then
  echo "Split and member seeds must be non-negative integers" >&2
  exit 2
fi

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

OUTPUT_DIR="${RESULTS_ROOT}/split_seed_${SPLIT_SEED}/member_seed_${MEMBER_SEED}"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run passed: split=${SPLIT_SEED}; member=${MEMBER_SEED}; data=${DATA_DIR}; output=${OUTPUT_DIR}"
  exit 0
fi

if [[ -z "${CONDA_EXE:-}" ]]; then
  echo "CONDA_EXE is not set; load Conda before launching this job" >&2
  exit 2
fi
eval "$("${CONDA_EXE}" shell.bash hook)"

mkdir -p "${OUTPUT_DIR}" "${CODE_DIR}/slurm_outputs"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PY=(conda run --no-capture-output -n "${CONDA_ENV}" python -u)

# Match the corrected baseline recipe exactly.  Ensemble members differ only
# in their model/training seed.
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

COMPLETE_MARKER="${OUTPUT_DIR}/.complete"
if [[ -f "${COMPLETE_MARKER}" ]]; then
  echo "Ensemble split ${SPLIT_SEED}, member ${MEMBER_SEED} already complete; skipping"
  exit 0
fi
if [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -print -quit)" ]]; then
  if [[ "${RESTART_INCOMPLETE:-0}" != "1" ]]; then
    echo "Incomplete output exists at ${OUTPUT_DIR}; set RESTART_INCOMPLETE=1 after inspection" >&2
    exit 3
  fi
  echo "Restarting incomplete output in place: ${OUTPUT_DIR}"
fi

printf '%s  %s\n' "${SPLIT_MANIFEST_HASH}" "${SPLIT_MANIFEST}" > "${OUTPUT_DIR}/split_manifest.sha256"
echo "Starting Deep Ensemble split ${SPLIT_SEED}, member ${MEMBER_SEED}"
"${PY[@]}" "${CODE_DIR}/run_experiment.py" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --model resnet50 \
  --weights imagenet \
  --cache-dir "${PROJECT_ROOT}/.cache/torch" \
  --preprocess torch \
  --image-size "${IMAGE_SIZE}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LEARNING_RATE}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --optimizer "${OPTIMIZER}" \
  --scheduler "${SCHEDULER}" \
  --augment "${AUGMENT}" \
  --class-weights "${CLASS_WEIGHTS}" \
  --label-smoothing "${LABEL_SMOOTHING}" \
  --patience "${PATIENCE}" \
  --freeze-strategy "${FREEZE_STRATEGY}" \
  --num-workers "${NUM_WORKERS}" \
  --n-bins "${N_BINS}" \
  --target-auto-accuracy 0.90 \
  --dropout-p 0.0 \
  --mc-passes 1 \
  --seed "${MEMBER_SEED}" \
  --deterministic \
  --device cuda

required=(
  best.pt
  config.json
  dataset_counts.json
  history.csv
  summary.json
  valid_deterministic_predictions.csv
  test_deterministic_predictions.csv
)
for filename in "${required[@]}"; do
  if [[ ! -s "${OUTPUT_DIR}/${filename}" ]]; then
    echo "Missing required member output: ${OUTPUT_DIR}/${filename}" >&2
    exit 4
  fi
done

FINAL_MANIFEST_HASH="$(sha256sum "${SPLIT_MANIFEST}" | cut -d' ' -f1)"
if [[ "${FINAL_MANIFEST_HASH}" != "${SPLIT_MANIFEST_HASH}" ]]; then
  echo "Clean-split manifest changed during training; result is invalid" >&2
  exit 5
fi

touch "${COMPLETE_MARKER}"
echo "Completed Deep Ensemble split ${SPLIT_SEED}, member ${MEMBER_SEED}"
