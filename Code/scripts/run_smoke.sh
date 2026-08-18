#!/bin/bash
# Run a fast functional test from the four example images shipped with the
# report. Reusing them across splits is intentional for this software smoke
# test only; these results must never be interpreted as model performance.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/Code/results/smoke_tiny_cnn}"
if [[ -n "${SAMPLE_ROOT:-}" ]]; then
  mkdir -p "$SAMPLE_ROOT"
else
  SAMPLE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/chestct_smoke.XXXXXX")"
  trap 'rm -rf "$SAMPLE_ROOT"' EXIT
fi

classes=(
  adenocarcinoma
  large.cell.carcinoma
  normal
  squamous.cell.carcinoma
)
sources=(
  "${PROJECT_ROOT}/ChestCT-Scan/train/adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib/ad10.png"
  "${PROJECT_ROOT}/ChestCT-Scan/train/large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa/di1.png"
  "${PROJECT_ROOT}/ChestCT-Scan/train/normal/11.png"
  "${PROJECT_ROOT}/ChestCT-Scan/train/squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa/sq6.png"
)

for source in "${sources[@]}"; do
  if [[ ! -s "$source" ]]; then
    echo "Missing packaged sample image: ${source}" >&2
    exit 2
  fi
done
for split in train valid test; do
  for index in "${!classes[@]}"; do
    destination="${SAMPLE_ROOT}/${split}/${classes[$index]}"
    mkdir -p "$destination"
    ln -sfn "${sources[$index]}" "${destination}/sample.png"
  done
done

cd "${PROJECT_ROOT}/Code"
python -u run_experiment.py \
  --data-dir "$SAMPLE_ROOT" \
  --model tiny_cnn \
  --weights none \
  --preprocess keras \
  --image-size 64 \
  --epochs 1 \
  --batch-size 4 \
  --num-workers 0 \
  --limit-per-class 1 \
  --augment none \
  --class-weights none \
  --mc-passes 3 \
  --patience 1 \
  --freeze-strategy all \
  --seed 7 \
  --deterministic \
  --device cpu \
  --output-dir "$OUTPUT_DIR"

test -s "${OUTPUT_DIR}/summary.json"
echo "Smoke test passed: ${OUTPUT_DIR}/summary.json"
