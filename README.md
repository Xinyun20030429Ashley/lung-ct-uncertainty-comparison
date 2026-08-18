# Reliability in Image-Level Lung CT Classification

This repository contains the reproducibility code, tests, and four illustrative
source-dataset images used by an executable smoke test.

The dissertation compares four primary methods for four-class image-level lung
CT classification:

1. a deterministic ResNet-50 Baseline;
2. the same Baseline with Temperature Scaling (Baseline+TS);
3. 50-pass Monte Carlo Dropout (MC-50); and
4. a five-member validation-weighted Soft Voting Deep Ensemble (DE-WS).

### Supporting analyses

The dissertation also reports supporting component analyses for:

- MC-single and MC-single with Temperature Scaling;
- MC-50 with post-aggregation Temperature Scaling;
- paired within-checkpoint contrasts between single-pass, MC-50, and
  calibrated variants;
- predictive entropy, mutual information, Error AUROC, risk-coverage area,
  and selective risk at 75% requested coverage; and
- four Deep Ensemble aggregation rules: unweighted and validation-weighted
  Soft Voting, and unweighted and validation-weighted Hard Voting.

These supporting analyses separate calibration, stochastic averaging,
uncertainty ranking, and Ensemble-rule selection. The final primary comparison
remains Baseline, Baseline+TS, MC-50, and DE-WS.

The comparison covers unmodified test images, controlled image degradation,
nested 100%, 80%, 60%, 50%, and 20% training-data fractions, and measured
computational requirements.

## Scope and interpretation

This is an image-level comparison on one audited image collection. It is not a
patient-level cancer-diagnosis study or a clinical validation.

The source dataset did not provide verified patient, series, or scan
identifiers. Filename-derived and perceptual-hash groups were therefore used as
conservative proxies for potentially related images. These proxies do not
establish patient or scan identity.

The five grouped splits reuse the same retained image collection. Reported
Student-t-scaled variation describes variation across these five reused splits;
it is not a confidence interval for an external patient population and is not
a test of statistical significance.

## Data integrity

The source dataset contained 1,000 file entries. SHA-256 auditing identified
847 unique byte-level images and 59 exact-duplicate groups, including 22 groups
spanning the supplied folder partitions. One byte-identical image carried
conflicting Large Cell and Squamous labels. After excluding both conflicting
occurrences and removing 152 redundant same-label copies, 846 images were
retained for the final grouped-split experiments.

## Dataset

The full experiments use the
[Chest CT-Scan Images Dataset](https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images)
by Mohamed Hany. The complete external dataset is not redistributed in this
repository; the four included images are illustrative inputs for the CPU smoke
test. Full data-preparation instructions are provided in
[`Code/README_SUBMISSION.md`](Code/README_SUBMISSION.md).

## Dependencies

The required Python packages and compatible version ranges are listed in
[`Code/requirements.txt`](Code/requirements.txt).

The batch scripts default to the `torch270` Conda environment because it
contains a CUDA PyTorch build plus `scikit-learn`, `Pillow` and `matplotlib`.
Override with `CONDA_ENV=<env>` if you prefer another complete torch
environment.

## Installation

The following clean Python 3.12 Conda environment was verified for the included
CPU smoke test and automated tests.

```bash
conda create -n ct_smoke_test python=3.12 pip -y
conda activate ct_smoke_test
python -m pip install -r Code/requirements.txt
python -m pip check
```

## Quick smoke test

From the repository root, run:

```bash
bash Code/scripts/run_smoke.sh
```

A successful run exits with status zero, prints a final line beginning with
`Smoke test passed:`, and creates
`Code/results/smoke_tiny_cnn/summary.json`. It also exercises data loading, one
training epoch, checkpoint saving and reloading, deterministic inference,
Temperature Scaling, MC aggregation, metrics, prediction tables, confusion
matrices, and reliability diagrams.

The smoke test uses TinyCNN only to verify that the software pipeline executes
on a CPU. All dissertation experiments use ResNet-50. The same four
illustrative images are deliberately reused across the smoke-test training,
validation, and test partitions, so its numerical metrics are software-test
outputs rather than scientific results.

A successful run reports `device: cpu`, `model: tiny_cnn`, 93,988 total and
trainable parameters, one image per class in each temporary split, and
completion of one training epoch. Exact metric values and execution times may
vary between software and hardware environments.

For the complete ResNet-50, Deep Ensemble, corruption, reduced-training, and
GPU benchmarking workflow, see
[`Code/README_SUBMISSION.md`](Code/README_SUBMISSION.md).

## Tests

Run the independent test suite from the repository root:

```bash
PYTHONPATH=Code python -m pytest -q Code/tests
```

The current suite is expected to report 23 passing tests; execution time may
vary by system.

## Documentation

- `Code/README_SUBMISSION.md`: assessment-facing installation, data
  preparation, experiment order, expected outputs, and interpretation limits;
- `Code/README.md`: detailed implementation, experiment, output, and legacy
  development documentation;
- `Code/CLEAN_EXPERIMENT_PROTOCOL.md`: the final scientific protocol.

Large generated checkpoints, full prediction tables, cluster logs, caches, and
the complete external dataset are excluded. The repository retains the four
illustrative images required by the executable smoke test.
