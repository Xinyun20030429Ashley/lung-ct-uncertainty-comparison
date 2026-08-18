# Assessment and Reproducibility Guide

This document provides the assessment-facing instructions for installing,
testing, and reproducing the dissertation code. For the repository overview and
CPU smoke test, see `../README.md`. For detailed implementation documentation,
see `README.md`.

This directory contains the source code required to reproduce the report's
data audit, matched model training, calibration, Deep Ensemble, reduced-data,
corruption, and timing analyses. Trained checkpoints, full prediction tables,
SLURM logs, caches, and the complete source dataset are intentionally excluded
from this repository because they are generated artifacts or large external
inputs.

## Layout

- `src/chestct/`: dataset loading, model definitions, training, calibration,
  and metrics;
- `scripts/build_clean_splits.py`: duplicate audit and grouped split creation;
- `run_experiment.py`: matched Baseline and MC Dropout training/evaluation;
- `evaluate_corruptions.py`: Baseline and MC Dropout corruption evaluation;
- `evaluate_deep_ensemble.py`: four clean Deep Ensemble aggregation rules;
- `evaluate_deep_ensemble_corruptions.py`: the same four rules under the
  established corruption suite;
- `summarize_*.py`: five-split Student-t aggregation and figures;
- `benchmark_inference_methods.py`: matched-device sequential timing;
- `scripts/*.sh`: SLURM entry points for final and legacy workflows, with the
  legacy scripts identified in `Code/README.md`;
- `tests/`: unit tests for data integrity, calibration, voting, reduced-data
  nesting, and aggregation.

Supporting analyses additionally report MC-single, MC-single+TS, MC-50+TS,
uncertainty-ranking and selective-risk measures, and all four Deep Ensemble
aggregation rules. These are supporting component analyses; the primary
comparison remains Baseline, Baseline+TS, MC-50, and DE-WS.

## Environment and data

From the repository root, the included CPU smoke test and automated tests can
be installed in the following verified environment:

```bash
conda create -n ct_smoke_test python=3.12 pip -y
conda activate ct_smoke_test
python -m pip install -r Code/requirements.txt
python -m pip check
```

The batch scripts default to the `torch270` Conda environment because it
contains a CUDA PyTorch build plus `scikit-learn`, `Pillow` and `matplotlib`.
Override with `CONDA_ENV=<env>` if you prefer another complete torch
environment. The optional `generate_clean_essay_figures.py` helper is outside
the verified smoke-test path and additionally requires `pandas`.

Place the original directory-based dataset at `ChestCT-Scan/`, then run the
clean-split builder before full training:

```bash
python Code/scripts/build_clean_splits.py \
  --data-dir ChestCT-Scan \
  --output-dir data/clean_splits \
  --overwrite
```

The batch scripts assume they are submitted from the extracted project root.
They derive the project location from `SLURM_SUBMIT_DIR` or `PWD`; no
user-specific path or email address is embedded.

The experiments use the Chest CT-Scan Images Dataset by Mohamed Hany:

https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images

The dissertation accessed the dataset on 13 February 2026. The expected source
collection contains 1,000 image-file entries. The full external dataset is not
redistributed in this repository; users must obtain it under the provider's
applicable terms.

## Fast executable example

Four illustrative retained images from the source dataset, also used as
illustrative inputs in the associated dissertation, are included in the
repository. The smoke script builds a
temporary directory layout from those files
and trains/evaluates a small CPU model:

```bash
bash Code/scripts/run_smoke.sh
```

A successful run exits with status zero, prints a final line beginning with
`Smoke test passed:`, and creates
`Code/results/smoke_tiny_cnn/summary.json`.

A successful run also reports `device: cpu`, `model: tiny_cnn`, 93,988 total
and trainable parameters, one image per class in each temporary split, and
completion of one training epoch. Exact metric values and execution times may
vary between software and hardware environments.

This checks data loading, one training epoch, checkpoint reload, deterministic
evaluation, Temperature Scaling, and MC aggregation. The same four images are
deliberately reused across smoke-test partitions, so its metric values are only
a software check and must not be interpreted as scientific results. TinyCNN is
used only for this functional check; the dissertation experiments use
ResNet-50.

Run the independent unit-test suite from the extracted project root with:

```bash
PYTHONPATH=Code python -m pytest -q Code/tests
```

The current suite is expected to report 23 passing tests; execution time may
vary by system.

### Legacy code boundary

The repository retains the original-folder experiment and early ablation code
for development transparency. In particular,
`scripts/run_mc_dropout_resnet50_gpu.sh`, `scripts/run_ablation_gpu.sh`, and
`analyze_results.py` belong to preliminary workflows associated with the
original leakage-affected folder partitions. The code remains part of the
submission, but these workflows are not part of the final dissertation
experiment order below, and their numerical outputs are not included in this
repository.

## Main experiment order

```bash
sbatch Code/scripts/run_clean_repeated_experiments.sh
sbatch Code/scripts/run_clean_corruptions_array.sh
sbatch Code/scripts/run_deep_ensemble_gpu.sh
sbatch Code/scripts/run_reduced_train_fraction_gpu.sh
sbatch Code/scripts/run_inference_benchmark_gpu.sh
sbatch Code/scripts/run_deep_ensemble_corruptions_gpu.sh
sbatch --array=0-7%4 Code/scripts/run_deep_ensemble_reduced_train_fraction_gpu.sh
```

The reduced Deep Ensemble grid contains 100 tasks. On systems limiting array
submissions to eight tasks, continue with `8-15`, `16-23`, and subsequent
eight-task slices, ending with `96-99`.

The scripts use completion markers so a finished task is not silently
overwritten. After the corresponding arrays complete, run:

```bash
python Code/summarize_repeated_experiments.py
python Code/summarize_corruptions.py
python Code/summarize_deep_ensemble.py
python Code/summarize_reduced_train_fraction.py
python Code/summarize_inference_benchmark.py
python Code/summarize_deep_ensemble_corruptions.py
python Code/summarize_primary_reduced_training.py
```

The ordering above records the final dissertation workflow. Downstream
evaluations require their corresponding completed checkpoints, and aggregation
should be run only after all required split, fraction, and Ensemble-member jobs
have completed.

Reported plus-or-minus terms are descriptive two-sided Student-t-scaled
variation across the five reused grouped splits. They are not confidence
intervals for an external patient population and are not tests of statistical
significance. Deep Ensemble weights use clean validation NLL
only. The clean test comparison descriptively carries DE-WS into the later
experiments, so it does not independently validate inverse-NLL weighting as
superior to equal averaging.

## Expected outputs

Depending on the experiment and whether per-image export is enabled, expected
outputs include `best.pt`, `config.json`, `history.csv`, `summary.json`,
method-specific metric JSON files, prediction and confusion-matrix CSV files,
reliability diagrams, and the aggregate CSV, JSON, and figure outputs produced
by the summarisation scripts. Completion markers prevent finished array tasks
from being silently overwritten.

## Excluded artifacts

The repository does not redistribute the complete external dataset, large
trained checkpoints, complete prediction tables from the reported GPU
experiments, SLURM logs, caches, or temporary files. It includes the four
illustrative images required by the executable CPU smoke test.
