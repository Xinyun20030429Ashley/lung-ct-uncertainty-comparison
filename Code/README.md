# Chest CT ResNet-50 + MC Dropout Calibration Experiments

For the repository overview and CPU smoke test, see `../README.md`. For the
assessment-facing installation and reproduction sequence, see
`README_SUBMISSION.md`.

This project implements the methods used in the associated dissertation for
the Chest CT-Scan Images Dataset:

## Final dissertation workflow

The dissertation's reported results use the audited, deduplicated, grouped
five-split workflow. The primary comparison contains Baseline, Baseline+TS,
MC-50, and DE-WS. Code paths for experiments using the source dataset's
original folder partitions are retained only as development history; their
outputs are not included and are not part of the dissertation's final
scientific evidence.

### Primary methods

- deterministic ResNet-50 Baseline;
- the same Baseline with Temperature Scaling (Baseline+TS);
- 50-pass Monte Carlo Dropout (MC-50);
- five-member validation-weighted Soft Voting Deep Ensemble (DE-WS).

### Supporting Baseline-MC analyses

- MC-single and MC-single with Temperature Scaling;
- MC-50 with post-aggregation Temperature Scaling;
- predictive entropy and mutual information;
- Error AUROC, risk-coverage area, and selective risk at 75% requested
  coverage.

The detailed implementation includes:

- four-class lung CT classification;
- deterministic ResNet-50 baseline;
- ResNet-50 with Spatial/2D MC Dropout after `conv3_x` and `conv4_x`;
- MC inference with unweighted soft voting over stochastic probability vectors,
  predictive entropy, aleatoric uncertainty and epistemic uncertainty;
- method-specific Temperature Scaling for the baseline, MC-single logits and
  the pooled MC-50 predictive distribution;
- validation-selected thresholds and selective-risk analysis at requested
  coverage;
- ECE, Brier score, reliability diagrams, confusion matrices and prediction CSVs.

The final matched protocol resizes to `350x350` and uses PyTorch ImageNet RGB
mean/std normalization, matching the pretrained PyTorch weights. The script also
retains `--preprocess keras` only for reproducing historical development runs.

## Data-integrity notice and final protocol

The dataset's original train/validation/test folders are not leakage-free. A SHA-256 audit found
59 exact-duplicate groups, including 22 groups spanning original splits, and one byte-identical
image pair carrying conflicting Large Cell and Squamous labels. Consequently, results from the
original folders are treated only as preliminary development results.

The final workflow deduplicates the data, excludes the conflicting pair, groups filename-derived
scan proxies and conservative perceptual-hash candidates, and creates five reproducible grouped
splits. From the project root, run:

```bash
python Code/scripts/build_clean_splits.py \
  --data-dir ChestCT-Scan \
  --output-dir data/clean_splits \
  --overwrite

sbatch Code/scripts/run_clean_repeated_experiments.sh

python Code/summarize_repeated_experiments.py \
  --results-root results/clean_repeated \
  --expected-seeds 42,43,44,45,46
```

The paired runner holds augmentation, optimizer, scheduler, fine-tuning, seed and evaluation
fixed between models. It reports the baseline, MC-single and MC-50 predictors,
each before and after its own clean-validation Temperature Scaling fit. Statistical
summaries use descriptive two-sided Student-t-scaled variation across five
paired split-seeded repetitions. Because the five grouped splits reuse the same
retained image collection, these terms are not confidence intervals for an
external patient population and are not tests of statistical significance. Full design
and limitations are documented in `CLEAN_EXPERIMENT_PROTOCOL.md`. Generated split evidence is
written to `../data/clean_splits` after running the split builder; this generated directory is
not included in the repository.

## Quick Smoke Test

```bash
bash Code/scripts/run_smoke.sh
```

This builds a temporary smoke dataset from the four illustrative retained images
included in the repository and runs a one-epoch tiny CPU model. The images are
deliberately reused between partitions, so this is only an executable software
check and its metrics are not scientific results. TinyCNN is used only for this
functional check; the dissertation experiments use ResNet-50.

## Legacy Development: Original-Split GPU Experiment

```bash
sbatch Code/scripts/run_mc_dropout_resnet50_gpu.sh
```

The batch script defaults to the `torch270` conda environment because it contains a CUDA
PyTorch build plus `scikit-learn`, `Pillow` and `matplotlib`. Override with `CONDA_ENV=<env>`
if you prefer another complete torch environment.

Monitor with:

```bash
squeue -u "$USER" -l
tail -f slurm_outputs/ct_mc_dropout_resnet50_<JOBID>.log
```

Main outputs are written under `results/mc_dropout_resnet50_gpu`:

- `best.pt`: best validation-loss checkpoint;
- `history.csv`: epoch-level train/validation metrics;
- `test_deterministic_metrics.json`: single forward-pass metrics;
- `temperature_scaling.json`: validation-set temperature and before/after calibration metrics;
- `test_temperature_scaled_metrics.json`: Temperature Scaling test metrics;
- `test_mc_metrics.json`: MC Dropout metrics;
- `mc_temperature_scaling.json`: pooled MC validation temperature and fit diagnostics;
- `test_mc_temperature_scaled_metrics.json`: post-aggregation MC calibration metrics;
- `triage.json`: validation threshold and test triage performance;
- `*_predictions.csv`: per-image prediction, confidence and uncertainty values;
- `*_reliability.png`: reliability diagrams.

## Legacy Development: Ablation Suite and Visualizations

```bash
sbatch Code/scripts/run_ablation_gpu.sh
```

The suite evaluates deterministic ResNet-50, MC Dropout probability, augmentation,
class-balanced loss, label smoothing and full fine-tuning variants. It writes each run to
`results/ablation/<run_name>` and exports aggregate visualizations to `results/ablation_report`:

- `ablation_summary.csv`
- `ablation_report.md`
- `ablation_metric_bars.png`
- `triage_tradeoff.png`
- `training_curves.png`
- `confusion_matrices.png`
- `uncertainty_entropy_distribution.png`

Rebuild the report from existing runs:

```bash
python Code/analyze_results.py --inputs results/mc_dropout_resnet50_gpu results/ablation --output-dir results/ablation_report
```

The legacy experiment code paths are retained for transparency, but their
numerical outputs are not included in this repository and are excluded from the
dissertation's final comparison because the original folder partitions were
not leakage-free.

## Supervisor-Requested Deep Ensemble

For each corrected outer split, train five independent deterministic ResNet-50
members with the same recipe as the clean Baseline and evaluate the four
requested ensemble rules:

- unweighted soft voting;
- validation-weighted soft voting;
- unweighted hard voting;
- validation-weighted hard voting.

The implemented validation-derived weights are proportional to inverse validation NLL and normalised
across the five members. They are derived from validation predictions only, not from the test set.
This is different from MC Dropout, where the stochastic dropout subnetworks are not trained
and validated as independent saved models, so weighted MC Dropout voting is not used.

The member weights are frozen before test evaluation. However, DE-WS was
selected as the primary Ensemble configuration after the four aggregation rules
were compared on labelled unmodified test images. The subsequent corruption and
reduced-training experiments describe this selected configuration; they do not
independently demonstrate that validation-weighted Soft Voting outperforms
unweighted Soft Voting on new test data.

```bash
sbatch --array=0-7%4 Code/scripts/run_deep_ensemble_gpu.sh
# After that slice completes:
sbatch --array=8-15%4 Code/scripts/run_deep_ensemble_gpu.sh
sbatch --array=16-23%4 Code/scripts/run_deep_ensemble_gpu.sh
sbatch --array=24 Code/scripts/run_deep_ensemble_gpu.sh
```

The slices respect the local `MaxSubmitJobsPerUser=8` limit. On an account with
a larger submission limit, the script's default `0-24%4` array is equivalent.

The default job is a 25-task array: five independent members for each of the five
corrected outer splits. Outputs are written to
`results/deep_ensemble/split_seed_<split>/member_seed_<member>`. After every
member has completed, combine and aggregate the four strategies without
retraining:

```bash
python Code/summarize_deep_ensemble.py \
  --results-root results/deep_ensemble \
  --clean-results-root results/clean_repeated \
  --weight-metric inverse_nll
```

## Reduced Training Data Experiment

The reduced-data experiment uses all five corrected outer splits. Within each
split, validation and test folders remain unchanged and only the training
partition is subsampled by class. A fixed per-class permutation makes the
default 20%, 50%, 60%, and 80% subsets nested.

```bash
sbatch --array=0-7%4 Code/scripts/run_reduced_train_fraction_gpu.sh
sbatch --array=8-15%4 Code/scripts/run_reduced_train_fraction_gpu.sh
sbatch --array=16-19%4 Code/scripts/run_reduced_train_fraction_gpu.sh
```

The runner trains a matched deterministic ResNet-50 Baseline and MC Dropout
ResNet-50 for every split/fraction combination. The existing full-data clean
runs supply the 100% reference. After all tasks complete, run:

```bash
python Code/summarize_reduced_train_fraction.py \
  --results-root results/reduced_train_fraction \
  --full-results-root results/clean_repeated
```

The aggregate directory contains per-seed values, descriptive Student-t-scaled
variation, paired
degradation from the 100% reference, controlled method contrasts, and separate
accuracy/calibration figures.

### Primary DE-WS reduced-data extension

The final primary comparison also retrains five deterministic Deep Ensemble
members at every reduced fraction. Its 100-task grid is five corrected outer
splits by four new fractions by five member seeds:

```bash
sbatch --array=0-7%4 \
  Code/scripts/run_deep_ensemble_reduced_train_fraction_gpu.sh
# Continue in eight-task slices through 88-95, then submit 96-99.

python Code/summarize_primary_reduced_training.py
```

The summariser reuses the completed 100% Ensemble and the matched
Baseline/Baseline+TS/MC-50 runs. It exports one figure per primary metric using
actual percentage spacing on the horizontal axis.

## Deep Ensemble Corruption Experiment

The saved five-member Ensembles are evaluated on exactly the same clean,
Gaussian-noise, Gaussian-blur, contrast-reduction, and JPEG-compression
conditions as the Baseline and MC Dropout checkpoints. Clean-validation
inverse-NLL weights are frozen before test evaluation.

```bash
sbatch --array=0-4%4 Code/scripts/run_deep_ensemble_corruptions_gpu.sh

python Code/summarize_deep_ensemble_corruptions.py \
  --ensemble-root results/deep_ensemble_corruptions \
  --reference-root results/clean_corruptions \
  --seeds 42,43,44,45,46
```

All four aggregation rules are exported without additional training. The
primary plots compare Weighted Soft Voting with matched Baseline, Baseline+TS,
and MC-50 absolute metrics and paired degradation from each method's own clean
result.

## Matched Inference Benchmark

The final timing comparison loads the Baseline, five-member Deep Ensemble and
MC Dropout checkpoints for the same corrected split and benchmarks them
sequentially on one GPU. It includes data loading and preprocessing, excludes
warm-up iterations, rotates method order, and averages three timed repeats.

```bash
sbatch --array=0-4%4 Code/scripts/run_inference_benchmark_gpu.sh

python Code/summarize_inference_benchmark.py \
  --results-root results/inference_benchmark \
  --seeds 42,43,44,45,46
```

On the completed RTX 3090 runs, Baseline, five-member Ensemble and MC-50
require respectively $5.03\pm0.27$, $25.50\pm1.28$ and
$255.40\pm15.23$ ms per image. The $\pm$ terms denote descriptive
Student-$t$-scaled variation across the five reused grouped splits.

## Recognition Visualizations

Create dataset-level recognition visualizations from a prediction CSV:

```bash
python Code/visualize_predictions.py \
  --predictions results/ablation/mc_dropout_p01_aug_weighted_all/test_mc_predictions.csv \
  --output-dir results/recognition_visualizations \
  --export-all
```

The output directory contains a full test-set contact sheet, high-confidence examples,
misclassified examples, uncertainty/deferred examples, per-class examples, summary CSV/JSON,
and one annotated image per test sample under `annotated_test_images/`.

## Local ResNet Command

For CPU debugging without ImageNet download:

```bash
python -u Code/run_experiment.py \
  --model resnet50_mc_dropout \
  --weights none \
  --preprocess keras \
  --epochs 1 \
  --batch-size 2 \
  --image-size 128 \
  --limit-per-class 2 \
  --mc-passes 3 \
  --output-dir results/debug_resnet
```

## Clean-Split Corruption Robustness

After the matched five-seed training array has produced
`results/clean_repeated/seed_<seed>/{baseline,mc_dropout}/best.pt`, run the corruption array
from the project root:

```bash
sbatch Code/scripts/run_clean_corruptions_array.sh
```

Each seed evaluates clean images plus severity levels 1--5 of Gaussian noise, Gaussian blur,
contrast reduction and JPEG compression. Three separate scalar temperatures are fitted only on
that seed's clean validation split and then frozen across all test conditions: baseline logits,
single-pass logits from the dropout-trained checkpoint with dropout disabled, and the pooled
MC-50 distribution using `softmax(log(mean_probs) / T)`. The six output methods are
`deterministic`, `temperature_scaled`, `mc_dropout_single`,
`mc_dropout_single_ts`, `mc_dropout`, and `mc_dropout_ts`; each TS pair must retain the same
argmax predictions. The evaluator rejects checkpoints whose recorded training recipes differ
in variables other than model/dropout/MC sampling; this prevents the old unmatched ablations from
being reported as a controlled MC Dropout comparison.

Once all five array tasks are complete, aggregate repeated-run metrics and paired method
differences with descriptive two-sided Student-t-scaled variation across the
five reused grouped splits:

```bash
python Code/summarize_corruptions.py
```

The aggregate directory contains `corruption_mean_t_ci.csv`,
`corruption_paired_differences_t_ci.csv`, `aggregate_risk_coverage.csv`,
`paired_risk_coverage_differences.csv`, `timing_ratio_summary.csv`,
`corruption_aggregate.json`, severity
curves, a clean risk--coverage plot, and a
selective-risk plot at 75% requested coverage. The focused comparison includes baseline and
single-pass confidence before/after calibration, raw MC predictive entropy and mutual
information, and calibrated MC-50 confidence at the same requested coverage. The calibrated
pooled entropy is an ordinary predictive entropy and is never reported as mutual information.
Per-condition
inference time and milliseconds per image are also aggregated. The array enables
risk--coverage outputs but disables per-image prediction CSVs by default to
control storage usage.

## Legacy development experiments

The repository retains preliminary development and ablation scripts for
transparency. These experiments used the source dataset's original folder
partitions, which were later found not to be leakage-free. They include
`scripts/run_mc_dropout_resnet50_gpu.sh`, `scripts/run_ablation_gpu.sh`, and
`analyze_results.py`.

These experiments do not reproduce the dissertation's final reported results.
Their metrics must not be interpreted as leakage-reduced generalisation
estimates or compared directly with the final grouped five-split results.
