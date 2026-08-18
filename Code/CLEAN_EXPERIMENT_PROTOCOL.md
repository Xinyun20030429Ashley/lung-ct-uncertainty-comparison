# Clean repeated experiment protocol

This document records the final experimental protocol. The corrected split,
matched training recipe, five seeds, and corruption grid were fixed before the
final repeated runs. Explicit reporting of `mc_dropout_single_ts` and pooled
`mc_dropout_mc_ts` was added later as an exploratory calibration extension;
it reuses validation/test predictions without retraining or test-label tuning.
Results from the original `ChestCT-Scan/{train,valid,test}` directories are
preliminary because those directories contain duplicate images across splits.

## 1. Data audit and split construction

`scripts/build_clean_splits.py` scans all source images and records the source
path, canonical class, SHA-256, 64-bit perceptual hash, dimensions, original
split and an inferred scan proxy.

- Exact same-label duplicates retain one deterministic representative.
- Exact duplicates with conflicting labels are excluded from every split.
- The inferred group is the canonical class plus the filename base ID after
  removing `(n)` and `Copy` suffixes. For names of the form
  `NNNNNN_NN_NN_slice`, the final slice number is removed.
- Same-class perceptual-hash candidates with Hamming distance at most 4 are
  conservatively kept in the same split.
- Merged groups, rather than individual images, are assigned approximately
  70%/15%/15% to train/validation/test within each class.

The source tree has no DICOM patient or series metadata. The filename-derived
group is therefore a leakage-reduction proxy, not a verified patient ID. This
limitation must remain explicit in the essay.

Five paired split seeds are used: 42, 43, 44, 45 and 46. The generated trees
are under `../data/clean_splits/seed_<seed>`. Each contains symlinks to retained
source images plus a manifest and audit. Training must not start if any exact,
proxy-scan, near-duplicate or merged group crosses a split.

## 2. Matched model comparison

For each seed, two checkpoints are trained. All settings are identical except
for the controlled dropout difference.

| Setting | Value |
|---|---|
| Backbone | ImageNet-pretrained ResNet-50 |
| Input | 350 x 350, PyTorch ImageNet normalization |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Schedule | ReduceLROnPlateau |
| Augmentation | light |
| Fine-tuning | layer4, feature BN and classifier (`paper`) |
| Loss | unweighted cross-entropy, no label smoothing |
| Epochs / early stopping | at most 20 / patience 4 |
| Reproducibility | paired split/model seed; deterministic cuDNN |
| MC configuration | spatial dropout p=0.1; 50 inference passes |

The six reported methods are:

1. `baseline`: deterministic model, one pass;
2. `baseline_ts`: the same baseline checkpoint with a single temperature fitted
   on clean validation logits;
3. `mc_dropout_single`: one pass through the dropout-trained checkpoint with
   dropout disabled;
4. `mc_dropout_single_ts`: the same single-pass logits with a separate
   validation-fitted temperature;
5. `mc_dropout_mc`: the same dropout-trained checkpoint averaged over 50
   stochastic passes;
6. `mc_dropout_mc_ts`: post-aggregation Temperature Scaling of the 50-pass
   predictive mean. For mean probabilities p_bar, this is
   `softmax(log(p_bar) / T)`, with a separate T fitted on the saved validation
   predictive mean.

This design separates the effect of dropout training (`mc_dropout_single` minus
`baseline`) from the effect of MC inference (`mc_dropout_mc` minus
`mc_dropout_single`). Each TS comparison uses the same checkpoint and
uncalibrated predictor as its reference. Temperature Scaling is post-hoc,
preserves the predicted class, and does not constitute a separate training run.

## 3. Repeated-run statistics

Report Accuracy, Macro-F1, NLL, multiclass Brier score and top-label ECE for
every method. Also report class precision/recall/F1, one-vs-rest ECE and Brier,
and true-class NLL. Method-level summaries and paired within-seed differences
use a two-sided Student-t 95% confidence interval:

`mean +/- t_(0.975,n-1) * sample_std / sqrt(n)`.

The summarizer can additionally reproduce the supervisor-specified
`1.65 * sample_std / sqrt(n)` half-width, but that output must be labelled as a
fixed-critical-value interval rather than the conventional two-sided 95% CI.

## 4. Corruption robustness

No model is retrained on corrupted images. Three method-specific temperatures
are fitted once using the clean validation split (baseline, MC-single and the
MC-50 predictive mean), then held fixed. Each clean test image is evaluated at
five severities of:

| Corruption | Severity parameters |
|---|---|
| Gaussian noise | sigma = 0.02, 0.04, 0.08, 0.12, 0.18 of pixel range |
| Gaussian blur | radius = 0.5, 1.0, 1.5, 2.5, 4.0 pixels |
| Contrast reduction | factor = 0.8, 0.6, 0.4, 0.2, 0.1 |
| JPEG compression | quality = 80, 60, 40, 20, 10 |

The same deterministic corruption is presented to all methods. In addition to
classification and calibration metrics, report predictive entropy, MC mutual
information, error-detection AUROC/AUPRC, selective-risk/AURC and inference
time. Aggregate curves and paired method differences use the same five-seed
Student-t interval.

These are synthetic RGB image-domain stress tests, not simulations of scanner
physics or low-dose CT reconstruction. Their conclusions must therefore be
limited to the implemented corruptions. The recorded wall-clock time includes
data loading, preprocessing and inference in this implementation and is
hardware-specific.

## 5. Deep Ensemble

Deep Ensemble members use the same corrected outer split and matched Baseline
recipe. Five independently seeded complete ResNet-50 models are trained and
saved per outer split. Four combination rules are evaluated without retraining:
unweighted/validation-weighted Soft Voting and unweighted/validation-weighted
Hard Voting. The weighted rules use normalised inverse validation NLL. Test
labels are never used to choose weights.

Soft Voting averages member probability vectors. Hard Voting accumulates one
class vote per member; exact ties are resolved using the corresponding Soft
Voting probabilities to avoid class-index bias. Results are repeated over all
five corrected outer splits and summarised with paired Student-t intervals.

## 6. Reduced training data

For every corrected outer split, the validation and test partitions remain
fixed. A seeded per-class permutation of the training partition defines nested
20%, 50%, 60%, and 80% subsets; the previously completed full-data run is the
100% reference. The Baseline and MC Dropout checkpoints are retrained at every
fraction under the matched clean recipe. Five independently seeded
deterministic members are also retrained per fraction for the primary DE-WS
output. The final four-method comparison is Baseline, Baseline+TS, MC-50, and
DE-WS. Additional MC-single and TS outputs remain mechanistic ablations;
Temperature Scaling and MC sampling do not create additional training runs.

## 7. Matched inference timing

The Baseline, five-member Deep Ensemble, and MC-50 pipelines are timed
sequentially on the same GPU for each corrected outer split. Timing includes
data loading and preprocessing, excludes warm-up iterations, rotates method
order, and averages three repeats. Ratios are formed within split before
Student-t aggregation. Temperature Scaling requires no additional network
forward pass and is not timed as a separate model.

## 8. Deep Ensemble under corruption

The five saved member checkpoints for each corrected split receive the same
ordered test images and deterministic corruption suite as Baseline and
MC Dropout. Inverse-NLL weights are computed from clean validation predictions
and frozen. All four voting rules are exported; Weighted Soft Voting is the
primary point-estimate configuration. Robustness comparisons use paired change
from each method's own clean score.

## 9. Reproduction commands

From the project root:

```bash
python Code/scripts/build_clean_splits.py \
  --data-dir ChestCT-Scan \
  --output-dir data/clean_splits \
  --overwrite

sbatch Code/scripts/run_clean_repeated_experiments.sh

python Code/add_mc_temperature_scaling.py \
  --results-root results/clean_repeated \
  --seeds 42,43,44,45,46

python Code/summarize_repeated_experiments.py \
  --results-root results/clean_repeated \
  --expected-seeds 42,43,44,45,46

sbatch Code/scripts/run_clean_corruptions_array.sh
python Code/summarize_corruptions.py

sbatch --array=0-7%4 Code/scripts/run_deep_ensemble_gpu.sh
# Continue with 8-15, 16-23, and 24 after each slice completes.
python Code/summarize_deep_ensemble.py

sbatch --array=0-7%4 Code/scripts/run_reduced_train_fraction_gpu.sh
# Continue with 8-15 and 16-19 after each slice completes.
python Code/summarize_reduced_train_fraction.py

sbatch --array=0-4%4 Code/scripts/run_inference_benchmark_gpu.sh
python Code/summarize_inference_benchmark.py

sbatch --array=0-4%4 Code/scripts/run_deep_ensemble_corruptions_gpu.sh
python Code/summarize_deep_ensemble_corruptions.py

sbatch --array=0-7%4 Code/scripts/run_deep_ensemble_reduced_train_fraction_gpu.sh
# Continue in eight-task slices through 88-95, then submit 96-99.
python Code/summarize_primary_reduced_training.py
```
