# Clean paired repeated experiments

This workflow assumes that each split seed has already been materialised as:

```text
data/clean_splits/seed_<seed>/
  train/<class>/*
  valid/<class>/*
  test/<class>/*
```

The same seed directory is passed to both trained models. The matched default
recipe is AdamW, light augmentation, plateau scheduling, paper-style
fine-tuning, learning rate `1e-4`, and weight decay `1e-4`. Only dropout and
inference sampling are changed.

## Submit the five default paired seeds

Create the log directory before submission, then submit the array. The `%4`
limit keeps at most four one-GPU tasks active simultaneously.

```bash
mkdir -p Code/slurm_outputs
sbatch Code/scripts/run_clean_repeated_experiments.sh
```

To use a different seed list, override both the array range and the
colon-separated list. The number of array indices must match the number of
seeds.

```bash
sbatch --array=0-2%3 \
  --export=ALL,PAIRED_SEEDS=101:202:303 \
  Code/scripts/run_clean_repeated_experiments.sh
```

An interrupted seed is not silently mixed with old files. Inspect the partial
output first, then either move it aside or deliberately restart it in place:

```bash
sbatch --array=<index> \
  --export=ALL,RESTART_INCOMPLETE=1 \
  Code/scripts/run_clean_repeated_experiments.sh
```

No extra training is performed for Temperature Scaling. The baseline and
MC-single variants fit separate scalar temperatures on their validation logits.
MC-50 uses post-aggregation scaling of its validation predictive mean,
`softmax(log(mean_probs) / T)`. All MC variants reuse one dropout-trained
checkpoint.

For completed runs created before pooled MC-50 Temperature Scaling was added,
materialise the new artifacts without model inference:

```bash
python Code/add_mc_temperature_scaling.py \
  --results-root results/clean_repeated \
  --seeds 42,43,44,45,46
```

## Summarise completed seeds

The default statistical analysis uses a two-sided Student-t interval, which is
appropriate when the number of repeated seeds is small:

```bash
python Code/summarize_repeated_experiments.py \
  --results-root results/clean_repeated \
  --expected-seeds 42,43,44,45,46
```

To reproduce the supervisor's proposed `1.65 * s / sqrt(n)` half-width exactly:

```bash
python Code/summarize_repeated_experiments.py \
  --results-root results/clean_repeated \
  --expected-seeds 42,43,44,45,46 \
  --ci-method fixed \
  --critical-value 1.65
```

Outputs under `results/clean_repeated/summary/` include:

- `per_seed_metrics.csv`: global metrics for each method and seed;
- `per_seed_class_metrics.csv`: class precision, recall, F1, one-vs-rest ECE,
  one-vs-rest Brier and true-class NLL;
- `aggregate_metrics.csv`: Mean ± CI for global and classwise metrics;
- `paired_differences_per_seed.csv`: candidate-minus-reference differences for
  each paired seed;
- `paired_differences_summary.csv`: Mean ± CI of paired differences;
- `summary.json`: split/recipe validation record;
- `report.md`: compact report table and interpretation notes.
