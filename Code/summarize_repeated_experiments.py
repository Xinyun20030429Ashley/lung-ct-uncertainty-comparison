#!/usr/bin/env python
"""Summarise matched, repeated clean-split experiments.

The runner trains two models per seed.  This script exposes six evaluation
methods without pretending that post-hoc calibration is a separate training
run:

* baseline: deterministic ResNet-50;
* baseline_ts: the same baseline after validation-fitted Temperature Scaling;
* mc_dropout_single: one deterministic pass through the dropout-trained model;
* mc_dropout_single_ts: that single-pass prediction after validation-fitted
  Temperature Scaling;
* mc_dropout_mc: the mean of stochastic MC-Dropout passes;
* mc_dropout_mc_ts: that MC predictive distribution after its own
  validation-fitted Temperature Scaling.

It verifies the paired design, computes multiclass and one-vs-rest classwise
metrics, and reports both method-level intervals and paired seed differences.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


CLASS_NAMES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]

METHOD_SPECS = {
    "baseline": {
        "run": "baseline",
        "metrics": "test_deterministic_metrics.json",
        "predictions": "test_deterministic_predictions.csv",
    },
    "baseline_ts": {
        "run": "baseline",
        "metrics": "test_temperature_scaled_metrics.json",
        "predictions": "test_temperature_scaled_predictions.csv",
    },
    "mc_dropout_single": {
        "run": "mc_dropout",
        "metrics": "test_deterministic_metrics.json",
        "predictions": "test_deterministic_predictions.csv",
    },
    "mc_dropout_single_ts": {
        "run": "mc_dropout",
        "metrics": "test_temperature_scaled_metrics.json",
        "predictions": "test_temperature_scaled_predictions.csv",
    },
    "mc_dropout_mc": {
        "run": "mc_dropout",
        "metrics": "test_mc_metrics.json",
        "predictions": "test_mc_predictions.csv",
    },
    "mc_dropout_mc_ts": {
        "run": "mc_dropout",
        "metrics": "test_mc_temperature_scaled_metrics.json",
        "predictions": "test_mc_temperature_scaled_predictions.csv",
    },
}

MATCHED_CONFIG_FIELDS = [
    "data_dir",
    "weights",
    "preprocess",
    "image_size",
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "optimizer",
    "scheduler",
    "label_smoothing",
    "class_weights",
    "augment",
    "patience",
    "n_bins",
    "target_auto_accuracy",
    "freeze_strategy",
    "num_workers",
    "seed",
    "deterministic",
    "limit_per_class",
    "device",
    "skip_train",
    "checkpoint",
]

OVERALL_METRICS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "nll",
    "brier_score",
    "ece",
]

CLASS_METRICS = [
    "precision",
    "recall",
    "f1",
    "support",
    "one_vs_rest_ece",
    "one_vs_rest_brier",
    "true_class_nll",
]

PAIRED_COMPARISONS = [
    ("baseline_ts_minus_baseline", "baseline_ts", "baseline"),
    ("mc_single_minus_baseline", "mc_dropout_single", "baseline"),
    (
        "mc_single_ts_minus_mc_single",
        "mc_dropout_single_ts",
        "mc_dropout_single",
    ),
    ("mc_sampling_minus_mc_single", "mc_dropout_mc", "mc_dropout_single"),
    ("mc_mc_ts_minus_mc_mc", "mc_dropout_mc_ts", "mc_dropout_mc"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/clean_repeated"),
        help="Directory containing seed_<seed>/{baseline,mc_dropout}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Summary output directory (default: <results-root>/summary).",
    )
    parser.add_argument(
        "--expected-seeds",
        default=None,
        help="Optional comma/colon/space-separated seed list; missing seeds are errors by default.",
    )
    parser.add_argument(
        "--ci-method",
        choices=["t", "normal", "fixed"],
        default="t",
        help="Critical value source. Use fixed with --critical-value 1.65 for the supervisor formula.",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument(
        "--critical-value",
        type=float,
        default=1.65,
        help="Critical value used only by --ci-method fixed.",
    )
    parser.add_argument("--classwise-n-bins", type=int, default=15)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Skip missing runs instead of failing; fairness mismatches remain errors.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_seed_list(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    normalized = value.replace(",", " ").replace(":", " ")
    seeds = [int(token) for token in normalized.split()]
    if not seeds:
        raise ValueError("--expected-seeds was provided but empty")
    if len(seeds) != len(set(seeds)):
        raise ValueError("--expected-seeds contains duplicate values")
    return seeds


def discover_seeds(results_root: Path) -> List[int]:
    seeds = []
    for path in results_root.glob("seed_*"):
        if not path.is_dir():
            continue
        suffix = path.name[len("seed_") :]
        if suffix.isdigit():
            seeds.append(int(suffix))
    return sorted(set(seeds))


def values_equal(left, right) -> bool:
    if isinstance(left, float) or isinstance(right, float):
        try:
            return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    return left == right


def validate_paired_recipe(seed_dir: Path, seed: int) -> Dict:
    baseline_dir = seed_dir / "baseline"
    mc_dir = seed_dir / "mc_dropout"
    baseline_config = read_json(baseline_dir / "config.json")
    mc_config = read_json(mc_dir / "config.json")
    baseline_counts = read_json(baseline_dir / "dataset_counts.json")
    mc_counts = read_json(mc_dir / "dataset_counts.json")

    errors = []
    if baseline_config.get("model") != "resnet50":
        errors.append(f"baseline model is {baseline_config.get('model')!r}, expected 'resnet50'")
    if mc_config.get("model") != "resnet50_mc_dropout":
        errors.append(
            f"MC model is {mc_config.get('model')!r}, expected 'resnet50_mc_dropout'"
        )
    if int(baseline_config.get("mc_passes", -1)) != 1:
        errors.append("baseline mc_passes is not 1")
    if int(mc_config.get("mc_passes", -1)) <= 1:
        errors.append("MC model mc_passes must be greater than 1")
    if baseline_config.get("skip_train") or mc_config.get("skip_train"):
        errors.append("paired repeated experiments must train both models")
    if baseline_config.get("checkpoint") is not None or mc_config.get("checkpoint") is not None:
        errors.append("paired repeated experiments must not start from experiment checkpoints")
    if baseline_config.get("limit_per_class") is not None or mc_config.get("limit_per_class") is not None:
        errors.append("limit_per_class must be unset for full repeated experiments")
    if int(baseline_config.get("seed", -1)) != seed:
        errors.append("baseline config seed does not match its seed directory")
    if int(mc_config.get("seed", -1)) != seed:
        errors.append("MC config seed does not match its seed directory")

    mismatches = {}
    for field in MATCHED_CONFIG_FIELDS:
        left = baseline_config.get(field)
        right = mc_config.get(field)
        if not values_equal(left, right):
            mismatches[field] = {"baseline": left, "mc_dropout": right}
    if mismatches:
        errors.append(f"matched recipe differs in fields: {', '.join(sorted(mismatches))}")
    if baseline_counts != mc_counts:
        errors.append("dataset_counts.json differs between the paired models")

    return {
        "seed": seed,
        "valid": not errors,
        "errors": errors,
        "config_mismatches": mismatches,
        "data_dir": baseline_config.get("data_dir"),
        "dataset_counts": baseline_counts,
    }


def required_paths(seed_dir: Path) -> List[Path]:
    paths = []
    for run_name in ("baseline", "mc_dropout"):
        paths.extend(
            [
                seed_dir / run_name / "config.json",
                seed_dir / run_name / "dataset_counts.json",
            ]
        )
    for spec in METHOD_SPECS.values():
        run_dir = seed_dir / spec["run"]
        paths.append(run_dir / spec["metrics"])
        paths.append(run_dir / spec["predictions"])
    return paths


def load_predictions(path: Path) -> Tuple[List[str], List[str], np.ndarray]:
    paths: List[str] = []
    labels: List[str] = []
    probabilities: List[List[float]] = []
    prob_fields = [f"prob_{name}" for name in CLASS_NAMES]
    seen = set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in ["path", "label", *prob_fields] if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path}: missing prediction fields {missing}")
        for row in reader:
            image_path = row["path"]
            if image_path in seen:
                raise ValueError(f"{path}: duplicate prediction path {image_path}")
            if row["label"] not in CLASS_NAMES:
                raise ValueError(f"{path}: unknown label {row['label']!r}")
            seen.add(image_path)
            paths.append(image_path)
            labels.append(row["label"])
            probabilities.append([float(row[field]) for field in prob_fields])

    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(CLASS_NAMES) or probs.shape[0] == 0:
        raise ValueError(f"{path}: invalid probability array shape {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError(f"{path}: probabilities contain non-finite values")
    if np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
        raise ValueError(f"{path}: probabilities are outside [0, 1]")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4, rtol=0.0):
        raise ValueError(f"{path}: class probabilities do not sum to one")
    return paths, labels, probs


def classwise_calibration_error(probabilities: np.ndarray, targets: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        left, right = edges[index], edges[index + 1]
        if index == n_bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        if not np.any(mask):
            continue
        observed_frequency = float(targets[mask].mean())
        mean_probability = float(probabilities[mask].mean())
        ece += float(mask.mean()) * abs(observed_frequency - mean_probability)
    return float(ece)


def extract_overall_metrics(metrics: Dict) -> Dict[str, float]:
    report = metrics["classification_report"]
    macro = report["macro avg"]
    weighted = report["weighted avg"]
    return {
        "accuracy": float(metrics["accuracy"]),
        "macro_precision": float(macro["precision"]),
        "macro_recall": float(macro["recall"]),
        "macro_f1": float(macro["f1-score"]),
        "weighted_precision": float(weighted["precision"]),
        "weighted_recall": float(weighted["recall"]),
        "weighted_f1": float(weighted["f1-score"]),
        "nll": float(metrics["nll"]),
        "brier_score": float(metrics["brier_score"]),
        "ece": float(metrics["ece"]),
    }


def extract_class_metrics(
    metrics: Dict,
    labels: Sequence[str],
    probs: np.ndarray,
    n_bins: int,
) -> List[Dict[str, float]]:
    report = metrics["classification_report"]
    labels_array = np.asarray(labels)
    rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        targets = (labels_array == class_name).astype(np.float64)
        class_probs = np.clip(probs[:, class_index], 1e-12, 1.0 - 1e-12)
        true_class_nll = float(-np.mean(np.log(class_probs[targets == 1.0])))
        persisted = metrics.get("classwise_calibration", {}).get(class_name, {})
        one_vs_rest_ece = persisted.get("one_vs_rest_ece")
        if one_vs_rest_ece is None:
            one_vs_rest_ece = classwise_calibration_error(class_probs, targets, n_bins)
        one_vs_rest_brier = persisted.get("one_vs_rest_brier")
        if one_vs_rest_brier is None:
            one_vs_rest_brier = float(np.mean((class_probs - targets) ** 2))
        persisted_true_class_nll = persisted.get("true_class_nll")
        if persisted_true_class_nll is not None:
            true_class_nll = float(persisted_true_class_nll)
        class_report = report[class_name]
        rows.append(
            {
                "class_name": class_name,
                "precision": float(class_report["precision"]),
                "recall": float(class_report["recall"]),
                "f1": float(class_report["f1-score"]),
                "support": float(class_report["support"]),
                "one_vs_rest_ece": float(one_vs_rest_ece),
                "one_vs_rest_brier": float(one_vs_rest_brier),
                "true_class_nll": true_class_nll,
            }
        )
    return rows


def critical_value(method: str, confidence: float, degrees_freedom: int, fixed: float) -> float:
    if method == "fixed":
        return float(fixed)
    quantile = (1.0 + confidence) / 2.0
    if method == "normal":
        return float(NormalDist().inv_cdf(quantile))
    try:
        from scipy.stats import t as student_t
    except ImportError as exc:
        raise RuntimeError(
            "Student-t intervals require scipy (normally installed with scikit-learn). "
            "Use --ci-method normal or fixed if scipy is unavailable."
        ) from exc
    return float(student_t.ppf(quantile, degrees_freedom))


def summarise_values(
    values: Iterable[float], method: str, confidence: float, fixed: float
) -> Dict[str, Optional[float]]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    n = int(array.size)
    if n == 0:
        raise ValueError("Cannot summarise an empty set of values")
    mean = float(array.mean())
    if n < 2:
        return {
            "n": n,
            "mean": mean,
            "sample_std": None,
            "standard_error": None,
            "critical_value": None,
            "ci_half_width": None,
            "ci_lower": None,
            "ci_upper": None,
        }
    sample_std = float(array.std(ddof=1))
    standard_error = sample_std / math.sqrt(n)
    crit = critical_value(method, confidence, n - 1, fixed)
    half_width = crit * standard_error
    return {
        "n": n,
        "mean": mean,
        "sample_std": sample_std,
        "standard_error": standard_error,
        "critical_value": crit,
        "ci_half_width": half_width,
        "ci_lower": mean - half_width,
        "ci_upper": mean + half_width,
    }


def formatted_interval(stats: Dict[str, Optional[float]]) -> str:
    if stats["ci_half_width"] is None:
        return f"{stats['mean']:.6f} (CI unavailable; n=1)"
    return f"{stats['mean']:.6f} ± {stats['ci_half_width']:.6f}"


def aggregate_rows(
    per_seed_rows: Sequence[Dict],
    per_class_rows: Sequence[Dict],
    method: str,
    confidence: float,
    fixed: float,
) -> List[Dict]:
    aggregate = []
    by_method: Dict[str, List[Dict]] = defaultdict(list)
    for row in per_seed_rows:
        by_method[row["method"]].append(row)
    for method_name in METHOD_SPECS:
        for metric in OVERALL_METRICS:
            values = [row[metric] for row in by_method.get(method_name, [])]
            if not values:
                continue
            stats = summarise_values(values, method, confidence, fixed)
            aggregate.append(
                {
                    "scope": "overall",
                    "method": method_name,
                    "class_name": "",
                    "metric": metric,
                    **stats,
                    "ci_method": method,
                    "confidence": None if method == "fixed" else confidence,
                    "mean_ci": formatted_interval(stats),
                }
            )

    by_method_class: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for row in per_class_rows:
        by_method_class[(row["method"], row["class_name"])].append(row)
    for method_name in METHOD_SPECS:
        for class_name in CLASS_NAMES:
            rows = by_method_class.get((method_name, class_name), [])
            if not rows:
                continue
            for metric in CLASS_METRICS:
                stats = summarise_values([row[metric] for row in rows], method, confidence, fixed)
                aggregate.append(
                    {
                        "scope": "class",
                        "method": method_name,
                        "class_name": class_name,
                        "metric": metric,
                        **stats,
                        "ci_method": method,
                        "confidence": None if method == "fixed" else confidence,
                        "mean_ci": formatted_interval(stats),
                    }
                )
    return aggregate


def paired_difference_rows(per_seed_rows: Sequence[Dict]) -> List[Dict]:
    lookup = {(int(row["seed"]), row["method"]): row for row in per_seed_rows}
    seeds = sorted({int(row["seed"]) for row in per_seed_rows})
    output = []
    for comparison, candidate, reference in PAIRED_COMPARISONS:
        for seed in seeds:
            candidate_row = lookup.get((seed, candidate))
            reference_row = lookup.get((seed, reference))
            if candidate_row is None or reference_row is None:
                continue
            for metric in OVERALL_METRICS:
                candidate_value = float(candidate_row[metric])
                reference_value = float(reference_row[metric])
                output.append(
                    {
                        "seed": seed,
                        "comparison": comparison,
                        "candidate": candidate,
                        "reference": reference,
                        "metric": metric,
                        "candidate_value": candidate_value,
                        "reference_value": reference_value,
                        "difference": candidate_value - reference_value,
                    }
                )
    return output


def aggregate_paired_differences(
    rows: Sequence[Dict], method: str, confidence: float, fixed: float
) -> List[Dict]:
    groups: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
    for row in rows:
        key = (row["comparison"], row["candidate"], row["reference"], row["metric"])
        groups[key].append(float(row["difference"]))
    output = []
    for key in sorted(groups):
        comparison, candidate, reference, metric_name = key
        stats = summarise_values(groups[key], method, confidence, fixed)
        output.append(
            {
                "comparison": comparison,
                "candidate": candidate,
                "reference": reference,
                "metric": metric_name,
                **stats,
                "ci_method": method,
                "confidence": None if method == "fixed" else confidence,
                "mean_difference_ci": formatted_interval(stats),
            }
        )
    return output


def make_markdown_report(
    aggregate: Sequence[Dict],
    paired_summary: Sequence[Dict],
    seeds: Sequence[int],
    ci_method: str,
    confidence: float,
    critical: float,
) -> str:
    aggregate_lookup = {
        (row["scope"], row["method"], row["class_name"], row["metric"]): row
        for row in aggregate
    }
    paired_lookup = {(row["comparison"], row["metric"]): row for row in paired_summary}
    if ci_method == "fixed":
        interval_description = (
            f"Intervals use the configured fixed critical-value multiplier "
            f"{critical:.4g}; no confidence level is implied."
        )
        entry_description = "Each entry is mean ± fixed-multiplier half-width across paired seeds."
    else:
        interval_description = (
            f"Intervals use `{ci_method}` with two-sided confidence {confidence:.1%}."
        )
        entry_description = "Each entry is mean ± two-sided CI half-width across paired seeds."

    lines = [
        "# Clean repeated experiment summary",
        "",
        f"Included paired seeds: {', '.join(str(seed) for seed in seeds)}.",
        "",
        interval_description,
        "",
        entry_description,
        "",
        "## Overall test metrics",
        "",
        "| Method | Accuracy | Macro-F1 | NLL | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method_name in METHOD_SPECS:
        values = []
        for metric_name in ("accuracy", "macro_f1", "nll", "brier_score", "ece"):
            row = aggregate_lookup.get(("overall", method_name, "", metric_name))
            values.append(row["mean_ci"] if row else "NA")
        lines.append(f"| {method_name} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## Paired differences",
            "",
            "Differences are candidate minus reference for the same seed. For NLL, Brier and ECE, negative is better; for accuracy and Macro-F1, positive is better.",
            "",
            "| Comparison | Accuracy difference | Macro-F1 difference | NLL difference | Brier difference | ECE difference |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparison, _, _ in PAIRED_COMPARISONS:
        values = []
        for metric_name in ("accuracy", "macro_f1", "nll", "brier_score", "ece"):
            row = paired_lookup.get((comparison, metric_name))
            values.append(row["mean_difference_ci"] if row else "NA")
        lines.append(f"| {comparison} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- `baseline_ts` reuses the baseline checkpoint and applies a temperature fitted on baseline validation predictions; it is not an independently trained model.",
            "- All four `mc_dropout_*` methods reuse the same dropout-trained checkpoint. The single-pass and MC predictive distributions are calibrated separately on their corresponding validation predictions.",
            "- `mc_single_ts_minus_mc_single` and `mc_mc_ts_minus_mc_mc` isolate post-hoc calibration for a fixed checkpoint and inference signal.",
            "- `mc_sampling_minus_mc_single` isolates the change from one deterministic pass to repeated stochastic sampling before calibration.",
            "- `mc_single_minus_baseline` is a matched-training contrast between separately trained architectures, not an isolated inference-time intervention.",
            "- A direct `mc_dropout_mc_ts` versus `mc_dropout_single_ts` deployment comparison is intentionally omitted from the primary controlled contrasts because both the sampling procedure and fitted temperature change.",
            "- Method comparisons should use the paired-difference intervals, because all methods share the split seed.",
            "- Class-level precision, recall, F1, one-vs-rest ECE/Brier and true-class NLL are in `aggregate_metrics.csv`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must be between 0 and 1")
    if args.critical_value <= 0.0:
        raise ValueError("--critical-value must be positive")
    if args.classwise_n_bins < 2:
        raise ValueError("--classwise-n-bins must be at least 2")

    results_root = args.results_root.resolve()
    output_dir = (args.output_dir or results_root / "summary").resolve()
    expected_seeds = parse_seed_list(args.expected_seeds)
    discovered_seeds = discover_seeds(results_root)
    seeds = expected_seeds if expected_seeds is not None else discovered_seeds
    if not seeds:
        raise RuntimeError(f"No seed_<integer> directories found under {results_root}")

    missing_seed_dirs = [seed for seed in seeds if not (results_root / f"seed_{seed}").is_dir()]
    if missing_seed_dirs and not args.allow_incomplete:
        raise FileNotFoundError(f"Missing expected seed directories: {missing_seed_dirs}")

    validation = []
    per_seed_rows = []
    per_class_rows = []
    included_seeds = []
    skipped = {}

    for seed in seeds:
        seed_dir = results_root / f"seed_{seed}"
        if not seed_dir.is_dir():
            skipped[str(seed)] = ["seed directory is missing"]
            continue
        missing = [str(path) for path in required_paths(seed_dir) if not path.is_file()]
        if missing:
            if not args.allow_incomplete:
                raise FileNotFoundError(
                    f"Seed {seed} is incomplete; missing files:\n" + "\n".join(missing)
                )
            skipped[str(seed)] = missing
            continue

        pair_validation = validate_paired_recipe(seed_dir, seed)
        validation.append(pair_validation)
        if not pair_validation["valid"]:
            raise RuntimeError(
                f"Seed {seed} violates the matched recipe: " + "; ".join(pair_validation["errors"])
            )

        reference_paths = None
        reference_labels = None
        for method_name, spec in METHOD_SPECS.items():
            run_dir = seed_dir / spec["run"]
            metrics = read_json(run_dir / spec["metrics"])
            image_paths, labels, probs = load_predictions(run_dir / spec["predictions"])
            if reference_paths is None:
                reference_paths = image_paths
                reference_labels = labels
            elif image_paths != reference_paths or labels != reference_labels:
                raise RuntimeError(
                    f"Seed {seed}, method {method_name}: test paths/labels differ from baseline"
                )

            overall = extract_overall_metrics(metrics)
            per_seed_rows.append(
                {
                    "seed": seed,
                    "method": method_name,
                    "test_size": len(labels),
                    "data_dir": pair_validation["data_dir"],
                    **overall,
                }
            )
            for class_row in extract_class_metrics(
                metrics, labels, probs, n_bins=args.classwise_n_bins
            ):
                per_class_rows.append({"seed": seed, "method": method_name, **class_row})
        included_seeds.append(seed)

    if not included_seeds:
        raise RuntimeError("No complete paired seeds were available to summarise")

    aggregate = aggregate_rows(
        per_seed_rows,
        per_class_rows,
        args.ci_method,
        args.confidence,
        args.critical_value,
    )
    paired_rows = paired_difference_rows(per_seed_rows)
    paired_summary = aggregate_paired_differences(
        paired_rows,
        args.ci_method,
        args.confidence,
        args.critical_value,
    )

    overall_fields = ["seed", "method", "test_size", "data_dir", *OVERALL_METRICS]
    class_fields = ["seed", "method", "class_name", *CLASS_METRICS]
    stats_fields = [
        "scope",
        "method",
        "class_name",
        "metric",
        "n",
        "mean",
        "sample_std",
        "standard_error",
        "ci_method",
        "confidence",
        "critical_value",
        "ci_half_width",
        "ci_lower",
        "ci_upper",
        "mean_ci",
    ]
    paired_fields = [
        "seed",
        "comparison",
        "candidate",
        "reference",
        "metric",
        "candidate_value",
        "reference_value",
        "difference",
    ]
    paired_summary_fields = [
        "comparison",
        "candidate",
        "reference",
        "metric",
        "n",
        "mean",
        "sample_std",
        "standard_error",
        "ci_method",
        "confidence",
        "critical_value",
        "ci_half_width",
        "ci_lower",
        "ci_upper",
        "mean_difference_ci",
    ]

    write_csv(output_dir / "per_seed_metrics.csv", per_seed_rows, overall_fields)
    write_csv(output_dir / "per_seed_class_metrics.csv", per_class_rows, class_fields)
    write_csv(output_dir / "aggregate_metrics.csv", aggregate, stats_fields)
    write_csv(output_dir / "paired_differences_per_seed.csv", paired_rows, paired_fields)
    write_csv(
        output_dir / "paired_differences_summary.csv", paired_summary, paired_summary_fields
    )
    summary_payload = {
        "results_root": str(results_root),
        "included_seeds": included_seeds,
        "expected_seeds": expected_seeds,
        "skipped_seeds": skipped,
        "ci": {
            "method": args.ci_method,
            "confidence": None if args.ci_method == "fixed" else args.confidence,
            "fixed_critical_value": (
                args.critical_value if args.ci_method == "fixed" else None
            ),
            "formula": "mean +/- critical_value * sample_std / sqrt(n)",
        },
        "methods": METHOD_SPECS,
        "paired_recipe_validation": validation,
    }
    write_json(output_dir / "summary.json", summary_payload)
    report = make_markdown_report(
        aggregate,
        paired_summary,
        included_seeds,
        args.ci_method,
        args.confidence,
        args.critical_value,
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "included_seeds": included_seeds,
                "ci_method": args.ci_method,
                "confidence": None if args.ci_method == "fixed" else args.confidence,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
