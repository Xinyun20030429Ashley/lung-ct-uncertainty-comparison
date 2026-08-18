#!/usr/bin/env python
"""Aggregate repeated, nested reduced-training-data experiments."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_SPECS = {
    "baseline": ("baseline", "test_deterministic_metrics.json"),
    "baseline_ts": ("baseline", "test_temperature_scaled_metrics.json"),
    "mc_dropout_single": ("mc_dropout", "test_deterministic_metrics.json"),
    "mc_dropout_single_ts": (
        "mc_dropout",
        "test_temperature_scaled_metrics.json",
    ),
    "mc_dropout_mc": ("mc_dropout", "test_mc_metrics.json"),
    "mc_dropout_mc_ts": (
        "mc_dropout",
        "test_mc_temperature_scaled_metrics.json",
    ),
}

METHOD_LABELS = {
    "baseline": "Baseline",
    "baseline_ts": "Baseline+TS",
    "mc_dropout_single": "MC-single",
    "mc_dropout_single_ts": "MC-single+TS",
    "mc_dropout_mc": "MC-50",
    "mc_dropout_mc_ts": "MC-50+TS",
}

METRICS = ["accuracy", "macro_f1", "nll", "brier_score", "ece"]
METHOD_COMPARISONS = [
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
        default=Path("results/reduced_train_fraction"),
    )
    parser.add_argument(
        "--full-results-root",
        type=Path,
        default=Path("results/clean_repeated"),
        help="Existing matched 100%% clean-data runs.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--fractions", default="1.0,0.8,0.6,0.5,0.2")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def parse_numbers(spec: str, cast) -> List:
    normalised = spec.replace(":", " ").replace(",", " ")
    return [cast(value) for value in normalised.split()]


def read_json(path: Path) -> Dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def fraction_tag(fraction: float) -> str:
    return f"f{round(100.0 * fraction):02d}"


def run_root(
    results_root: Path,
    full_results_root: Path,
    seed: int,
    fraction: float,
) -> Path:
    if math.isclose(fraction, 1.0):
        return full_results_root / f"seed_{seed}"
    return results_root / f"seed_{seed}" / fraction_tag(fraction)


def history_seconds(run_dir: Path) -> float:
    path = run_dir / "history.csv"
    total = 0.0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row.get("epoch_seconds")
            if value not in (None, ""):
                total += float(value)
    return total


def prediction_identity(path: Path) -> Tuple[Tuple[str, str], ...]:
    with path.open(newline="", encoding="utf-8") as handle:
        return tuple((row["path"], row["label"]) for row in csv.DictReader(handle))


def train_count(run_dir: Path) -> int:
    counts = read_json(run_dir / "dataset_counts.json")["train"]
    return int(sum(int(value) for value in counts.values()))


def collect_rows(
    results_root: Path,
    full_results_root: Path,
    seeds: Sequence[int],
    fractions: Sequence[float],
) -> Tuple[List[Dict], List[Dict]]:
    rows: List[Dict] = []
    audit: List[Dict] = []
    for seed in seeds:
        reference_identity = None
        fraction_memberships = {}
        for fraction in sorted(fractions, reverse=True):
            root = run_root(results_root, full_results_root, seed, fraction)
            completion = root / ".paired_complete"
            if not completion.is_file():
                raise FileNotFoundError(f"Missing completed paired run: {completion}")

            baseline_dir = root / "baseline"
            mc_dir = root / "mc_dropout"
            baseline_config = read_json(baseline_dir / "config.json")
            mc_config = read_json(mc_dir / "config.json")
            if baseline_config["data_dir"] != mc_config["data_dir"]:
                raise RuntimeError(
                    f"Seed {seed}, fraction {fraction}: model data directories differ"
                )
            expected_fraction = 1.0 if math.isclose(fraction, 1.0) else fraction
            for config in (baseline_config, mc_config):
                configured = float(config.get("train_fraction", 1.0))
                if not math.isclose(configured, expected_fraction):
                    raise RuntimeError(
                        f"Seed {seed}: configured fraction {configured} != {fraction}"
                    )

            identity = prediction_identity(
                baseline_dir / "test_deterministic_predictions.csv"
            )
            if reference_identity is None:
                reference_identity = identity
            elif identity != reference_identity:
                raise RuntimeError(
                    f"Seed {seed}, fraction {fraction}: validation/test partition changed"
                )

            # Reconstruct membership from the saved config to verify nestedness.
            from src.chestct.data import ChestCTDataset

            dataset = ChestCTDataset(
                data_dir=baseline_config["data_dir"],
                split="train",
                fraction=None if math.isclose(fraction, 1.0) else fraction,
                subset_seed=int(baseline_config.get("subset_seed", seed)),
            )
            membership = {str(path) for path, _ in dataset.samples}
            fraction_memberships[fraction] = membership

            base_train_seconds = history_seconds(baseline_dir)
            mc_train_seconds = history_seconds(mc_dir)
            for method, (run_name, metrics_name) in METHOD_SPECS.items():
                run_dir = root / run_name
                metrics = read_json(run_dir / metrics_name)
                training_seconds = (
                    base_train_seconds if run_name == "baseline" else mc_train_seconds
                )
                rows.append(
                    {
                        "seed": seed,
                        "train_fraction": fraction,
                        "train_percent": 100.0 * fraction,
                        "train_image_count": train_count(run_dir),
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "training_seconds": training_seconds,
                        **{metric: float(metrics[metric]) for metric in METRICS},
                    }
                )

        ordered = sorted(fraction_memberships)
        nested = all(
            fraction_memberships[smaller].issubset(fraction_memberships[larger])
            for smaller, larger in zip(ordered, ordered[1:])
        )
        if not nested:
            raise RuntimeError(f"Seed {seed}: training subsets are not nested")
        audit.append(
            {
                "seed": seed,
                "fractions": ordered,
                "nested": True,
                "test_size": len(reference_identity or ()),
                "training_sizes": {
                    str(fraction): len(fraction_memberships[fraction])
                    for fraction in ordered
                },
            }
        )
    return rows, audit


def summarise(values: Iterable[float], confidence: float) -> Dict:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError("Cannot summarise an empty array")
    mean = float(array.mean())
    n = int(array.size)
    if n < 2:
        return {
            "n": n,
            "mean": mean,
            "sample_std": None,
            "ci_half_width": None,
            "ci_lower": None,
            "ci_upper": None,
        }
    from scipy.stats import t as student_t

    std = float(array.std(ddof=1))
    critical = float(student_t.ppf((1.0 + confidence) / 2.0, n - 1))
    half_width = critical * std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sample_std": std,
        "critical_value": critical,
        "ci_half_width": half_width,
        "ci_lower": mean - half_width,
        "ci_upper": mean + half_width,
    }


def aggregate_rows(rows: Sequence[Dict], confidence: float) -> List[Dict]:
    grouped = defaultdict(list)
    for row in rows:
        for metric in [*METRICS, "training_seconds", "train_image_count"]:
            grouped[(row["train_fraction"], row["method"], metric)].append(
                float(row[metric])
            )
    output = []
    for (fraction, method, metric), values in sorted(grouped.items()):
        stats = summarise(values, confidence)
        output.append(
            {
                "train_fraction": fraction,
                "train_percent": 100.0 * fraction,
                "method": method,
                "method_label": METHOD_LABELS[method],
                "metric": metric,
                **stats,
                "mean_ci": (
                    f"{stats['mean']:.6f} ± {stats['ci_half_width']:.6f}"
                    if stats["ci_half_width"] is not None
                    else f"{stats['mean']:.6f}"
                ),
            }
        )
    return output


def paired_rows(rows: Sequence[Dict], confidence: float) -> Tuple[List[Dict], List[Dict]]:
    lookup = {
        (int(row["seed"]), float(row["train_fraction"]), row["method"]): row
        for row in rows
    }
    per_seed = []
    seeds = sorted({int(row["seed"]) for row in rows})
    fractions = sorted({float(row["train_fraction"]) for row in rows})
    for seed in seeds:
        for fraction in fractions:
            for name, candidate, reference in METHOD_COMPARISONS:
                for metric in METRICS:
                    candidate_value = float(lookup[(seed, fraction, candidate)][metric])
                    reference_value = float(lookup[(seed, fraction, reference)][metric])
                    per_seed.append(
                        {
                            "seed": seed,
                            "train_fraction": fraction,
                            "comparison": name,
                            "candidate": candidate,
                            "reference": reference,
                            "metric": metric,
                            "difference": candidate_value - reference_value,
                        }
                    )
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[
            (row["train_fraction"], row["comparison"], row["candidate"], row["reference"], row["metric"])
        ].append(row["difference"])
    summary = []
    for key, values in sorted(grouped.items()):
        fraction, comparison, candidate, reference, metric = key
        summary.append(
            {
                "train_fraction": fraction,
                "comparison": comparison,
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return per_seed, summary


def degradation_rows(
    rows: Sequence[Dict], confidence: float
) -> Tuple[List[Dict], List[Dict]]:
    lookup = {
        (int(row["seed"]), float(row["train_fraction"]), row["method"]): row
        for row in rows
    }
    seeds = sorted({int(row["seed"]) for row in rows})
    methods = list(METHOD_SPECS)
    fractions = sorted(
        {float(row["train_fraction"]) for row in rows if row["train_fraction"] < 1.0}
    )
    per_seed = []
    for seed in seeds:
        for fraction in fractions:
            for method in methods:
                for metric in METRICS:
                    value = float(lookup[(seed, fraction, method)][metric])
                    full = float(lookup[(seed, 1.0, method)][metric])
                    per_seed.append(
                        {
                            "seed": seed,
                            "train_fraction": fraction,
                            "method": method,
                            "metric": metric,
                            "fraction_value": value,
                            "full_value": full,
                            "difference_from_full": value - full,
                        }
                    )
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[(row["train_fraction"], row["method"], row["metric"])].append(
            row["difference_from_full"]
        )
    summary = []
    for (fraction, method, metric), values in sorted(grouped.items()):
        summary.append(
            {
                "train_fraction": fraction,
                "method": method,
                "method_label": METHOD_LABELS[method],
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return per_seed, summary


def degradation_contrast_rows(
    rows: Sequence[Dict], confidence: float
) -> Tuple[List[Dict], List[Dict]]:
    """Compare paired degradation from 100% between two methods.

    The interaction is
    ``(candidate_fraction - candidate_full) -
    (reference_fraction - reference_full)``. For Accuracy, a positive value
    means the candidate retained performance better; for error metrics, a
    negative value means the candidate deteriorated less.
    """
    lookup = {
        (int(row["seed"]), float(row["train_fraction"]), row["method"]): row
        for row in rows
    }
    seeds = sorted({int(row["seed"]) for row in rows})
    fractions = sorted(
        {float(row["train_fraction"]) for row in rows if row["train_fraction"] < 1.0}
    )
    per_seed = []
    for seed in seeds:
        for fraction in fractions:
            for comparison, candidate, reference in METHOD_COMPARISONS:
                for metric in METRICS:
                    candidate_change = (
                        float(lookup[(seed, fraction, candidate)][metric])
                        - float(lookup[(seed, 1.0, candidate)][metric])
                    )
                    reference_change = (
                        float(lookup[(seed, fraction, reference)][metric])
                        - float(lookup[(seed, 1.0, reference)][metric])
                    )
                    per_seed.append(
                        {
                            "seed": seed,
                            "train_fraction": fraction,
                            "comparison": comparison,
                            "candidate": candidate,
                            "reference": reference,
                            "metric": metric,
                            "candidate_change_from_full": candidate_change,
                            "reference_change_from_full": reference_change,
                            "difference_in_degradation": (
                                candidate_change - reference_change
                            ),
                        }
                    )
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[
            (
                row["train_fraction"],
                row["comparison"],
                row["candidate"],
                row["reference"],
                row["metric"],
            )
        ].append(row["difference_in_degradation"])
    summary = []
    for key, values in sorted(grouped.items()):
        fraction, comparison, candidate, reference, metric = key
        summary.append(
            {
                "train_fraction": fraction,
                "comparison": comparison,
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return per_seed, summary


def plot_aggregate(aggregate: Sequence[Dict], output_dir: Path, dpi: int) -> None:
    lookup = {
        (row["method"], row["metric"], float(row["train_percent"])): row
        for row in aggregate
    }
    percents = sorted({float(row["train_percent"]) for row in aggregate})

    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    for method in ("baseline", "mc_dropout_single", "mc_dropout_mc"):
        values = [lookup[(method, "accuracy", percent)] for percent in percents]
        axis.errorbar(
            percents,
            [row["mean"] for row in values],
            yerr=[row["ci_half_width"] for row in values],
            marker="o",
            capsize=3,
            linewidth=1.8,
            label=METHOD_LABELS[method],
        )
    axis.set_xlabel("Training data retained (%)")
    axis.set_ylabel("Accuracy")
    axis.set_xticks(percents)
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "reduced_train_accuracy.png", dpi=dpi)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    for axis, metric, label in zip(
        axes,
        ("nll", "brier_score", "ece"),
        ("NLL", "Brier score", "ECE"),
    ):
        for method in METHOD_SPECS:
            values = [lookup[(method, metric, percent)] for percent in percents]
            axis.errorbar(
                percents,
                [row["mean"] for row in values],
                yerr=[row["ci_half_width"] for row in values],
                marker="o",
                capsize=2,
                linewidth=1.3,
                label=METHOD_LABELS[method],
            )
        axis.set_title(label)
        axis.set_xlabel("Training data retained (%)")
        axis.set_xticks(percents)
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("Metric value (lower is better)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "reduced_train_calibration.png", dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seeds = parse_numbers(args.seeds, int)
    fractions = parse_numbers(args.fractions, float)
    if 1.0 not in fractions:
        raise ValueError("Fractions must include 1.0 as the full-data reference")
    output_dir = args.output_dir or args.results_root / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, audit = collect_rows(
        args.results_root,
        args.full_results_root,
        seeds,
        fractions,
    )
    aggregate = aggregate_rows(rows, args.confidence)
    paired_per_seed, paired_summary = paired_rows(rows, args.confidence)
    degradation_per_seed, degradation_summary = degradation_rows(rows, args.confidence)
    degradation_contrast_per_seed, degradation_contrast_summary = (
        degradation_contrast_rows(rows, args.confidence)
    )

    per_seed_fields = [
        "seed",
        "train_fraction",
        "train_percent",
        "train_image_count",
        "method",
        "method_label",
        "training_seconds",
        *METRICS,
    ]
    stats_fields = [
        "train_fraction",
        "train_percent",
        "method",
        "method_label",
        "metric",
        "n",
        "mean",
        "sample_std",
        "critical_value",
        "ci_half_width",
        "ci_lower",
        "ci_upper",
        "mean_ci",
    ]
    write_csv(output_dir / "per_seed_metrics.csv", rows, per_seed_fields)
    write_csv(output_dir / "aggregate_metrics.csv", aggregate, stats_fields)
    write_csv(
        output_dir / "paired_method_differences_per_seed.csv",
        paired_per_seed,
        list(paired_per_seed[0]),
    )
    write_csv(
        output_dir / "paired_method_differences_summary.csv",
        paired_summary,
        list(paired_summary[0]),
    )
    write_csv(
        output_dir / "degradation_from_full_per_seed.csv",
        degradation_per_seed,
        list(degradation_per_seed[0]),
    )
    write_csv(
        output_dir / "degradation_from_full_summary.csv",
        degradation_summary,
        list(degradation_summary[0]),
    )
    write_csv(
        output_dir / "degradation_rate_contrasts_per_seed.csv",
        degradation_contrast_per_seed,
        list(degradation_contrast_per_seed[0]),
    )
    write_csv(
        output_dir / "degradation_rate_contrasts_summary.csv",
        degradation_contrast_summary,
        list(degradation_contrast_summary[0]),
    )
    plot_aggregate(aggregate, output_dir, args.dpi)
    write_json(
        output_dir / "summary.json",
        {
            "seeds": seeds,
            "fractions": fractions,
            "methods": METHOD_SPECS,
            "confidence": args.confidence,
            "ci_method": "two-sided Student-t",
            "subset_protocol": (
                "Per-class fixed random permutation; smaller fractions are prefixes "
                "of larger fractions. Validation and test partitions are unchanged."
            ),
            "audit": audit,
        },
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "per_seed_rows": len(rows),
                "aggregate_rows": len(aggregate),
                "nested_audit_passed": all(row["nested"] for row in audit),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
