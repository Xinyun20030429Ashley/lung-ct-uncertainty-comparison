#!/usr/bin/env python
"""Aggregate Deep Ensemble corruption results with matched Baseline and MC-50."""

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


METRICS = ("accuracy", "macro_f1", "nll", "brier_score", "ece")
CORRUPTIONS = (
    "gaussian_noise",
    "gaussian_blur",
    "contrast_reduction",
    "jpeg_compression",
)
DE_METHODS = (
    "unweighted_soft",
    "weighted_soft",
    "unweighted_hard",
    "weighted_hard",
)
METHOD_LABELS = {
    "baseline": "Baseline",
    "baseline_ts": "Baseline + TS",
    "mc_dropout_mc": "MC-50 Soft",
    "unweighted_soft": "DE unweighted Soft",
    "weighted_soft": "DE weighted Soft",
    "unweighted_hard": "DE unweighted Hard",
    "weighted_hard": "DE weighted Hard",
}
PLOT_METHODS = ("baseline", "baseline_ts", "mc_dropout_mc", "weighted_soft")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ensemble-root",
        type=Path,
        default=Path("results/deep_ensemble_corruptions"),
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path("results/clean_corruptions"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def parse_ints(spec: str) -> List[int]:
    return [int(value) for value in spec.replace(",", " ").split()]


def read_csv(path: Path) -> List[Dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def condition_key(row: Dict) -> Tuple[str, int, float]:
    parameter = row.get("corruption_parameter")
    return (
        str(row["corruption"]),
        int(row["severity"]),
        float(parameter) if parameter not in (None, "") else float("nan"),
    )


def standard_row(seed: int, method: str, row: Dict) -> Dict:
    return {
        "seed": seed,
        "method": method,
        "method_label": METHOD_LABELS[method],
        "corruption": row["corruption"],
        "severity": int(row["severity"]),
        "corruption_parameter": row.get("corruption_parameter"),
        **{metric: float(row[metric]) for metric in METRICS},
    }


def collect_rows(
    ensemble_root: Path,
    reference_root: Path,
    seeds: Sequence[int],
) -> List[Dict]:
    all_rows = []
    expected_conditions = None
    for seed in seeds:
        ensemble_path = ensemble_root / f"seed_{seed}" / "corruption_summary.csv"
        ensemble_rows = read_csv(ensemble_path)
        methods = {row["method"] for row in ensemble_rows}
        if methods != set(DE_METHODS):
            raise RuntimeError(
                f"{ensemble_path}: expected {DE_METHODS}, found {sorted(methods)}"
            )
        conditions = {
            (row["corruption"], int(row["severity"])) for row in ensemble_rows
        }
        if len(conditions) != 21:
            raise RuntimeError(f"{ensemble_path}: expected 21 conditions")
        if expected_conditions is None:
            expected_conditions = conditions
        elif conditions != expected_conditions:
            raise RuntimeError(f"{ensemble_path}: condition grid differs")
        all_rows.extend(
            standard_row(seed, row["method"], row) for row in ensemble_rows
        )

        reference_path = reference_root / f"seed_{seed}" / "corruption_summary.csv"
        for row in read_csv(reference_path):
            if row["method"] == "deterministic":
                all_rows.append(standard_row(seed, "baseline", row))
            elif row["method"] == "temperature_scaled":
                all_rows.append(standard_row(seed, "baseline_ts", row))
            elif row["method"] == "mc_dropout":
                all_rows.append(standard_row(seed, "mc_dropout_mc", row))

    expected_count = len(seeds) * 21 * (len(DE_METHODS) + 3)
    if len(all_rows) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} standard rows, found {len(all_rows)}"
        )
    return all_rows


def summarise(values: Iterable[float], confidence: float) -> Dict:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        raise ValueError("Cannot summarise empty values")
    mean = float(array.mean())
    n = int(len(array))
    if n < 2:
        return {
            "n": n,
            "mean": mean,
            "sample_std": None,
            "critical_value": None,
            "ci_half_width": None,
            "ci_lower": None,
            "ci_upper": None,
        }
    from scipy.stats import t as student_t

    sample_std = float(array.std(ddof=1))
    critical = float(student_t.ppf((1.0 + confidence) / 2.0, n - 1))
    half_width = critical * sample_std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sample_std": sample_std,
        "critical_value": critical,
        "ci_half_width": half_width,
        "ci_lower": mean - half_width,
        "ci_upper": mean + half_width,
    }


def aggregate_rows(rows: Sequence[Dict], confidence: float) -> List[Dict]:
    grouped = defaultdict(list)
    parameters = {}
    for row in rows:
        key = (row["method"], row["corruption"], int(row["severity"]))
        parameters[key] = row["corruption_parameter"]
        for metric in METRICS:
            grouped[(*key, metric)].append(float(row[metric]))
    output = []
    for (method, corruption, severity, metric), values in sorted(grouped.items()):
        output.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "corruption": corruption,
                "severity": severity,
                "corruption_parameter": parameters[(method, corruption, severity)],
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return output


def degradation(value: float, clean: float, metric: str) -> float:
    if metric in ("accuracy", "macro_f1"):
        return clean - value
    return value - clean


def paired_degradation_rows(
    rows: Sequence[Dict],
    confidence: float,
) -> Tuple[List[Dict], List[Dict]]:
    lookup = {
        (int(row["seed"]), row["method"], row["corruption"], int(row["severity"])): row
        for row in rows
    }
    seeds = sorted({int(row["seed"]) for row in rows})
    per_seed = []
    comparisons = (
        ("weighted_soft_minus_baseline", "weighted_soft", "baseline"),
        ("weighted_soft_minus_baseline_ts", "weighted_soft", "baseline_ts"),
        ("weighted_soft_minus_mc50", "weighted_soft", "mc_dropout_mc"),
    )
    for seed in seeds:
        for comparison, candidate, reference in comparisons:
            candidate_clean = lookup[(seed, candidate, "clean", 0)]
            reference_clean = lookup[(seed, reference, "clean", 0)]
            for corruption in CORRUPTIONS:
                for severity in range(1, 6):
                    candidate_row = lookup[(seed, candidate, corruption, severity)]
                    reference_row = lookup[(seed, reference, corruption, severity)]
                    for metric in METRICS:
                        candidate_degradation = degradation(
                            float(candidate_row[metric]),
                            float(candidate_clean[metric]),
                            metric,
                        )
                        reference_degradation = degradation(
                            float(reference_row[metric]),
                            float(reference_clean[metric]),
                            metric,
                        )
                        per_seed.append(
                            {
                                "seed": seed,
                                "comparison": comparison,
                                "candidate": candidate,
                                "reference": reference,
                                "corruption": corruption,
                                "severity": severity,
                                "metric": metric,
                                "candidate_degradation": candidate_degradation,
                                "reference_degradation": reference_degradation,
                                "difference_in_degradation": (
                                    candidate_degradation - reference_degradation
                                ),
                            }
                        )
    grouped = defaultdict(list)
    for row in per_seed:
        key = (
            row["comparison"],
            row["candidate"],
            row["reference"],
            row["corruption"],
            row["severity"],
            row["metric"],
        )
        grouped[key].append(row["difference_in_degradation"])
    summary = []
    for key, values in sorted(grouped.items()):
        comparison, candidate, reference, corruption, severity, metric = key
        summary.append(
            {
                "comparison": comparison,
                "candidate": candidate,
                "reference": reference,
                "corruption": corruption,
                "severity": severity,
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return per_seed, summary


def strongest_rows(aggregate: Sequence[Dict]) -> List[Dict]:
    lookup = {
        (
            row["method"],
            row["corruption"],
            int(row["severity"]),
            row["metric"],
        ): row
        for row in aggregate
    }
    output = []
    for corruption in CORRUPTIONS:
        for method in PLOT_METHODS:
            row = {
                "corruption": corruption,
                "severity": 5,
                "method": method,
                "method_label": METHOD_LABELS[method],
            }
            for metric in METRICS:
                source = lookup[(method, corruption, 5, metric)]
                row[f"{metric}_mean"] = source["mean"]
                row[f"{metric}_ci_half_width"] = source["ci_half_width"]
            output.append(row)
    return output


def plot_main_comparison(
    aggregate: Sequence[Dict],
    output_dir: Path,
    dpi: int,
) -> None:
    lookup = {
        (
            row["method"],
            row["corruption"],
            int(row["severity"]),
            row["metric"],
        ): row
        for row in aggregate
    }
    colors = {
        "baseline": "#6b7280",
        "baseline_ts": "#f58518",
        "mc_dropout_mc": "#4c78a8",
        "weighted_soft": "#54a24b",
    }
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    for column, corruption in enumerate(CORRUPTIONS):
        for row_index, metric in enumerate(("accuracy", "ece")):
            axis = axes[row_index, column]
            for method in PLOT_METHODS:
                values = [
                    lookup[(method, "clean", 0, metric)],
                    *[
                        lookup[(method, corruption, severity, metric)]
                        for severity in range(1, 6)
                    ],
                ]
                axis.errorbar(
                    range(6),
                    [row["mean"] for row in values],
                    yerr=[row["ci_half_width"] for row in values],
                    marker="o",
                    capsize=2,
                    linewidth=1.5,
                    color=colors[method],
                    label=METHOD_LABELS[method],
                )
            axis.set_title(corruption.replace("_", " "))
            axis.set_xticks(range(6))
            axis.grid(True, alpha=0.25)
            if column == 0:
                axis.set_ylabel("Accuracy" if metric == "accuracy" else "ECE")
            if row_index == 1:
                axis.set_xlabel("Severity (0 = clean)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(
        output_dir / "deep_ensemble_corruption_comparison.png",
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(fig)

    for metric in METRICS:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for axis, corruption in zip(axes.flat, CORRUPTIONS):
            for method in PLOT_METHODS:
                values = [
                    lookup[(method, "clean", 0, metric)],
                    *[
                        lookup[(method, corruption, severity, metric)]
                        for severity in range(1, 6)
                    ],
                ]
                axis.errorbar(
                    range(6),
                    [row["mean"] for row in values],
                    yerr=[row["ci_half_width"] for row in values],
                    marker="o",
                    capsize=2,
                    linewidth=1.4,
                    color=colors[method],
                    label=METHOD_LABELS[method],
                )
            axis.set_title(corruption.replace("_", " "))
            axis.set_xticks(range(6))
            axis.set_xlabel("Severity (0 = clean)")
            axis.set_ylabel(metric.replace("_", " ").title())
            axis.grid(True, alpha=0.25)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=4,
            bbox_to_anchor=(0.5, -0.01),
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(
            output_dir / f"primary_corruption_{metric}.png",
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    args = parse_args()
    seeds = parse_ints(args.seeds)
    output_dir = args.output_dir or args.ensemble_root / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(args.ensemble_root, args.reference_root, seeds)
    aggregate = aggregate_rows(rows, args.confidence)
    paired_per_seed, paired_summary = paired_degradation_rows(
        rows, args.confidence
    )
    strongest = strongest_rows(aggregate)

    write_csv(
        output_dir / "per_seed_metrics.csv",
        rows,
        [
            "seed",
            "method",
            "method_label",
            "corruption",
            "severity",
            "corruption_parameter",
            *METRICS,
        ],
    )
    write_csv(
        output_dir / "mean_t_ci.csv",
        aggregate,
        [
            "method",
            "method_label",
            "corruption",
            "severity",
            "corruption_parameter",
            "metric",
            "n",
            "mean",
            "sample_std",
            "critical_value",
            "ci_half_width",
            "ci_lower",
            "ci_upper",
        ],
    )
    write_csv(
        output_dir / "paired_degradation_per_seed.csv",
        paired_per_seed,
        list(paired_per_seed[0]),
    )
    write_csv(
        output_dir / "paired_degradation_t_ci.csv",
        paired_summary,
        list(paired_summary[0]),
    )
    write_csv(
        output_dir / "severity_5_main_methods.csv",
        strongest,
        list(strongest[0]),
    )
    plot_main_comparison(aggregate, output_dir, args.dpi)
    write_json(
        output_dir / "summary.json",
        {
            "seeds": seeds,
            "confidence": args.confidence,
            "ci_method": "two-sided Student-t",
            "methods": list(METHOD_LABELS),
            "primary_ensemble_method": "weighted_soft",
            "weight_source": "clean validation NLL only",
            "test_labels_used_for_weighting": False,
            "conditions_per_method": 21,
        },
    )
    print(json.dumps({"output_dir": str(output_dir), "rows": len(rows)}))


if __name__ == "__main__":
    main()
