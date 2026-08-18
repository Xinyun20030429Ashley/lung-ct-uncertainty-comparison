#!/usr/bin/env python
"""Build the unified clean/reduced-data comparison for the four primary methods.

The methods are Baseline, Baseline+Temperature Scaling, MC-50, and five-member
Deep Ensemble Weighted Soft Voting (DE-WS). Validation and test partitions stay
fixed while the nested training fraction changes.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("baseline", "baseline_ts", "mc_dropout_mc", "deep_ensemble_ws")
METHOD_LABELS = {
    "baseline": "Baseline",
    "baseline_ts": "Baseline + TS",
    "mc_dropout_mc": "MC-50",
    "deep_ensemble_ws": "DE-WS",
}
METRICS = ("accuracy", "macro_f1", "nll", "brier_score", "ece")
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "nll": "NLL",
    "brier_score": "Brier score",
    "ece": "ECE",
}
FRACTION_TAGS = {100.0: None, 80.0: "f80", 60.0: "f60", 50.0: "f50", 20.0: "f20"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ensemble-root",
        type=Path,
        default=Path("results/deep_ensemble_reduced_train_fraction"),
    )
    parser.add_argument(
        "--full-ensemble-root",
        type=Path,
        default=Path("results/deep_ensemble"),
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path("results/reduced_train_fraction"),
    )
    parser.add_argument(
        "--full-reference-root",
        type=Path,
        default=Path("results/clean_repeated"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--member-seeds", default="101,102,103,104,105")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def parse_ints(spec: str) -> List[int]:
    return [int(value) for value in spec.replace(",", " ").split()]


def read_json(path: Path) -> Dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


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


def metric_values(metrics: Dict) -> Dict[str, float]:
    return {metric: float(metrics[metric]) for metric in METRICS}


def validate_member_grid(
    member_dirs: Sequence[Path],
    split_seed: int,
    member_seeds: Sequence[int],
    train_percent: float,
) -> None:
    reference = None
    manifest = None
    for member_dir, member_seed in zip(member_dirs, member_seeds):
        if not (member_dir / ".complete").is_file():
            raise FileNotFoundError(f"Incomplete Deep Ensemble member: {member_dir}")
        config = read_json(member_dir / "config.json")
        if int(config["seed"]) != member_seed:
            raise RuntimeError(f"{member_dir}: incorrect member seed")
        expected_fraction = train_percent / 100.0
        if not math.isclose(float(config.get("train_fraction", 1.0)), expected_fraction):
            raise RuntimeError(f"{member_dir}: incorrect training fraction")
        if (
            train_percent < 100.0
            and int(config.get("subset_seed", split_seed)) != split_seed
        ):
            raise RuntimeError(f"{member_dir}: subset seed differs from the outer split")
        controlled = {
            key: config.get(key)
            for key in (
                "data_dir",
                "model",
                "weights",
                "preprocess",
                "image_size",
                "epochs",
                "batch_size",
                "lr",
                "weight_decay",
                "optimizer",
                "scheduler",
                "augment",
                "class_weights",
                "label_smoothing",
                "patience",
                "freeze_strategy",
                "train_fraction",
                "subset_seed",
            )
        }
        if reference is None:
            reference = controlled
        elif controlled != reference:
            raise RuntimeError(f"{member_dir}: member training recipe differs")
        current_manifest = (member_dir / "split_manifest.sha256").read_text()
        if manifest is None:
            manifest = current_manifest
        elif current_manifest != manifest:
            raise RuntimeError(f"{member_dir}: split manifest differs")


def combine_ensemble(
    code_dir: Path,
    member_dirs: Sequence[Path],
    output_dir: Path,
    n_bins: int,
) -> Dict:
    command = [
        sys.executable,
        str(code_dir / "evaluate_deep_ensemble.py"),
        "--run-dirs",
        *[str(path) for path in member_dirs],
        "--output-dir",
        str(output_dir),
        "--weight-metric",
        "inverse_nll",
        "--n-bins",
        str(n_bins),
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"Deep Ensemble combination failed:\n{completed.stdout}\n{completed.stderr}"
        )
    summary = read_json(output_dir / "ensemble_summary.json")
    if summary.get("leakage_control") is None:
        raise RuntimeError("Ensemble summary does not document validation-only weights")
    return read_json(output_dir / "weighted_soft_metrics.json")


def member_dirs_for_condition(
    ensemble_root: Path,
    full_ensemble_root: Path,
    split_seed: int,
    member_seeds: Sequence[int],
    train_percent: float,
) -> Tuple[List[Path], Path]:
    if train_percent == 100.0:
        split_root = full_ensemble_root / f"split_seed_{split_seed}"
        member_dirs = [
            split_root / f"member_seed_{member_seed}" for member_seed in member_seeds
        ]
        return member_dirs, split_root / "combined"
    fraction_tag = FRACTION_TAGS[train_percent]
    condition_root = ensemble_root / f"seed_{split_seed}" / fraction_tag
    member_dirs = [
        condition_root / f"member_seed_{member_seed}" for member_seed in member_seeds
    ]
    return member_dirs, condition_root / "combined"


def reference_dirs(
    reference_root: Path,
    full_reference_root: Path,
    split_seed: int,
    train_percent: float,
) -> Tuple[Path, Path]:
    if train_percent == 100.0:
        seed_root = full_reference_root / f"seed_{split_seed}"
    else:
        seed_root = reference_root / f"seed_{split_seed}" / FRACTION_TAGS[train_percent]
    return seed_root / "baseline", seed_root / "mc_dropout"


def collect_rows(args: argparse.Namespace, seeds: Sequence[int], member_seeds: Sequence[int]) -> List[Dict]:
    rows = []
    code_dir = Path(__file__).resolve().parent
    for split_seed in seeds:
        for train_percent in (100.0, 80.0, 60.0, 50.0, 20.0):
            member_dirs, combined_dir = member_dirs_for_condition(
                args.ensemble_root,
                args.full_ensemble_root,
                split_seed,
                member_seeds,
                train_percent,
            )
            validate_member_grid(
                member_dirs,
                split_seed,
                member_seeds,
                train_percent,
            )
            de_metrics = combine_ensemble(
                code_dir, member_dirs, combined_dir, args.n_bins
            )
            baseline_dir, mc_dir = reference_dirs(
                args.reference_root,
                args.full_reference_root,
                split_seed,
                train_percent,
            )
            method_metrics = {
                "baseline": read_json(
                    baseline_dir / "test_deterministic_metrics.json"
                ),
                "baseline_ts": read_json(
                    baseline_dir / "test_temperature_scaled_metrics.json"
                ),
                "mc_dropout_mc": read_json(mc_dir / "test_mc_metrics.json"),
                "deep_ensemble_ws": de_metrics,
            }
            for method, metrics in method_metrics.items():
                rows.append(
                    {
                        "split_seed": split_seed,
                        "train_percent": train_percent,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        **metric_values(metrics),
                    }
                )
    return rows


def summarise(values: Iterable[float], confidence: float) -> Dict:
    array = np.asarray(list(values), dtype=np.float64)
    mean = float(array.mean())
    n = int(len(array))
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
    for row in rows:
        for metric in METRICS:
            grouped[(row["method"], float(row["train_percent"]), metric)].append(
                float(row[metric])
            )
    output = []
    for (method, train_percent, metric), values in sorted(grouped.items()):
        output.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "train_percent": train_percent,
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return output


def degradation(value: float, full_value: float, metric: str) -> float:
    if metric in ("accuracy", "macro_f1"):
        return full_value - value
    return value - full_value


def paired_degradation(
    rows: Sequence[Dict], confidence: float
) -> Tuple[List[Dict], List[Dict]]:
    lookup = {
        (int(row["split_seed"]), row["method"], float(row["train_percent"])): row
        for row in rows
    }
    per_seed = []
    for seed in sorted({int(row["split_seed"]) for row in rows}):
        for train_percent in (80.0, 60.0, 50.0, 20.0):
            for method in METHODS:
                full = lookup[(seed, method, 100.0)]
                current = lookup[(seed, method, train_percent)]
                for metric in METRICS:
                    per_seed.append(
                        {
                            "split_seed": seed,
                            "train_percent": train_percent,
                            "method": method,
                            "metric": metric,
                            "degradation": degradation(
                                float(current[metric]), float(full[metric]), metric
                            ),
                        }
                    )
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[(row["method"], row["train_percent"], row["metric"])].append(
            row["degradation"]
        )
    summary = []
    for (method, train_percent, metric), values in sorted(grouped.items()):
        summary.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "train_percent": train_percent,
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return per_seed, summary


def difference_in_degradation(
    degradation_rows: Sequence[Dict], confidence: float
) -> Tuple[List[Dict], List[Dict]]:
    lookup = {
        (
            int(row["split_seed"]),
            row["method"],
            float(row["train_percent"]),
            row["metric"],
        ): float(row["degradation"])
        for row in degradation_rows
    }
    comparisons = (
        ("de_ws_minus_baseline", "deep_ensemble_ws", "baseline"),
        ("de_ws_minus_baseline_ts", "deep_ensemble_ws", "baseline_ts"),
        ("de_ws_minus_mc50", "deep_ensemble_ws", "mc_dropout_mc"),
    )
    per_seed = []
    seeds = sorted({key[0] for key in lookup})
    for seed in seeds:
        for train_percent in (80.0, 60.0, 50.0, 20.0):
            for comparison, candidate, reference in comparisons:
                for metric in METRICS:
                    difference = (
                        lookup[(seed, candidate, train_percent, metric)]
                        - lookup[(seed, reference, train_percent, metric)]
                    )
                    per_seed.append(
                        {
                            "split_seed": seed,
                            "train_percent": train_percent,
                            "comparison": comparison,
                            "candidate": candidate,
                            "reference": reference,
                            "metric": metric,
                            "difference_in_degradation": difference,
                        }
                    )
    grouped = defaultdict(list)
    for row in per_seed:
        key = (
            row["train_percent"],
            row["comparison"],
            row["candidate"],
            row["reference"],
            row["metric"],
        )
        grouped[key].append(row["difference_in_degradation"])
    summary = []
    for key, values in sorted(grouped.items()):
        train_percent, comparison, candidate, reference, metric = key
        summary.append(
            {
                "train_percent": train_percent,
                "comparison": comparison,
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return per_seed, summary


def plot_metrics(aggregate: Sequence[Dict], output_dir: Path, dpi: int) -> None:
    lookup = {
        (row["method"], float(row["train_percent"]), row["metric"]): row
        for row in aggregate
    }
    percents = (20.0, 50.0, 60.0, 80.0, 100.0)
    colors = {
        "baseline": "#6b7280",
        "baseline_ts": "#f58518",
        "mc_dropout_mc": "#4c78a8",
        "deep_ensemble_ws": "#54a24b",
    }
    styles = {
        "baseline": {"marker": "o", "linestyle": "-", "linewidth": 3.0, "zorder": 1},
        "baseline_ts": {
            "marker": "x",
            "linestyle": "--",
            "linewidth": 1.7,
            "zorder": 4,
        },
        "mc_dropout_mc": {
            "marker": "^",
            "linestyle": "-",
            "linewidth": 1.7,
            "zorder": 2,
        },
        "deep_ensemble_ws": {
            "marker": "s",
            "linestyle": "-",
            "linewidth": 1.7,
            "zorder": 3,
        },
    }
    for metric in METRICS:
        fig, axis = plt.subplots(figsize=(7.6, 4.9))
        for method in METHODS:
            values = [lookup[(method, percent, metric)] for percent in percents]
            axis.errorbar(
                percents,
                [row["mean"] for row in values],
                yerr=[row["ci_half_width"] for row in values],
                capsize=3,
                color=colors[method],
                label=METHOD_LABELS[method],
                **styles[method],
            )
        axis.set_xlabel("Training data retained (%)")
        axis.set_ylabel(METRIC_LABELS[metric])
        axis.set_xticks(percents)
        axis.grid(True, alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"primary_reduced_{metric}.png", dpi=dpi)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    seeds = parse_ints(args.seeds)
    member_seeds = parse_ints(args.member_seeds)
    if len(member_seeds) != 5:
        raise ValueError("The primary DE-WS comparison requires five members")
    output_dir = args.output_dir or args.ensemble_root / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(args, seeds, member_seeds)
    aggregate = aggregate_rows(rows, args.confidence)
    degradation_per_seed, degradation_summary = paired_degradation(
        rows, args.confidence
    )
    interaction_per_seed, interaction_summary = difference_in_degradation(
        degradation_per_seed, args.confidence
    )
    clean = [
        row
        for row in aggregate
        if float(row["train_percent"]) == 100.0
    ]

    write_csv(
        output_dir / "per_seed_metrics.csv",
        rows,
        ["split_seed", "train_percent", "method", "method_label", *METRICS],
    )
    aggregate_fields = [
        "method",
        "method_label",
        "train_percent",
        "metric",
        "n",
        "mean",
        "sample_std",
        "critical_value",
        "ci_half_width",
        "ci_lower",
        "ci_upper",
    ]
    write_csv(output_dir / "mean_t_ci.csv", aggregate, aggregate_fields)
    write_csv(output_dir / "clean_primary_methods.csv", clean, aggregate_fields)
    write_csv(
        output_dir / "degradation_per_seed.csv",
        degradation_per_seed,
        list(degradation_per_seed[0]),
    )
    write_csv(
        output_dir / "degradation_t_ci.csv",
        degradation_summary,
        aggregate_fields,
    )
    write_csv(
        output_dir / "difference_in_degradation_per_seed.csv",
        interaction_per_seed,
        list(interaction_per_seed[0]),
    )
    write_csv(
        output_dir / "difference_in_degradation_t_ci.csv",
        interaction_summary,
        list(interaction_summary[0]),
    )
    plot_metrics(aggregate, output_dir, args.dpi)
    write_json(
        output_dir / "summary.json",
        {
            "seeds": seeds,
            "member_seeds": member_seeds,
            "methods": list(METHODS),
            "train_percentages": [100, 80, 60, 50, 20],
            "validation_and_test_partitions_fixed": True,
            "training_subsets_nested": True,
            "primary_deep_ensemble": "validation-NLL-weighted Soft Voting",
            "test_labels_used_for_ensemble_weighting": False,
            "ci_method": "two-sided Student-t",
            "confidence": args.confidence,
        },
    )
    print(json.dumps({"output_dir": str(output_dir), "rows": len(rows)}))


if __name__ == "__main__":
    main()
