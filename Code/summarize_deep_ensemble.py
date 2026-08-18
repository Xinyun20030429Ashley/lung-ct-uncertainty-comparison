#!/usr/bin/env python
"""Evaluate and aggregate five-member Deep Ensembles over clean outer splits."""

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = ["accuracy", "macro_f1", "nll", "brier_score", "ece"]
ENSEMBLE_METHODS = [
    "unweighted_soft",
    "weighted_soft",
    "unweighted_hard",
    "weighted_hard",
]
METHOD_LABELS = {
    "baseline": "Baseline",
    "mc_dropout_mc": "MC-50 soft",
    "unweighted_soft": "DE unweighted soft",
    "weighted_soft": "DE weighted soft",
    "unweighted_hard": "DE unweighted hard",
    "weighted_hard": "DE weighted hard",
}
PAIRED_COMPARISONS = [
    *[
        (f"{method}_minus_baseline", method, "baseline")
        for method in ENSEMBLE_METHODS
    ],
    *[
        (f"{method}_minus_mc50", method, "mc_dropout_mc")
        for method in ENSEMBLE_METHODS
    ],
    (
        "weighted_soft_minus_unweighted_soft",
        "weighted_soft",
        "unweighted_soft",
    ),
    (
        "weighted_hard_minus_unweighted_hard",
        "weighted_hard",
        "unweighted_hard",
    ),
    (
        "unweighted_soft_minus_unweighted_hard",
        "unweighted_soft",
        "unweighted_hard",
    ),
]
MATCHED_FIELDS = [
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
    "freeze_strategy",
    "num_workers",
    "n_bins",
    "model",
    "dropout_p",
    "mc_passes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root", type=Path, default=Path("results/deep_ensemble")
    )
    parser.add_argument(
        "--clean-results-root",
        type=Path,
        default=Path("results/clean_repeated"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split-seeds", default="42,43,44,45,46")
    parser.add_argument("--member-seeds", default="101,102,103,104,105")
    parser.add_argument(
        "--weight-metric",
        choices=["accuracy", "macro_f1", "inverse_nll"],
        default="inverse_nll",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def parse_ints(spec: str) -> List[int]:
    return [
        int(value)
        for value in spec.replace(":", " ").replace(",", " ").split()
    ]


def read_json(path: Path) -> Dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def read_csv(path: Path) -> List[Dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def history_seconds(run_dir: Path) -> float:
    total = 0.0
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row.get("epoch_seconds")
            if value not in (None, ""):
                total += float(value)
    return total


def validate_members(
    results_root: Path,
    split_seed: int,
    member_seeds: Sequence[int],
) -> List[Path]:
    split_dir = results_root / f"split_seed_{split_seed}"
    member_dirs = [
        split_dir / f"member_seed_{member_seed}" for member_seed in member_seeds
    ]
    reference_config = None
    reference_manifest = None
    for member_seed, run_dir in zip(member_seeds, member_dirs):
        if not (run_dir / ".complete").is_file():
            raise FileNotFoundError(f"Missing completed ensemble member: {run_dir}")
        config = read_json(run_dir / "config.json")
        if int(config["seed"]) != member_seed:
            raise RuntimeError(f"{run_dir}: saved seed does not match directory")
        if f"seed_{split_seed}" not in str(config["data_dir"]):
            raise RuntimeError(f"{run_dir}: does not use clean outer split {split_seed}")
        current = {field: config.get(field) for field in MATCHED_FIELDS}
        if reference_config is None:
            reference_config = current
        elif current != reference_config:
            raise RuntimeError(f"{run_dir}: member training recipe differs")
        manifest = (run_dir / "split_manifest.sha256").read_text(encoding="utf-8")
        if reference_manifest is None:
            reference_manifest = manifest
        elif manifest != reference_manifest:
            raise RuntimeError(f"{run_dir}: clean split manifest differs")
    return member_dirs


def evaluate_split(
    code_dir: Path,
    results_root: Path,
    split_seed: int,
    member_dirs: Sequence[Path],
    weight_metric: str,
    n_bins: int,
) -> Path:
    output_dir = results_root / f"split_seed_{split_seed}" / "combined"
    command = [
        sys.executable,
        str(code_dir / "evaluate_deep_ensemble.py"),
        "--run-dirs",
        *[str(path) for path in member_dirs],
        "--output-dir",
        str(output_dir),
        "--weight-metric",
        weight_metric,
        "--n-bins",
        str(n_bins),
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Ensemble evaluation failed for split {split_seed}:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    return output_dir


def comparison_row(
    seed: int,
    method: str,
    label: str,
    metrics: Dict,
    training_seconds: float,
    inference_ms_per_image,
) -> Dict:
    return {
        "split_seed": seed,
        "method": method,
        "method_label": label,
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "nll": float(metrics["nll"]),
        "brier_score": float(metrics["brier_score"]),
        "ece": float(metrics["ece"]),
        "training_seconds_total": training_seconds,
        "test_inference_ms_per_image": inference_ms_per_image,
    }


def collect_rows(
    code_dir: Path,
    results_root: Path,
    clean_results_root: Path,
    split_seeds: Sequence[int],
    member_seeds: Sequence[int],
    weight_metric: str,
    n_bins: int,
) -> tuple:
    rows: List[Dict] = []
    weight_rows: List[Dict] = []
    for split_seed in split_seeds:
        member_dirs = validate_members(results_root, split_seed, member_seeds)
        combined = evaluate_split(
            code_dir,
            results_root,
            split_seed,
            member_dirs,
            weight_metric,
            n_bins,
        )
        ensemble_rows = read_csv(combined / "ensemble_summary.csv")
        if {row["method"] for row in ensemble_rows} != set(ENSEMBLE_METHODS):
            raise RuntimeError(f"Split {split_seed}: incomplete ensemble strategies")
        for row in ensemble_rows:
            rows.append(
                {
                    "split_seed": split_seed,
                    "method": row["method"],
                    "method_label": METHOD_LABELS[row["method"]],
                    "accuracy": float(row["test_accuracy"]),
                    "macro_f1": float(row["test_macro_f1"]),
                    "nll": float(row["test_nll"]),
                    "brier_score": float(row["test_brier_score"]),
                    "ece": float(row["test_ece"]),
                    "training_seconds_total": float(row["training_seconds_total"]),
                    "test_inference_ms_per_image": float(
                        row["test_inference_ms_per_image"]
                    ),
                }
            )
        for row in read_csv(combined / "member_validation_scores.csv"):
            weight_rows.append({"split_seed": split_seed, **row})

        clean_seed = clean_results_root / f"seed_{split_seed}"
        baseline_dir = clean_seed / "baseline"
        mc_dir = clean_seed / "mc_dropout"
        rows.append(
            comparison_row(
                split_seed,
                "baseline",
                METHOD_LABELS["baseline"],
                read_json(baseline_dir / "test_deterministic_metrics.json"),
                history_seconds(baseline_dir),
                None,
            )
        )
        rows.append(
            comparison_row(
                split_seed,
                "mc_dropout_mc",
                METHOD_LABELS["mc_dropout_mc"],
                read_json(mc_dir / "test_mc_metrics.json"),
                history_seconds(mc_dir),
                None,
            )
        )
    return rows, weight_rows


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
        for metric in [
            *METRICS,
            "training_seconds_total",
            "test_inference_ms_per_image",
        ]:
            value = row.get(metric)
            if value is not None:
                grouped[(row["method"], metric)].append(float(value))
    output = []
    for (method, metric), values in sorted(grouped.items()):
        output.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return output


def paired_rows(rows: Sequence[Dict], confidence: float) -> tuple:
    lookup = {
        (int(row["split_seed"]), row["method"]): row
        for row in rows
    }
    seeds = sorted({int(row["split_seed"]) for row in rows})
    per_seed = []
    for seed in seeds:
        for name, candidate, reference in PAIRED_COMPARISONS:
            for metric in METRICS:
                candidate_value = float(lookup[(seed, candidate)][metric])
                reference_value = float(lookup[(seed, reference)][metric])
                per_seed.append(
                    {
                        "split_seed": seed,
                        "comparison": name,
                        "candidate": candidate,
                        "reference": reference,
                        "metric": metric,
                        "candidate_value": candidate_value,
                        "reference_value": reference_value,
                        "difference": candidate_value - reference_value,
                    }
                )
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[
            (row["comparison"], row["candidate"], row["reference"], row["metric"])
        ].append(row["difference"])
    summary = []
    for (comparison, candidate, reference, metric), values in sorted(grouped.items()):
        summary.append(
            {
                "comparison": comparison,
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                **summarise(values, confidence),
            }
        )
    return per_seed, summary


def plot_comparison(aggregate: Sequence[Dict], output_dir: Path, dpi: int) -> None:
    methods = ["baseline", "mc_dropout_mc", *ENSEMBLE_METHODS]
    lookup = {(row["method"], row["metric"]): row for row in aggregate}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for axis, metric, title in zip(
        axes.flat,
        METRICS,
        ("Accuracy", "Macro-F1", "NLL", "Brier score", "ECE"),
    ):
        values = [lookup[(method, metric)] for method in methods]
        x = np.arange(len(methods))
        axis.bar(
            x,
            [row["mean"] for row in values],
            yerr=[row["ci_half_width"] for row in values],
            capsize=3,
            color=["#6b7280", "#4c78a8", "#72b7b2", "#54a24b", "#f58518", "#e45756"],
        )
        axis.set_title(title)
        axis.set_xticks(x)
        axis.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=30, ha="right")
        axis.grid(True, axis="y", alpha=0.25)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "deep_ensemble_comparison.png", dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    code_dir = Path(__file__).resolve().parent
    split_seeds = parse_ints(args.split_seeds)
    member_seeds = parse_ints(args.member_seeds)
    if len(member_seeds) < 5:
        raise ValueError("At least five member seeds are required")
    output_dir = args.output_dir or args.results_root / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, weight_rows = collect_rows(
        code_dir,
        args.results_root,
        args.clean_results_root,
        split_seeds,
        member_seeds,
        args.weight_metric,
        args.n_bins,
    )
    aggregate = aggregate_rows(rows, args.confidence)
    paired_per_seed, paired_summary = paired_rows(rows, args.confidence)

    per_seed_fields = [
        "split_seed",
        "method",
        "method_label",
        *METRICS,
        "training_seconds_total",
        "test_inference_ms_per_image",
    ]
    write_csv(output_dir / "per_split_metrics.csv", rows, per_seed_fields)
    write_csv(
        output_dir / "aggregate_metrics.csv",
        aggregate,
        list(aggregate[0]),
    )
    write_csv(
        output_dir / "paired_differences_per_split.csv",
        paired_per_seed,
        list(paired_per_seed[0]),
    )
    write_csv(
        output_dir / "paired_differences_summary.csv",
        paired_summary,
        list(paired_summary[0]),
    )
    write_csv(
        output_dir / "member_validation_weights.csv",
        weight_rows,
        list(weight_rows[0]),
    )
    plot_comparison(aggregate, output_dir, args.dpi)
    write_json(
        output_dir / "summary.json",
        {
            "split_seeds": split_seeds,
            "member_seeds": member_seeds,
            "member_count_per_split": len(member_seeds),
            "weight_metric": args.weight_metric,
            "weight_definition": (
                "Validation-only inverse NLL, normalised across members"
                if args.weight_metric == "inverse_nll"
                else f"Validation-only {args.weight_metric}, normalised across members"
            ),
            "strategies": ENSEMBLE_METHODS,
            "confidence": args.confidence,
            "ci_method": "two-sided Student-t",
            "hard_vote_tie_break": "weighted soft probability among exact vote ties",
            "test_labels_used_for_weighting": False,
        },
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "split_count": len(split_seeds),
                "members_per_split": len(member_seeds),
                "per_split_rows": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
