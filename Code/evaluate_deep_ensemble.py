#!/usr/bin/env python
"""Evaluate saved ResNet members as a Deep Ensemble.

Each ensemble member is trained independently with ``run_experiment.py``.  This
script then combines the saved deterministic prediction probabilities using the
four supervisor-requested strategies:

* unweighted soft voting;
* weighted soft voting;
* unweighted hard voting;
* weighted hard voting.

Weights are estimated only from the validation split, never from test results.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.chestct.data import CLASS_NAMES
from src.chestct.metrics import (
    compute_metrics,
    save_confusion_matrix,
    save_json,
    save_predictions,
    save_reliability_diagram,
)


LABEL_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
PROB_COLUMNS = [f"prob_{name}" for name in CLASS_NAMES]
SUMMARY_FIELDS = [
    "method",
    "voting",
    "weighting",
    "member_count",
    "weight_metric",
    "test_accuracy",
    "test_macro_f1",
    "test_weighted_f1",
    "test_ece",
    "test_brier_score",
    "test_nll",
    "combination_seconds",
    "test_inference_seconds_total",
    "test_inference_ms_per_image",
    "estimated_forward_passes_per_image",
    "training_seconds_total",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine independently trained ResNet members as a Deep Ensemble."
    )
    parser.add_argument(
        "--ensemble-dir",
        default="results/deep_ensemble",
        help="Directory containing member subdirectories.",
    )
    parser.add_argument(
        "--run-dirs",
        nargs="*",
        default=None,
        help="Explicit member directories. If omitted, subdirectories of --ensemble-dir are used.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to <ensemble-dir>/combined.",
    )
    parser.add_argument("--validation-stem", default="valid_deterministic")
    parser.add_argument("--test-stem", default="test_deterministic")
    parser.add_argument(
        "--weight-metric",
        default="inverse_nll",
        choices=["accuracy", "macro_f1", "inverse_nll"],
        help="Validation metric used to derive weighted ensemble weights.",
    )
    parser.add_argument("--n-bins", type=int, default=15)
    return parser.parse_args()


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def discover_member_dirs(args: argparse.Namespace) -> List[Path]:
    if args.run_dirs:
        member_dirs = [Path(path) for path in args.run_dirs]
    else:
        ensemble_dir = Path(args.ensemble_dir)
        member_dirs = [
            path
            for path in sorted(ensemble_dir.iterdir())
            if path.is_dir()
            and (path / f"{args.validation_stem}_predictions.csv").is_file()
            and (path / f"{args.test_stem}_predictions.csv").is_file()
        ]
    if len(member_dirs) < 2:
        raise RuntimeError("Deep Ensemble evaluation requires at least two member run directories")
    return member_dirs


def read_prediction_table(path: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    paths: List[str] = []
    labels: List[int] = []
    probabilities: List[List[float]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in ["path", "label", *PROB_COLUMNS] if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path}: missing prediction columns {missing}")
        for row in reader:
            label_name = row["label"]
            if label_name not in LABEL_TO_INDEX:
                raise ValueError(f"{path}: unknown label {label_name}")
            paths.append(row["path"])
            labels.append(LABEL_TO_INDEX[label_name])
            probabilities.append([float(row[column]) for column in PROB_COLUMNS])
    probs = np.asarray(probabilities, dtype=np.float64)
    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError(f"{path}: found probability row with non-positive sum")
    probs = probs / row_sums
    return paths, np.asarray(labels, dtype=np.int64), probs


def align_to_reference(
    reference_paths: Sequence[str],
    reference_labels: np.ndarray,
    paths: Sequence[str],
    labels: np.ndarray,
    probabilities: np.ndarray,
    source_path: Path,
) -> np.ndarray:
    if list(paths) == list(reference_paths):
        if not np.array_equal(labels, reference_labels):
            raise ValueError(f"{source_path}: labels differ from the reference order")
        return probabilities

    by_path: Dict[str, Tuple[int, np.ndarray]] = {}
    for index, image_path in enumerate(paths):
        if image_path in by_path:
            raise ValueError(f"{source_path}: duplicate prediction path {image_path}")
        by_path[image_path] = (int(labels[index]), probabilities[index])

    if set(by_path) != set(reference_paths):
        raise ValueError(f"{source_path}: prediction paths do not match the reference member")

    aligned = []
    for index, image_path in enumerate(reference_paths):
        label, row = by_path[image_path]
        if label != int(reference_labels[index]):
            raise ValueError(f"{source_path}: label mismatch for {image_path}")
        aligned.append(row)
    return np.asarray(aligned, dtype=np.float64)


def load_member_predictions(
    member_dirs: Sequence[Path],
    stem: str,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    reference_paths: List[str] = []
    reference_labels = np.asarray([], dtype=np.int64)
    all_probs: List[np.ndarray] = []
    for member_index, run_dir in enumerate(member_dirs):
        prediction_path = run_dir / f"{stem}_predictions.csv"
        paths, labels, probs = read_prediction_table(prediction_path)
        if member_index == 0:
            reference_paths = paths
            reference_labels = labels
            all_probs.append(probs)
        else:
            all_probs.append(
                align_to_reference(
                    reference_paths,
                    reference_labels,
                    paths,
                    labels,
                    probs,
                    prediction_path,
                )
            )
    return reference_paths, reference_labels, np.stack(all_probs, axis=0)


def history_seconds(run_dir: Path) -> float:
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        value = summary.get("training_wall_seconds")
        if value is not None:
            return float(value)
    history_path = run_dir / "history.csv"
    if not history_path.is_file():
        return float("nan")
    total = 0.0
    with history_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = row.get("epoch_seconds")
            if value not in (None, ""):
                total += float(value)
    return total


def test_inference_seconds(run_dir: Path) -> float:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return float("nan")
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    value = summary.get("test_deterministic_inference_seconds")
    return float(value) if value is not None else float("nan")


def validation_weight_basis(metrics: Dict, weight_metric: str) -> float:
    if weight_metric == "accuracy":
        return float(metrics["accuracy"])
    if weight_metric == "macro_f1":
        return float(metrics["macro_f1"])
    if weight_metric == "inverse_nll":
        return 1.0 / max(float(metrics["nll"]), 1e-12)
    raise ValueError(f"Unsupported weight metric: {weight_metric}")


def normalise_weights(values: Sequence[float]) -> np.ndarray:
    weights = np.asarray(values, dtype=np.float64)
    weights[~np.isfinite(weights)] = 0.0
    weights = np.maximum(weights, 0.0)
    if float(weights.sum()) <= 0.0:
        return np.full(len(weights), 1.0 / len(weights), dtype=np.float64)
    return weights / weights.sum()


def soft_vote(member_probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.tensordot(weights, member_probs, axes=(0, 0))


def hard_vote(
    member_probs: np.ndarray,
    weights: np.ndarray,
    tie_break_probs: np.ndarray = None,
) -> np.ndarray:
    member_predictions = member_probs.argmax(axis=2)
    member_count, sample_count = member_predictions.shape
    vote_probs = np.zeros((sample_count, len(CLASS_NAMES)), dtype=np.float64)
    rows = np.arange(sample_count)
    for member_index in range(member_count):
        vote_probs[rows, member_predictions[member_index]] += weights[member_index]
    if tie_break_probs is not None:
        if tie_break_probs.shape != vote_probs.shape:
            raise ValueError("tie_break_probs must match the vote-probability shape")
        maxima = vote_probs.max(axis=1, keepdims=True)
        tied = np.isclose(vote_probs, maxima, atol=1e-12, rtol=0.0)
        tied_rows = tied.sum(axis=1) > 1
        # The perturbation only resolves exact vote ties; it is too small to
        # alter any non-tied majority.  This avoids a class-index tie bias.
        vote_probs[tied_rows] += 1e-12 * tie_break_probs[tied_rows]
    row_sums = vote_probs.sum(axis=1, keepdims=True)
    return vote_probs / np.maximum(row_sums, 1e-12)


def save_strategy_outputs(
    output_dir: Path,
    method: str,
    probs: np.ndarray,
    labels: np.ndarray,
    paths: Sequence[str],
    n_bins: int,
) -> Dict:
    metrics = compute_metrics(probs, labels, CLASS_NAMES, n_bins=n_bins)
    predictions = probs.argmax(axis=1)
    save_json(metrics, output_dir / f"{method}_metrics.json")
    save_confusion_matrix(
        metrics["confusion_matrix"],
        CLASS_NAMES,
        output_dir / f"{method}_confusion_matrix.csv",
    )
    save_reliability_diagram(
        metrics["calibration_bins"],
        metrics["ece"],
        output_dir / f"{method}_reliability.png",
    )
    save_predictions(
        output_dir / f"{method}_predictions.csv",
        paths,
        labels,
        predictions,
        probs,
        CLASS_NAMES,
    )
    return metrics


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.ensemble_dir) / "combined"
    output_dir.mkdir(parents=True, exist_ok=True)

    member_dirs = discover_member_dirs(args)
    _, valid_labels, valid_probs = load_member_predictions(member_dirs, args.validation_stem)
    test_paths, test_labels, test_probs = load_member_predictions(member_dirs, args.test_stem)

    validation_metrics = [
        compute_metrics(valid_probs[index], valid_labels, CLASS_NAMES, n_bins=args.n_bins)
        for index in range(len(member_dirs))
    ]
    basis_values = [
        validation_weight_basis(metrics, args.weight_metric) for metrics in validation_metrics
    ]
    weighted = normalise_weights(basis_values)
    unweighted = np.full(len(member_dirs), 1.0 / len(member_dirs), dtype=np.float64)

    member_rows = []
    training_seconds_values = []
    inference_seconds_values = []
    for index, run_dir in enumerate(member_dirs):
        seconds = history_seconds(run_dir)
        inference_seconds = test_inference_seconds(run_dir)
        training_seconds_values.append(seconds)
        inference_seconds_values.append(inference_seconds)
        member_rows.append(
            {
                "member_index": index,
                "run_dir": str(run_dir),
                "validation_accuracy": validation_metrics[index]["accuracy"],
                "validation_macro_f1": validation_metrics[index]["macro_f1"],
                "validation_ece": validation_metrics[index]["ece"],
                "validation_brier_score": validation_metrics[index]["brier_score"],
                "validation_nll": validation_metrics[index]["nll"],
                "weight_metric": args.weight_metric,
                "weight_basis_value": basis_values[index],
                "normalized_weight": float(weighted[index]),
                "training_seconds": seconds,
                "test_inference_seconds": inference_seconds,
            }
        )

    write_csv(
        output_dir / "member_validation_scores.csv",
        member_rows,
        [
            "member_index",
            "run_dir",
            "validation_accuracy",
            "validation_macro_f1",
            "validation_ece",
            "validation_brier_score",
            "validation_nll",
            "weight_metric",
            "weight_basis_value",
            "normalized_weight",
            "training_seconds",
            "test_inference_seconds",
        ],
    )

    finite_training = [value for value in training_seconds_values if np.isfinite(value)]
    training_seconds_total = float(sum(finite_training)) if finite_training else None
    finite_inference = [value for value in inference_seconds_values if np.isfinite(value)]
    test_inference_seconds_total = float(sum(finite_inference)) if finite_inference else None
    strategies = [
        ("unweighted_soft", "soft", "unweighted", unweighted),
        ("weighted_soft", "soft", "validation_weighted", weighted),
        ("unweighted_hard", "hard", "unweighted", unweighted),
        ("weighted_hard", "hard", "validation_weighted", weighted),
    ]

    strategy_rows = []
    full_metrics = {}
    for method, voting, weighting, weights in strategies:
        start = time.time()
        if voting == "soft":
            probs = soft_vote(test_probs, weights)
        else:
            probs = hard_vote(
                test_probs,
                weights,
                tie_break_probs=soft_vote(test_probs, weights),
            )
        combination_seconds = time.time() - start
        metrics = save_strategy_outputs(output_dir, method, probs, test_labels, test_paths, args.n_bins)
        full_metrics[method] = metrics
        strategy_rows.append(
            {
                "method": method,
                "voting": voting,
                "weighting": weighting,
                "member_count": len(member_dirs),
                "weight_metric": args.weight_metric if weighting != "unweighted" else "uniform",
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"],
                "test_weighted_f1": metrics["weighted_f1"],
                "test_ece": metrics["ece"],
                "test_brier_score": metrics["brier_score"],
                "test_nll": metrics["nll"],
                "combination_seconds": combination_seconds,
                "test_inference_seconds_total": test_inference_seconds_total,
                "test_inference_ms_per_image": (
                    1000.0
                    * (test_inference_seconds_total + combination_seconds)
                    / max(len(test_labels), 1)
                    if test_inference_seconds_total is not None
                    else None
                ),
                "estimated_forward_passes_per_image": len(member_dirs),
                "training_seconds_total": training_seconds_total,
            }
        )

    write_csv(output_dir / "ensemble_summary.csv", strategy_rows, SUMMARY_FIELDS)
    save_json(
        {
            "member_count": len(member_dirs),
            "members": member_rows,
            "validation_weight_source": args.validation_stem,
            "test_prediction_source": args.test_stem,
            "weight_metric": args.weight_metric,
            "weights": [float(value) for value in weighted],
            "training_seconds_total": training_seconds_total,
            "test_inference_seconds_total": test_inference_seconds_total,
            "strategies": strategy_rows,
            "metrics": full_metrics,
            "leakage_control": "Weights are computed from validation predictions only; test metrics are not used to set weights.",
        },
        output_dir / "ensemble_summary.json",
    )
    print(f"Wrote Deep Ensemble summary to {output_dir / 'ensemble_summary.csv'}")


if __name__ == "__main__":
    main()
