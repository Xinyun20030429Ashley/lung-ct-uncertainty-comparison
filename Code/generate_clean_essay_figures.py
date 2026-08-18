#!/usr/bin/env python3
"""Generate clean-split essay figures from completed experiment artifacts.

This script does not train or evaluate a model.  It reads the five completed
clean-split runs (seeds 42--46) and produces only deterministic summaries and
visualisations for the experimental-results chapter.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "clean_repeated"
SUMMARY_ROOT = RESULTS_ROOT / "summary"
OUTPUT_DIR = RESULTS_ROOT / "figures"
SEEDS = (42, 43, 44, 45, 46)

CLASS_NAMES = (
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
)
CLASS_LABELS = ("Adeno", "Large cell", "Normal", "Squamous")

METHODS: Mapping[str, Mapping[str, str]] = {
    "baseline": {
        "label": "Baseline",
        "run": "baseline",
        "metrics": "test_deterministic_metrics.json",
        "predictions": "test_deterministic_predictions.csv",
        "color": "#4C72B0",
    },
    "baseline_ts": {
        "label": "Baseline + TS",
        "run": "baseline",
        "metrics": "test_temperature_scaled_metrics.json",
        "predictions": "test_temperature_scaled_predictions.csv",
        "color": "#55A868",
    },
    "mc_dropout_single": {
        "label": "MC-single",
        "run": "mc_dropout",
        "metrics": "test_deterministic_metrics.json",
        "predictions": "test_deterministic_predictions.csv",
        "color": "#C44E52",
    },
    "mc_dropout_single_ts": {
        "label": "MC-single + TS",
        "run": "mc_dropout",
        "metrics": "test_temperature_scaled_metrics.json",
        "predictions": "test_temperature_scaled_predictions.csv",
        "color": "#DD8452",
    },
    "mc_dropout_mc": {
        "label": "MC-50",
        "run": "mc_dropout",
        "metrics": "test_mc_metrics.json",
        "predictions": "test_mc_predictions.csv",
        "color": "#8172B3",
    },
    "mc_dropout_mc_ts": {
        "label": "MC-50 + TS",
        "run": "mc_dropout",
        "metrics": "test_mc_temperature_scaled_metrics.json",
        "predictions": "test_mc_temperature_scaled_predictions.csv",
        "color": "#937860",
    },
}

ARGMAX_METHODS = ("baseline", "mc_dropout_single", "mc_dropout_mc")


def read_json(path: Path) -> Dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def artifact_path(seed: int, method: str, field: str) -> Path:
    spec = METHODS[method]
    return RESULTS_ROOT / f"seed_{seed}" / spec["run"] / spec[field]


def require_inputs() -> None:
    missing: List[Path] = []
    for seed in SEEDS:
        for method in METHODS:
            for field in ("metrics", "predictions"):
                path = artifact_path(seed, method, field)
                if not path.is_file():
                    missing.append(path)
        for run in ("baseline", "mc_dropout"):
            path = RESULTS_ROOT / f"seed_{seed}" / run / "history.csv"
            if not path.is_file():
                missing.append(path)
    for path in (
        SUMMARY_ROOT / "per_seed_metrics.csv",
        SUMMARY_ROOT / "aggregate_metrics.csv",
        SUMMARY_ROOT / "paired_differences_summary.csv",
    ):
        if not path.is_file():
            missing.append(path)
    if missing:
        raise FileNotFoundError("Missing clean-run artifacts:\n" + "\n".join(map(str, missing)))


def representative_seed() -> int:
    """Return the seed with median baseline clean accuracy (no cherry-picking)."""
    rows = pd.read_csv(SUMMARY_ROOT / "per_seed_metrics.csv")
    baseline = rows[rows["method"] == "baseline"].sort_values(["accuracy", "seed"])
    if len(baseline) != len(SEEDS):
        raise RuntimeError("Expected one baseline row for every clean seed")
    return int(baseline.iloc[len(baseline) // 2]["seed"])


def aggregate_lookup() -> Dict[Tuple[str, str], Tuple[float, float]]:
    rows = pd.read_csv(SUMMARY_ROOT / "aggregate_metrics.csv")
    rows = rows[rows["scope"] == "overall"]
    return {
        (str(row["method"]), str(row["metric"])): (
            float(row["mean"]),
            float(row["ci_half_width"]),
        )
        for _, row in rows.iterrows()
    }


def plot_reliability() -> Path:
    aggregate = aggregate_lookup()
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True, sharey=True)
    for ax, method in zip(axes.flat, METHODS):
        spec = METHODS[method]
        per_seed_bins = []
        for seed in SEEDS:
            payload = read_json(artifact_path(seed, method, "metrics"))
            bins = payload["calibration_bins"]
            per_seed_bins.append(bins)
            populated = [row for row in bins if int(row["count"]) > 0]
            ax.plot(
                [float(row["confidence"]) for row in populated],
                [float(row["accuracy"]) for row in populated],
                color=spec["color"],
                alpha=0.22,
                linewidth=1.1,
            )

        mean_confidence = []
        mean_accuracy = []
        mean_frequency = []
        centers = []
        for bin_index in range(len(per_seed_bins[0])):
            rows = [seed_bins[bin_index] for seed_bins in per_seed_bins]
            centers.append((float(rows[0]["bin_left"]) + float(rows[0]["bin_right"])) / 2.0)
            populated = [row for row in rows if int(row["count"]) > 0]
            frequencies = [int(row["count"]) / sum(int(item["count"]) for item in seed_bins)
                           for row, seed_bins in zip(rows, per_seed_bins)]
            mean_frequency.append(float(np.mean(frequencies)))
            if populated:
                mean_confidence.append(float(np.mean([float(row["confidence"]) for row in populated])))
                mean_accuracy.append(float(np.mean([float(row["accuracy"]) for row in populated])))
            else:
                mean_confidence.append(np.nan)
                mean_accuracy.append(np.nan)

        valid = np.isfinite(mean_confidence)
        ax.plot(
            np.asarray(mean_confidence)[valid],
            np.asarray(mean_accuracy)[valid],
            marker="o",
            markersize=4,
            color=spec["color"],
            linewidth=2.6,
            label="Seed-equal mean curve",
        )
        frequency = np.asarray(mean_frequency, dtype=float)
        ax.bar(
            centers,
            0.20 * frequency / max(frequency.max(), 1e-12),
            width=1.0 / len(centers) * 0.86,
            color=spec["color"],
            alpha=0.12,
            label="Confidence frequency (scaled)",
        )
        ax.plot([0, 1], [0, 1], "--", color="black", linewidth=1.1, label="Perfect calibration")
        ece_mean, ece_ci = aggregate[(method, "ece")]
        ax.set_title(f"{spec['label']}\nECE = {ece_mean:.3f} ± {ece_ci:.3f}")
        ax.grid(alpha=0.18)
        ax.set_xlim(0.35, 1.01)
        ax.set_ylim(0.0, 1.01)
    for ax in axes[1, :]:
        ax.set_xlabel("Mean confidence")
    for ax in axes[:, 0]:
        ax.set_ylabel("Empirical accuracy")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Reliability diagrams on five cleaned test splits", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = OUTPUT_DIR / "clean_reliability_diagrams.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_controlled_ablation() -> Path:
    rows = pd.read_csv(SUMMARY_ROOT / "paired_differences_summary.csv")
    comparisons = (
        "baseline_ts_minus_baseline",
        "mc_single_minus_baseline",
        "mc_single_ts_minus_mc_single",
        "mc_sampling_minus_mc_single",
        "mc_mc_ts_minus_mc_mc",
    )
    labels = (
        "Base+TS − Base",
        "MC1 − Base",
        "MC1+TS − MC1",
        "MC50 − MC1",
        "MC50+TS − MC50",
    )
    colors = ("#55A868", "#C44E52", "#DD8452", "#8172B3", "#937860")
    metrics = ("accuracy", "macro_f1", "nll", "brier_score", "ece")
    metric_labels = ("Accuracy", "Macro-F1", "NLL", "Brier", "ECE")
    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 4.4))
    for ax, metric, metric_label in zip(axes, metrics, metric_labels):
        selected = rows[rows["metric"] == metric].set_index("comparison").loc[list(comparisons)]
        means = selected["mean"].astype(float).to_numpy()
        cis = selected["ci_half_width"].astype(float).to_numpy()
        x = np.arange(len(comparisons))
        ax.axhline(0, color="black", linewidth=1)
        for index in range(len(comparisons)):
            ax.errorbar(
                x[index],
                means[index],
                yerr=cis[index],
                fmt="o",
                color=colors[index],
                capsize=4,
                markersize=7,
                linewidth=2,
            )
        ax.set_xticks(x, labels, rotation=38, ha="right", fontsize=7.5)
        ax.set_title(metric_label)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Paired difference (candidate − reference)\nmean ± 95% CI")
    fig.suptitle("Controlled ablation on cleaned splits (five paired seeds)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = OUTPUT_DIR / "clean_controlled_ablation.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrices() -> Path:
    aggregate = aggregate_lookup()
    matrices: Dict[str, np.ndarray] = {}
    for method in ARGMAX_METHODS:
        normalised_seed_matrices = []
        for seed in SEEDS:
            payload = read_json(artifact_path(seed, method, "metrics"))
            matrix = np.asarray(payload["confusion_matrix"], dtype=float)
            row_totals = matrix.sum(axis=1, keepdims=True)
            normalised_seed_matrices.append(
                np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0)
            )
        matrices[method] = np.mean(normalised_seed_matrices, axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), sharex=True, sharey=True)
    for ax, method in zip(axes, ARGMAX_METHODS):
        matrix = matrices[method]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                ax.text(
                    col,
                    row,
                    f"{100 * value:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if value > 0.55 else "black",
                    fontsize=9,
                )
        acc_mean, acc_ci = aggregate[(method, "accuracy")]
        ax.set_title(f"{METHODS[method]['label']}\nAccuracy = {acc_mean:.3f} ± {acc_ci:.3f}")
        ax.set_xticks(range(len(CLASS_LABELS)), CLASS_LABELS, rotation=30, ha="right")
        ax.set_yticks(range(len(CLASS_LABELS)), CLASS_LABELS)
    for ax in axes:
        ax.set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")
    fig.suptitle(
        "Five-seed aggregate confusion matrices for unique argmax predictors\n"
        "(temperature scaling omitted because it preserves class predictions)",
        fontsize=14,
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.16, top=0.82, wspace=0.16)
    path = OUTPUT_DIR / "clean_confusion_matrices.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_training_curves(seed: int) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")
    for column, (run, label, color) in enumerate(
        (("baseline", "Baseline", "#4C72B0"), ("mc_dropout", "Dropout-trained", "#C44E52"))
    ):
        history = pd.read_csv(RESULTS_ROOT / f"seed_{seed}" / run / "history.csv")
        epochs = history["epoch"].astype(int)
        axes[0, column].plot(epochs, history["train_loss"], label="Train", color=color, linewidth=2)
        axes[0, column].plot(
            epochs, history["valid_loss"], label="Validation", color="#222222", linewidth=2
        )
        axes[1, column].plot(
            epochs, history["train_accuracy"], label="Train", color=color, linewidth=2
        )
        axes[1, column].plot(
            epochs, history["valid_accuracy"], label="Validation", color="#222222", linewidth=2
        )
        axes[0, column].set_title(label)
        axes[0, column].grid(alpha=0.2)
        axes[1, column].grid(alpha=0.2)
        axes[1, column].set_xlabel("Epoch")
        axes[0, column].legend(fontsize=9)
    axes[0, 0].set_ylabel("Cross-entropy loss")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 1].set_ylim(0, 1.02)
    fig.suptitle(
        f"Clean-split training curves for representative seed {seed}\n"
        "(seed selected by median baseline clean-test accuracy)",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = OUTPUT_DIR / "clean_training_curves_representative.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def load_mc_predictions(seed: int) -> pd.DataFrame:
    frame = pd.read_csv(artifact_path(seed, "mc_dropout_mc", "predictions"))
    frame["correct"] = frame["label"] == frame["prediction"]
    return frame


def plot_uncertainty_error_distribution(seed: int) -> Path:
    representative = load_mc_predictions(seed)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = (("entropy", "Predictive entropy"), ("epistemic", "Mutual information"))
    for column, (metric, label) in enumerate(metrics):
        correct = representative.loc[representative["correct"], metric].astype(float)
        error = representative.loc[~representative["correct"], metric].astype(float)
        bins = np.linspace(
            min(float(representative[metric].min()), 0.0),
            float(representative[metric].max()) + 1e-9,
            16,
        )
        axes[0, column].hist(correct, bins=bins, density=True, alpha=0.55, label="Correct")
        axes[0, column].hist(error, bins=bins, density=True, alpha=0.55, label="Error")
        axes[0, column].set_title(f"Representative seed {seed}: {label}")
        axes[0, column].set_xlabel(label)
        axes[0, column].set_ylabel("Density")
        axes[0, column].legend()
        axes[0, column].grid(alpha=0.18)

        seed_means = []
        for current_seed in SEEDS:
            frame = load_mc_predictions(current_seed)
            seed_means.append(
                (
                    float(frame.loc[frame["correct"], metric].mean()),
                    float(frame.loc[~frame["correct"], metric].mean()),
                )
            )
        values = np.asarray(seed_means)
        for index, current_seed in enumerate(SEEDS):
            axes[1, column].plot(
                [0, 1], values[index], marker="o", alpha=0.48, linewidth=1.2, label=str(current_seed)
            )
        axes[1, column].plot(
            [0, 1], values.mean(axis=0), marker="o", color="black", linewidth=3, label="Mean"
        )
        axes[1, column].set_xticks([0, 1], ["Correct", "Error"])
        axes[1, column].set_ylabel(f"Mean {label.lower()}")
        axes[1, column].set_title("Per-seed paired means")
        axes[1, column].grid(axis="y", alpha=0.18)
    axes[1, 1].legend(title="Seed", fontsize=8, ncol=2)
    fig.suptitle("Clean-test MC uncertainty for correct and incorrect predictions", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = OUTPUT_DIR / "clean_uncertainty_error_distribution.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def display_name(value: str) -> str:
    return {
        "adenocarcinoma": "Adenocarcinoma",
        "large.cell.carcinoma": "Large cell",
        "normal": "Normal",
        "squamous.cell.carcinoma": "Squamous cell",
    }[value]


def plot_prediction_tiles(rows: pd.DataFrame, title: str, path: Path, columns: int = 4) -> Path:
    rows = rows.reset_index(drop=True)
    columns = min(columns, max(len(rows), 1))
    rows_count = int(np.ceil(len(rows) / columns))
    fig, axes = plt.subplots(rows_count, columns, figsize=(4.0 * columns, 4.2 * rows_count))
    axes_array = np.atleast_1d(axes).reshape(-1)
    for ax, (_, row) in zip(axes_array, rows.iterrows()):
        with Image.open(Path(str(row["path"]))) as image:
            ax.imshow(image.convert("RGB"))
        status = "correct" if bool(row["correct"]) else "error"
        ax.set_title(
            f"True: {display_name(str(row['label']))}\n"
            f"Pred: {display_name(str(row['prediction']))} ({status})\n"
            f"p={float(row['confidence']):.3f}, H={float(row['entropy']):.3f}, "
            f"MI={float(row['epistemic']):.3f}",
            fontsize=9,
            color="#226622" if status == "correct" else "#AA2222",
        )
        ax.axis("off")
    for ax in axes_array[len(rows) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=190, bbox_inches="tight", pil_kwargs={"quality": 94})
    plt.close(fig)
    return path


def plot_prediction_examples(seed: int) -> List[Path]:
    frame = load_mc_predictions(seed)
    per_class_rows = []
    for class_name in CLASS_NAMES:
        group = frame[(frame["label"] == class_name) & frame["correct"]].copy()
        if group.empty:
            continue
        median = float(group["confidence"].median())
        group["median_distance"] = (group["confidence"].astype(float) - median).abs()
        per_class_rows.append(group.sort_values(["median_distance", "path"]).iloc[0])
    per_class = pd.DataFrame(per_class_rows)

    errors = frame[~frame["correct"]].sort_values(
        ["confidence", "entropy", "path"], ascending=[False, True, True]
    ).head(8)
    uncertain = frame.sort_values(["entropy", "path"], ascending=[False, True]).head(8)

    return [
        plot_prediction_tiles(
            per_class,
            f"Representative clean correct predictions (seed {seed}; median confidence per class)",
            OUTPUT_DIR / "clean_per_class_recognition_examples.jpg",
            columns=4,
        ),
        plot_prediction_tiles(
            errors,
            f"Highest-confidence clean MC-50 errors (seed {seed})",
            OUTPUT_DIR / "clean_misclassified_examples.jpg",
            columns=4,
        ),
        plot_prediction_tiles(
            uncertain,
            f"Highest-entropy clean MC-50 predictions (seed {seed})",
            OUTPUT_DIR / "clean_uncertain_examples.jpg",
            columns=4,
        ),
    ]


def write_manifest(paths: Iterable[Path], seed: int) -> Path:
    manifest = {
        "source": "completed clean repeated experiments only; no model training or inference",
        "seeds": list(SEEDS),
        "representative_seed": seed,
        "representative_seed_rule": "median baseline clean-test accuracy; ties resolved by seed",
        "reliability_aggregation": (
            "thin curves are per-seed calibration bins; thick curve gives an equal-seed "
            "mean over populated bins; predictions are not pooled"
        ),
        "reliability_methods": list(METHODS),
        "controlled_ablation_comparisons": [
            "baseline_ts_minus_baseline",
            "mc_single_minus_baseline",
            "mc_single_ts_minus_mc_single",
            "mc_sampling_minus_mc_single",
            "mc_mc_ts_minus_mc_mc",
        ],
        "confusion_aggregation": (
            "row-normalise each seed, then take the equal-seed mean; show only baseline, "
            "raw MC-single, and raw MC-50 because temperature scaling preserves argmax "
            "predictions and therefore duplicates each corresponding confusion matrix"
        ),
        "confusion_methods": list(ARGMAX_METHODS),
        "uncertainty_source": (
            "raw MC-50 predictions; temperature scaling is intentionally excluded from "
            "uncertainty and qualitative example selection"
        ),
        "example_selection": {
            "per_class": "correct MC-50 case closest to within-class median confidence",
            "misclassified": "eight highest-confidence MC-50 errors",
            "uncertain": "eight highest predictive-entropy MC-50 cases",
        },
        "outputs": [str(path.relative_to(PROJECT_ROOT)) for path in paths],
    }
    path = OUTPUT_DIR / "figure_manifest.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return path


def main() -> None:
    require_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seed = representative_seed()
    outputs: List[Path] = [
        plot_reliability(),
        plot_controlled_ablation(),
        plot_confusion_matrices(),
        plot_training_curves(seed),
        plot_uncertainty_error_distribution(seed),
    ]
    outputs.extend(plot_prediction_examples(seed))
    manifest = write_manifest(outputs, seed)
    print(
        json.dumps(
            {
                "representative_seed": seed,
                "figures": [str(path.relative_to(PROJECT_ROOT)) for path in outputs],
                "manifest": str(manifest.relative_to(PROJECT_ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
