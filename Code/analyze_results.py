#!/usr/bin/env python
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SUMMARY_FIELDS = [
    "deterministic_test_accuracy",
    "deterministic_test_ece",
    "deterministic_test_brier",
    "temperature",
    "temperature_scaled_test_accuracy",
    "temperature_scaled_test_ece",
    "temperature_scaled_test_brier",
    "temperature_scaled_test_nll",
    "valid_mc_accuracy",
    "test_mc_accuracy",
    "test_mc_ece",
    "test_mc_brier",
    "triage_coverage",
    "triage_automated_accuracy",
    "triage_deferred_rate",
    "uncertainty_error_auc_entropy",
]

CONFIG_FIELDS = [
    "model",
    "dropout_p",
    "augment",
    "class_weights",
    "label_smoothing",
    "freeze_strategy",
    "optimizer",
    "scheduler",
    "lr",
    "weight_decay",
    "preprocess",
]


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_run_dirs(inputs: List[str]) -> List[Path]:
    run_dirs = []
    for item in inputs:
        path = Path(item)
        if path.is_file() and path.name == "summary.json":
            run_dirs.append(path.parent)
        elif (path / "summary.json").exists():
            run_dirs.append(path)
        elif path.exists():
            run_dirs.extend(sorted(p for p in path.glob("*") if (p / "summary.json").exists()))
    unique = []
    seen = set()
    for path in run_dirs:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def collect_rows(run_dirs: List[Path]) -> List[Dict]:
    rows = []
    for run_dir in run_dirs:
        summary = load_json(run_dir / "summary.json")
        config = load_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
        triage = load_json(run_dir / "triage.json") if (run_dir / "triage.json").exists() else {}
        row = {"run": run_dir.name, "path": str(run_dir)}
        for field in CONFIG_FIELDS:
            row[field] = config.get(field, "")
        for field in SUMMARY_FIELDS:
            row[field] = summary.get(field, "")
        if triage:
            row["validation_coverage"] = triage.get("validation_threshold", {}).get("coverage", "")
            row["validation_automated_accuracy"] = triage.get("validation_threshold", {}).get(
                "automated_accuracy", ""
            )
        rows.append(row)
    return rows


def write_summary_csv(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run", "path"] + CONFIG_FIELDS + SUMMARY_FIELDS + [
        "validation_coverage",
        "validation_automated_accuracy",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def numeric(row: Dict, field: str) -> Optional[float]:
    value = row.get(field, "")
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metric_value(row: Dict, field: str) -> float:
    value = numeric(row, field)
    return np.nan if value is None else value


def plot_metric_bars(rows: List[Dict], output_dir: Path) -> None:
    labels = [row["run"] for row in rows]
    x = np.arange(len(rows))
    metrics = [
        ("deterministic_test_accuracy", "Deterministic Accuracy"),
        ("temperature_scaled_test_ece", "TS ECE"),
        ("temperature_scaled_test_brier", "TS Brier"),
        ("test_mc_accuracy", "MC Accuracy"),
        ("triage_coverage", "Triage Coverage"),
        ("test_mc_ece", "MC ECE"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.ravel()
    for ax, (field, title) in zip(axes, metrics):
        values = [metric_value(row, field) for row in rows]
        ax.bar(x, values, color="#4C78A8")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        if "accuracy" in field or "coverage" in field:
            ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "ablation_metric_bars.png", dpi=180)
    plt.close(fig)


def plot_triage_tradeoff(rows: List[Dict], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = []
    for idx, row in enumerate(rows, start=1):
        coverage = numeric(row, "triage_coverage")
        auto_acc = numeric(row, "triage_automated_accuracy")
        auc = numeric(row, "uncertainty_error_auc_entropy")
        if coverage is None or auto_acc is None:
            continue
        size = 80 if auc is None else 60 + 180 * max(0.0, auc - 0.5)
        scatter = ax.scatter(coverage, auto_acc, s=size, alpha=0.78, label=f"{idx}. {row['run']}")
        ax.text(
            coverage,
            auto_acc,
            str(idx),
            fontsize=8,
            color="white",
            ha="center",
            va="center",
            fontweight="bold",
        )
        plotted.append(scatter)
    ax.axhline(0.90, color="#C44E52", linestyle="--", linewidth=1, label="target accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Automated coverage")
    ax.set_ylabel("Accuracy on automated subset")
    ax.set_title("Triage trade-off")
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "triage_tradeoff.png", dpi=180)
    plt.close(fig)


def read_history(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_training_curves(run_dirs: List[Path], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for run_dir in run_dirs:
        history = read_history(run_dir / "history.csv")
        if not history:
            continue
        epochs = [int(row["epoch"]) for row in history]
        train_acc = [float(row["train_accuracy"]) for row in history]
        valid_acc = [float(row["valid_accuracy"]) for row in history]
        train_loss = [float(row["train_loss"]) for row in history]
        valid_loss = [float(row["valid_loss"]) for row in history]
        axes[0].plot(epochs, train_acc, marker="o", linewidth=1.3, label=f"{run_dir.name} train")
        axes[0].plot(epochs, valid_acc, marker="o", linewidth=1.3, linestyle="--", label=f"{run_dir.name} val")
        axes[1].plot(epochs, train_loss, marker="o", linewidth=1.3, label=f"{run_dir.name} train")
        axes[1].plot(epochs, valid_loss, marker="o", linewidth=1.3, linestyle="--", label=f"{run_dir.name} val")
    axes[0].set_title("Accuracy curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[1].set_title("Loss curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(fig)


def read_matrix(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            rows.append([int(x) for x in row[1:]])
    return np.array(rows, dtype=np.int32) if rows else None


def plot_confusion_matrices(rows: List[Dict], output_dir: Path, max_runs: int = 6) -> None:
    ranked = sorted(
        rows,
        key=lambda row: (
            metric_value(row, "test_mc_accuracy")
            if not np.isnan(metric_value(row, "test_mc_accuracy"))
            else metric_value(row, "deterministic_test_accuracy")
        ),
        reverse=True,
    )[:max_runs]
    if not ranked:
        return
    ncols = min(3, len(ranked))
    nrows = int(np.ceil(len(ranked) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    class_names = ["Adeno", "LCC", "Normal", "SCC"]
    for ax, row in zip(axes, ranked):
        run_dir = Path(row["path"])
        matrix = read_matrix(run_dir / "test_mc_confusion_matrix.csv")
        if matrix is None:
            matrix = read_matrix(run_dir / "test_deterministic_confusion_matrix.csv")
        if matrix is None:
            ax.axis("off")
            continue
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_title(row["run"])
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=35, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "white" if matrix[i, j] > matrix.max() * 0.55 else "black"
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes[len(ranked):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def read_prediction_rows(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def choose_best_uncertainty_run(rows: List[Dict]) -> Optional[Dict]:
    candidates = [row for row in rows if numeric(row, "triage_coverage") is not None]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (metric_value(row, "triage_automated_accuracy") * metric_value(row, "triage_coverage")),
    )


def plot_uncertainty_distribution(rows: List[Dict], output_dir: Path) -> None:
    best = choose_best_uncertainty_run(rows)
    if best is None:
        return
    run_dir = Path(best["path"])
    records = read_prediction_rows(run_dir / "test_mc_predictions.csv")
    if not records:
        return

    correct = []
    incorrect = []
    automated = []
    deferred = []
    for row in records:
        entropy = float(row["entropy"])
        if row["label"] == row["prediction"]:
            correct.append(entropy)
        else:
            incorrect.append(entropy)
        if row.get("action") == "automated_ai_diagnosis":
            automated.append(entropy)
        else:
            deferred.append(entropy)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(correct, bins=20, alpha=0.65, label="correct", color="#4C78A8")
    axes[0].hist(incorrect, bins=20, alpha=0.65, label="incorrect", color="#C44E52")
    axes[0].set_title(f"Entropy by correctness: {best['run']}")
    axes[0].set_xlabel("Predictive entropy")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[1].hist(automated, bins=20, alpha=0.65, label="automated", color="#55A868")
    axes[1].hist(deferred, bins=20, alpha=0.65, label="deferred", color="#8172B2")
    axes[1].set_title("Entropy by triage action")
    axes[1].set_xlabel("Predictive entropy")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "uncertainty_entropy_distribution.png", dpi=180)
    plt.close(fig)


def write_markdown_report(rows: List[Dict], output_dir: Path) -> None:
    best_det = max(rows, key=lambda row: metric_value(row, "deterministic_test_accuracy"))
    mc_candidates = [row for row in rows if numeric(row, "test_mc_accuracy") is not None]
    best_mc = max(mc_candidates, key=lambda row: metric_value(row, "test_mc_accuracy")) if mc_candidates else None
    best_triage = choose_best_uncertainty_run(rows)

    lines = [
        "# Chest CT Ablation Report",
        "",
        "## Best Runs",
        "",
        f"- Best deterministic accuracy: `{best_det['run']}` = {metric_value(best_det, 'deterministic_test_accuracy'):.4f}",
    ]
    if best_mc is not None:
        lines.append(f"- Best MC accuracy: `{best_mc['run']}` = {metric_value(best_mc, 'test_mc_accuracy'):.4f}")
    if best_triage is not None:
        lines.append(
            "- Best triage utility: "
            f"`{best_triage['run']}` automated accuracy "
            f"{metric_value(best_triage, 'triage_automated_accuracy'):.4f} at coverage "
            f"{metric_value(best_triage, 'triage_coverage'):.4f}"
        )
    lines.extend(
        [
            "",
            "## Generated Figures",
            "",
            "- `ablation_metric_bars.png`",
            "- `triage_tradeoff.png`",
            "- `training_curves.png`",
            "- `confusion_matrices.png`",
            "- `uncertainty_entropy_distribution.png`",
            "",
            "## Summary Table",
            "",
            "| run | det acc | ts acc | ts ece | mc acc | mc ece | triage acc | coverage | augment | class weights | dropout |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {run} | {det:.4f} | {ts_acc} | {ts_ece} | {mc} | {ece} | {triage} | {coverage} | {augment} | {weights} | {dropout} |".format(
                run=row["run"],
                det=metric_value(row, "deterministic_test_accuracy"),
                ts_acc=(
                    ""
                    if numeric(row, "temperature_scaled_test_accuracy") is None
                    else f"{metric_value(row, 'temperature_scaled_test_accuracy'):.4f}"
                ),
                ts_ece=(
                    ""
                    if numeric(row, "temperature_scaled_test_ece") is None
                    else f"{metric_value(row, 'temperature_scaled_test_ece'):.4f}"
                ),
                mc=("" if numeric(row, "test_mc_accuracy") is None else f"{metric_value(row, 'test_mc_accuracy'):.4f}"),
                ece=("" if numeric(row, "test_mc_ece") is None else f"{metric_value(row, 'test_mc_ece'):.4f}"),
                triage=(
                    ""
                    if numeric(row, "triage_automated_accuracy") is None
                    else f"{metric_value(row, 'triage_automated_accuracy'):.4f}"
                ),
                coverage=(
                    ""
                    if numeric(row, "triage_coverage") is None
                    else f"{metric_value(row, 'triage_coverage'):.4f}"
                ),
                augment=row.get("augment", ""),
                weights=row.get("class_weights", ""),
                dropout=row.get("dropout_p", ""),
            )
        )
    (output_dir / "ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Chest CT experiment outputs.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["results/mc_dropout_resnet50_gpu", "results/ablation"],
        help="Run directories, summary.json files, or parent directories containing runs.",
    )
    parser.add_argument("--output-dir", default="results/ablation_report")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = find_run_dirs(args.inputs)
    if not run_dirs:
        raise RuntimeError(f"No result directories found from inputs: {args.inputs}")

    rows = collect_rows(run_dirs)
    rows = sorted(rows, key=lambda row: row["run"])
    write_summary_csv(rows, output_dir / "ablation_summary.csv")
    plot_metric_bars(rows, output_dir)
    plot_triage_tradeoff(rows, output_dir)
    plot_training_curves(run_dirs, output_dir)
    plot_confusion_matrices(rows, output_dir)
    plot_uncertainty_distribution(rows, output_dir)
    write_markdown_report(rows, output_dir)
    print(json.dumps({"runs": [row["run"] for row in rows], "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
