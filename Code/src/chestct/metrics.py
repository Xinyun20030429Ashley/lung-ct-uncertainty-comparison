import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(probs, 1e-12, 1.0)


def entropy(probs: np.ndarray) -> np.ndarray:
    probs = _clip_probs(probs)
    return -np.sum(probs * np.log(probs), axis=1)


def brier_score(probs: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    one_hot = np.eye(num_classes, dtype=np.float32)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = _clip_probs(probs)
    return float(-np.mean(np.log(probs[np.arange(len(labels)), labels])))


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Sequence[Dict[str, float]]]:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float32)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for i in range(n_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)
        count = int(mask.sum())
        if count == 0:
            acc = 0.0
            conf = 0.0
            gap = 0.0
        else:
            acc = float(accuracies[mask].mean())
            conf = float(confidences[mask].mean())
            gap = abs(acc - conf)
            ece += (count / len(labels)) * gap
        bins.append(
            {
                "bin_left": float(left),
                "bin_right": float(right),
                "count": count,
                "accuracy": acc,
                "confidence": conf,
                "gap": float(gap),
            }
        )
    return float(ece), bins


def binary_calibration_error(
    probabilities: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Sequence[Dict[str, float]]]:
    """One-vs-rest calibration error for a single class.

    Unlike top-label ECE, this compares the probability assigned to one class
    with the observed frequency of that class in each bin.  It is therefore
    suitable for checking whether a global calibrator helps some classes while
    harming others.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float32)
    if probabilities.ndim != 1 or targets.ndim != 1:
        raise ValueError("probabilities and targets must be one-dimensional")
    if len(probabilities) != len(targets) or len(targets) == 0:
        raise ValueError("probabilities and targets must have the same non-zero length")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for i in range(n_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        count = int(mask.sum())
        if count == 0:
            observed_frequency = 0.0
            mean_probability = 0.0
            gap = 0.0
        else:
            observed_frequency = float(targets[mask].mean())
            mean_probability = float(probabilities[mask].mean())
            gap = abs(observed_frequency - mean_probability)
            ece += (count / len(targets)) * gap
        bins.append(
            {
                "bin_left": float(left),
                "bin_right": float(right),
                "count": count,
                "observed_frequency": observed_frequency,
                "mean_probability": mean_probability,
                "gap": float(gap),
            }
        )
    return float(ece), bins


def classwise_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    n_bins: int = 15,
) -> Dict[str, Dict]:
    """Return one-vs-rest calibration diagnostics for every class."""
    results: Dict[str, Dict] = {}
    clipped = _clip_probs(probs)
    for class_index, class_name in enumerate(class_names):
        targets = (labels == class_index).astype(np.float32)
        class_probs = probs[:, class_index]
        class_ece, class_bins = binary_calibration_error(
            class_probs,
            targets,
            n_bins=n_bins,
        )
        true_class_mask = labels == class_index
        true_class_nll = (
            float(-np.mean(np.log(clipped[true_class_mask, class_index])))
            if true_class_mask.any()
            else None
        )
        results[str(class_name)] = {
            "support": int(true_class_mask.sum()),
            "prevalence": float(targets.mean()),
            "mean_probability": float(class_probs.mean()),
            "one_vs_rest_ece": class_ece,
            "one_vs_rest_brier": float(np.mean((class_probs - targets) ** 2)),
            "true_class_nll": true_class_nll,
            "calibration_bins": class_bins,
        }
    return results


def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    n_bins: int,
) -> Dict:
    predictions = np.argmax(probs, axis=1)
    ece, bins = expected_calibration_error(probs, labels, n_bins=n_bins)
    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "brier_score": brier_score(probs, labels, len(class_names)),
        "nll": negative_log_likelihood(probs, labels),
        "ece": ece,
        "classwise_calibration": classwise_calibration_metrics(
            probs,
            labels,
            class_names,
            n_bins=n_bins,
        ),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=list(range(len(class_names)))
        ).tolist(),
        "calibration_bins": bins,
    }


def uncertainty_from_mc(mc_probs: np.ndarray) -> Dict[str, np.ndarray]:
    """Summarise MC Dropout passes with unweighted soft voting.

    ``mc_probs`` has shape ``[passes, samples, classes]``.  The predictive
    distribution used for classification is the arithmetic mean of the pass
    probabilities, not a majority vote over class labels.
    """
    mean_probs = mc_probs.mean(axis=0)
    total_entropy = entropy(mean_probs)
    per_pass_entropy = -np.sum(_clip_probs(mc_probs) * np.log(_clip_probs(mc_probs)), axis=2)
    aleatoric = per_pass_entropy.mean(axis=0)
    epistemic = total_entropy - aleatoric
    return {
        "mean_probs": mean_probs,
        "entropy": total_entropy,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
    }


def uncertainty_error_auc(
    uncertainty: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
) -> Optional[float]:
    errors = (predictions != labels).astype(np.int32)
    if len(np.unique(errors)) < 2:
        return None
    return float(roc_auc_score(errors, uncertainty))


def select_threshold(
    uncertainty: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    target_auto_accuracy: float,
) -> Tuple[float, Dict[str, float]]:
    correct = predictions == labels
    unique_values = np.unique(uncertainty)
    eps = 1e-9
    candidates = np.concatenate(
        [
            np.array([float(unique_values.min() - eps)]),
            unique_values + eps,
            np.array([float(unique_values.max() + eps)]),
        ]
    )

    best = None
    fallback = None
    for tau in candidates:
        auto = uncertainty < tau
        coverage = float(auto.mean())
        if coverage == 0.0:
            continue
        auto_accuracy = float(correct[auto].mean())
        deferred_rate = 1.0 - coverage
        score = coverage * auto_accuracy
        row = {
            "tau": float(tau),
            "coverage": coverage,
            "deferred_rate": deferred_rate,
            "automated_accuracy": auto_accuracy,
            "objective": float(score),
        }
        if auto_accuracy >= target_auto_accuracy:
            if best is None or (coverage, auto_accuracy) > (
                best["coverage"],
                best["automated_accuracy"],
            ):
                best = row
        if fallback is None or score > fallback["objective"]:
            fallback = row

    selected = best if best is not None else fallback
    selected = dict(selected)
    selected["target_auto_accuracy_met"] = bool(best is not None)
    return float(selected["tau"]), selected


def triage_metrics(
    uncertainty: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    tau: float,
) -> Dict[str, Optional[float]]:
    auto = uncertainty < tau
    correct = predictions == labels
    metrics: Dict[str, Optional[float]] = {
        "tau": float(tau),
        "coverage": float(auto.mean()),
        "deferred_rate": float((~auto).mean()),
        "automated_count": int(auto.sum()),
        "deferred_count": int((~auto).sum()),
        "overall_accuracy": float(correct.mean()),
    }
    metrics["automated_accuracy"] = float(correct[auto].mean()) if auto.any() else None
    metrics["deferred_accuracy"] = float(correct[~auto].mean()) if (~auto).any() else None
    return metrics


def save_json(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_confusion_matrix(matrix: Sequence[Sequence[int]], class_names: Sequence[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual\\predicted"] + list(class_names))
        for name, row in zip(class_names, matrix):
            writer.writerow([name] + list(row))


def save_predictions(
    path: Path,
    image_paths: Iterable[str],
    labels: np.ndarray,
    predictions: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    uncertainty: Optional[Dict[str, np.ndarray]] = None,
    tau: Optional[float] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "label", "prediction", "confidence"]
    fields.extend([f"prob_{name}" for name in class_names])
    if uncertainty is not None:
        fields.extend(["entropy", "aleatoric", "epistemic"])
    if tau is not None and uncertainty is not None:
        fields.append("action")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, image_path in enumerate(image_paths):
            row = {
                "path": image_path,
                "label": class_names[int(labels[i])],
                "prediction": class_names[int(predictions[i])],
                "confidence": float(np.max(probs[i])),
            }
            for j, name in enumerate(class_names):
                row[f"prob_{name}"] = float(probs[i, j])
            if uncertainty is not None:
                row["entropy"] = float(uncertainty["entropy"][i])
                row["aleatoric"] = float(uncertainty["aleatoric"][i])
                row["epistemic"] = float(uncertainty["epistemic"][i])
            if tau is not None and uncertainty is not None:
                row["action"] = (
                    "automated_ai_diagnosis"
                    if float(uncertainty["entropy"][i]) < tau
                    else "radiologist_review"
                )
            writer.writerow(row)


def save_reliability_diagram(
    bins: Sequence[Dict[str, float]],
    ece: float,
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    centers = [(row["bin_left"] + row["bin_right"]) / 2 for row in bins]
    widths = [row["bin_right"] - row["bin_left"] for row in bins]
    accuracies = [row["accuracy"] for row in bins]
    confidences = [row["confidence"] for row in bins]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1, label="perfect")
    ax.bar(centers, accuracies, width=widths, alpha=0.65, edgecolor="black", label="accuracy")
    ax.plot(centers, confidences, color="#C44E52", marker="o", linewidth=2, label="confidence")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability diagram (ECE={ece:.4f})")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
