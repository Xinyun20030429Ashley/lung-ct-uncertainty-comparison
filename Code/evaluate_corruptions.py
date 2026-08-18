#!/usr/bin/env python
"""Evaluate clean and corrupted Chest CT images without changing training code.

The evaluator compares six inference methods on exactly the same ordered images:

* a deterministic checkpoint, before and after Temperature Scaling;
* one deterministic pass through the dropout-trained checkpoint, before and after
  its own Temperature Scaling fit; and
* the mean predictive distribution from MC Dropout, before and after
  post-aggregation Temperature Scaling.

Corruptions are applied deterministically in the resized RGB pixel domain, before the
training-time normalization.  No corrupted validation or test labels are used for
calibration or threshold selection.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.chestct.calibration import (
    canonical_logits_from_probabilities,
    fit_temperature,
    softmax_logits,
    temperature_scale_probabilities,
)
from src.chestct.data import (
    CLASS_NAMES,
    KERAS_BGR_MEAN,
    TORCH_RGB_MEAN,
    TORCH_RGB_STD,
    ChestCTDataset,
    seed_worker,
)
from src.chestct.metrics import (
    compute_metrics,
    entropy,
    save_confusion_matrix,
    save_json,
    save_reliability_diagram,
    uncertainty_from_mc,
)
from src.chestct.model import build_model
from src.chestct.training import evaluate_logits, predict_mc_dropout, set_seed


CORRUPTION_LEVELS: Dict[str, Sequence[float]] = {
    # Standard deviation as a fraction of the [0, 255] pixel range.
    "gaussian_noise": (0.02, 0.04, 0.08, 0.12, 0.18),
    # PIL GaussianBlur radius in pixels after resizing to --image-size.
    "gaussian_blur": (0.5, 1.0, 1.5, 2.5, 4.0),
    # Contrast factor; lower values are stronger reductions.
    "contrast_reduction": (0.8, 0.6, 0.4, 0.2, 0.1),
    # JPEG encoder quality; lower values are stronger compression.
    "jpeg_compression": (80.0, 60.0, 40.0, 20.0, 10.0),
}

MODEL_ALIASES = {
    "bayesian_resnet50": "resnet50_mc_dropout",
    "mc_dropout_resnet50": "resnet50_mc_dropout",
    "det_resnet50": "resnet50",
}

MATCHED_TRAINING_FIELDS = (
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
    "freeze_strategy",
    "num_workers",
    "seed",
    "deterministic",
    "limit_per_class",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate six deterministic/MC Dropout variants, including separate "
            "Temperature Scaling fits, under controlled image corruptions."
        )
    )
    parser.add_argument("--data-dir", default="ChestCT-Scan")
    parser.add_argument("--output-dir", default="results/corruption_evaluation")
    parser.add_argument("--det-checkpoint", required=True)
    parser.add_argument(
        "--mc-checkpoint",
        default=None,
        help="Independently trained MC Dropout checkpoint (required unless --skip-mc).",
    )
    parser.add_argument("--skip-mc", action="store_true")
    parser.add_argument(
        "--allow-config-mismatch",
        action="store_true",
        help=(
            "Allow deterministic and MC checkpoints trained with different recipes. "
            "Use only for explicitly labelled preliminary/non-causal comparisons."
        ),
    )
    parser.add_argument("--skip-temperature-scaling", action="store_true")
    parser.add_argument(
        "--det-model",
        choices=["resnet50", "resnet50_mc_dropout", "tiny_cnn"],
        default=None,
        help="Override model type stored in the deterministic checkpoint.",
    )
    parser.add_argument(
        "--mc-model",
        choices=["resnet50", "resnet50_mc_dropout", "tiny_cnn"],
        default=None,
        help="Override model type stored in the MC checkpoint.",
    )
    parser.add_argument("--det-dropout-p", type=float, default=None)
    parser.add_argument("--mc-dropout-p", type=float, default=None)
    parser.add_argument(
        "--preprocess",
        choices=["keras", "torch", "zero_one"],
        default=None,
        help="Override preprocessing stored in both checkpoints.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override image size stored in both checkpoints.",
    )
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--validation-split", default="valid")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--mc-passes", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--corruptions",
        nargs="+",
        choices=sorted(CORRUPTION_LEVELS),
        default=sorted(CORRUPTION_LEVELS),
    )
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--no-clean", action="store_true")

    temperature_group = parser.add_mutually_exclusive_group()
    temperature_group.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Use this fixed positive baseline temperature. When MC evaluation is "
            "enabled, its two method-specific temperatures are still fitted on "
            "clean validation data."
        ),
    )
    temperature_group.add_argument(
        "--temperature-json",
        default=None,
        help=(
            "Read temperatures from an existing evaluator JSON file. Legacy files "
            "with only a top-level 'temperature' supply the baseline temperature; "
            "missing MC temperatures are still fitted on clean validation data."
        ),
    )

    parser.add_argument(
        "--risk-coverage",
        action="store_true",
        help="Write fixed-coverage selective-risk curves for every uncertainty signal.",
    )
    parser.add_argument(
        "--coverage-levels",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
    )
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--save-reliability", action="store_true")
    args = parser.parse_args()

    if not args.skip_mc and args.mc_checkpoint is None:
        parser.error("--mc-checkpoint is required unless --skip-mc is used")
    if args.mc_passes < 2 and not args.skip_mc:
        parser.error("--mc-passes must be at least 2 for MC Dropout evaluation")
    if args.n_bins < 1:
        parser.error("--n-bins must be positive")
    invalid_severities = [
        value for value in args.severities if value not in range(1, 6)
    ]
    if invalid_severities:
        parser.error(
            f"severities must be integers from 1 to 5, got {invalid_severities}"
        )
    invalid_coverages = [
        value for value in args.coverage_levels if not 0.0 < value <= 1.0
    ]
    if invalid_coverages:
        parser.error(f"coverage levels must be in (0, 1], got {invalid_coverages}")
    if args.temperature is not None and (
        not math.isfinite(args.temperature) or args.temperature <= 0.0
    ):
        parser.error("--temperature must be finite and positive")
    return args


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")
    return torch.device(name)


def _resize_filter():
    if hasattr(Image, "Resampling"):
        return Image.Resampling.BILINEAR
    return Image.BILINEAR


def _stable_image_seed(seed: int, corruption: str, severity: int, path: Path) -> int:
    payload = f"{seed}|{corruption}|{severity}|{path.as_posix()}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def apply_corruption(
    image: Image.Image,
    corruption: str,
    severity: int,
    seed: int,
    path: Path,
) -> Image.Image:
    """Apply one deterministic corruption to a resized RGB image."""
    if corruption == "clean":
        if severity != 0:
            raise ValueError("clean images must use severity 0")
        return image
    if corruption not in CORRUPTION_LEVELS:
        raise ValueError(f"Unknown corruption: {corruption}")
    if severity not in range(1, 6):
        raise ValueError(f"Severity must be from 1 to 5, got {severity}")

    value = CORRUPTION_LEVELS[corruption][severity - 1]
    if corruption == "gaussian_noise":
        arr = np.asarray(image, dtype=np.float32)
        rng = np.random.default_rng(
            _stable_image_seed(seed, corruption, severity, path)
        )
        noise = rng.normal(loc=0.0, scale=float(value) * 255.0, size=arr.shape)
        return Image.fromarray(
            np.clip(arr + noise, 0.0, 255.0).astype(np.uint8), mode="RGB"
        )
    if corruption == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=float(value)))
    if corruption == "contrast_reduction":
        return ImageEnhance.Contrast(image).enhance(float(value))
    if corruption == "jpeg_compression":
        buffer = io.BytesIO()
        image.save(
            buffer,
            format="JPEG",
            quality=int(value),
            subsampling=2,
            optimize=False,
        )
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()
    raise AssertionError(f"Unhandled corruption: {corruption}")


def image_to_tensor(image: Image.Image, preprocess: str) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if preprocess == "keras":
        arr = arr[:, :, ::-1] - KERAS_BGR_MEAN
    elif preprocess == "torch":
        arr = arr / 255.0
        arr = (arr - TORCH_RGB_MEAN) / TORCH_RGB_STD
    elif preprocess == "zero_one":
        arr = arr / 255.0
    else:
        raise ValueError(f"Unsupported preprocess mode: {preprocess}")
    arr = np.ascontiguousarray(arr.transpose(2, 0, 1))
    return torch.from_numpy(arr)


class CorruptedChestCTDataset(Dataset):
    """Directory-based ChestCT split with a fixed evaluation-only corruption."""

    def __init__(
        self,
        data_dir: str,
        split: str,
        image_size: int,
        preprocess: str,
        corruption: str,
        severity: int,
        seed: int,
        limit_per_class: Optional[int],
    ) -> None:
        base = ChestCTDataset(
            data_dir=data_dir,
            split=split,
            image_size=image_size,
            preprocess=preprocess,
            augment="none",
            limit_per_class=limit_per_class,
        )
        self.samples = base.samples
        self.image_size = image_size
        self.preprocess = preprocess
        self.corruption = corruption
        self.severity = severity
        self.seed = seed

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        image = image.resize((self.image_size, self.image_size), _resize_filter())
        image = apply_corruption(
            image,
            corruption=self.corruption,
            severity=self.severity,
            seed=self.seed,
            path=path,
        )
        return image_to_tensor(image, self.preprocess), int(label), str(path)


def make_loader(
    data_dir: str,
    split: str,
    image_size: int,
    preprocess: str,
    corruption: str,
    severity: int,
    seed: int,
    limit_per_class: Optional[int],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = CorruptedChestCTDataset(
        data_dir=data_dir,
        split=split,
        image_size=image_size,
        preprocess=preprocess,
        corruption=corruption,
        severity=severity,
        seed=seed,
        limit_per_class=limit_per_class,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )


def load_checkpoint_file(path: Path) -> Mapping:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Expected a checkpoint dictionary at {path}")
    return checkpoint


def checkpoint_config(checkpoint: Mapping) -> Dict:
    config = checkpoint.get("config", {})
    return dict(config) if isinstance(config, Mapping) else {}


def checkpoint_state(checkpoint: Mapping) -> Mapping[str, torch.Tensor]:
    if isinstance(checkpoint.get("model_state"), Mapping):
        state = checkpoint["model_state"]
    elif isinstance(checkpoint.get("state_dict"), Mapping):
        state = checkpoint["state_dict"]
    elif checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        state = checkpoint
    else:
        raise KeyError("Checkpoint has no 'model_state' or 'state_dict'")

    state = dict(state)
    for prefix in ("module.", "model."):
        if state and all(key.startswith(prefix) for key in state):
            state = {key[len(prefix) :]: value for key, value in state.items()}
    return state


def normalize_model_name(name: str) -> str:
    return MODEL_ALIASES.get(name, name)


def resolve_model_name(override: Optional[str], config: Mapping, role: str) -> str:
    raw_name = override or config.get("model")
    if raw_name is None:
        raise ValueError(
            f"Cannot infer the {role} model type from its checkpoint; use --{role}-model"
        )
    name = normalize_model_name(str(raw_name))
    if name not in {"resnet50", "resnet50_mc_dropout", "tiny_cnn"}:
        raise ValueError(f"Unsupported {role} model type in checkpoint: {raw_name}")
    return name


def resolve_shared_setting(
    name: str,
    override,
    configs: Sequence[Mapping],
    fallback,
):
    if override is not None:
        return override
    values = [config[name] for config in configs if config.get(name) is not None]
    unique = {str(value) for value in values}
    if len(unique) > 1:
        raise ValueError(
            f"Checkpoints disagree on {name}: {values}. Use --{name.replace('_', '-')} "
            "only if this override is intentional."
        )
    return values[0] if values else fallback


def checkpoint_comparability(det_config: Mapping, mc_config: Mapping) -> Dict:
    """Audit variables that must be held fixed in a controlled comparison."""
    matched = {}
    mismatches = {}
    unavailable = []
    for field in MATCHED_TRAINING_FIELDS:
        if field not in det_config or field not in mc_config:
            unavailable.append(field)
            continue
        det_value = det_config[field]
        mc_value = mc_config[field]
        if det_value == mc_value:
            matched[field] = det_value
        else:
            mismatches[field] = {
                "deterministic": det_value,
                "mc_dropout": mc_value,
            }
    return {
        "matched": matched,
        "mismatches": mismatches,
        "unavailable": unavailable,
        "controlled_difference_fields": ["model", "dropout_p", "mc_passes"],
    }


def build_checkpoint_model(
    checkpoint: Mapping,
    config: Mapping,
    model_name: str,
    dropout_override: Optional[float],
    device: torch.device,
) -> nn.Module:
    dropout_p = (
        float(dropout_override)
        if dropout_override is not None
        else float(config.get("dropout_p", 0.2))
    )
    freeze_strategy = str(config.get("freeze_strategy", "all"))
    model = build_model(
        model_name=model_name,
        num_classes=len(CLASS_NAMES),
        dropout_p=dropout_p,
        weights="none",
        cache_dir=str(config.get("cache_dir", ".cache/torch")),
        freeze_strategy=freeze_strategy,
    )
    try:
        model.load_state_dict(checkpoint_state(checkpoint), strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint parameters do not match model={model_name}, dropout_p={dropout_p}. "
            "Use the corresponding --*-model/--*-dropout-p override if checkpoint metadata "
            "is incomplete."
        ) from exc
    model.to(device)
    model.eval()
    return model


def binary_calibration(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int,
) -> Dict:
    probabilities = np.clip(
        np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0 - 1e-12
    )
    outcomes = np.asarray(outcomes, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for index in range(n_bins):
        left, right = float(edges[index]), float(edges[index + 1])
        if index == n_bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        count = int(mask.sum())
        if count:
            predicted = float(probabilities[mask].mean())
            observed = float(outcomes[mask].mean())
            gap = abs(predicted - observed)
            ece += (count / len(outcomes)) * gap
        else:
            predicted = observed = gap = 0.0
        bins.append(
            {
                "bin_left": left,
                "bin_right": right,
                "count": count,
                "mean_predicted_probability": predicted,
                "empirical_frequency": observed,
                "gap": float(gap),
            }
        )
    binary_nll = -np.mean(
        outcomes * np.log(probabilities)
        + (1.0 - outcomes) * np.log(1.0 - probabilities)
    )
    return {
        "ece": float(ece),
        "brier_score": float(np.mean((probabilities - outcomes) ** 2)),
        "nll": float(binary_nll),
        "positive_count": int(outcomes.sum()),
        "bins": bins,
    }


def classwise_calibration(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> Dict:
    result = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        result[class_name] = binary_calibration(
            probs[:, class_index],
            (labels == class_index).astype(np.float64),
            n_bins=n_bins,
        )
    return result


def error_detection_metrics(
    uncertainty: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
) -> Dict[str, Optional[float]]:
    uncertainty = np.asarray(uncertainty, dtype=np.float64)
    errors = (predictions != labels).astype(np.int32)
    result: Dict[str, Optional[float]] = {
        "error_count": int(errors.sum()),
        "error_rate": float(errors.mean()),
        "auroc": None,
        "auprc": None,
    }
    if len(np.unique(errors)) == 2:
        result["auroc"] = float(roc_auc_score(errors, uncertainty))
        result["auprc"] = float(average_precision_score(errors, uncertainty))
    return result


def selective_metrics(
    uncertainty: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    coverage_levels: Sequence[float],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    uncertainty = np.asarray(uncertainty, dtype=np.float64)
    errors = (predictions != labels).astype(np.float64)
    order = np.argsort(uncertainty, kind="mergesort")
    ordered_errors = errors[order]
    cumulative_risk = np.cumsum(ordered_errors) / np.arange(1, len(errors) + 1)
    aurc = float(cumulative_risk.mean())

    error_count = int(errors.sum())
    oracle_errors = np.concatenate(
        [np.zeros(len(errors) - error_count), np.ones(error_count)]
    )
    oracle_risk = np.cumsum(oracle_errors) / np.arange(1, len(errors) + 1)
    oracle_aurc = float(oracle_risk.mean())

    rows = []
    for requested in sorted(set(float(value) for value in coverage_levels)):
        retained = max(1, int(math.ceil(requested * len(errors))))
        selected = order[:retained]
        risk = float(errors[selected].mean())
        rows.append(
            {
                "requested_coverage": requested,
                "coverage": float(retained / len(errors)),
                "retained_count": retained,
                "risk": risk,
                "selective_accuracy": float(1.0 - risk),
                "uncertainty_threshold": float(uncertainty[selected].max()),
            }
        )
    return (
        {
            "aurc": aurc,
            "oracle_aurc": oracle_aurc,
            "excess_aurc": float(aurc - oracle_aurc),
        },
        rows,
    )


def deterministic_uncertainty(probs: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "confidence_uncertainty": 1.0 - probs.max(axis=1),
        "predictive_entropy": entropy(probs),
    }


def mc_uncertainty(mc_probs: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    decomposition = uncertainty_from_mc(mc_probs)
    mean_probs = decomposition["mean_probs"]
    pass_predictions = mc_probs.argmax(axis=2)
    mode_counts = np.empty(pass_predictions.shape[1], dtype=np.int64)
    for index in range(pass_predictions.shape[1]):
        mode_counts[index] = np.bincount(
            pass_predictions[:, index], minlength=len(CLASS_NAMES)
        ).max()
    signals = {
        "confidence_uncertainty": 1.0 - mean_probs.max(axis=1),
        "predictive_entropy": decomposition["entropy"],
        "expected_entropy": decomposition["aleatoric"],
        "epistemic_mutual_information": np.maximum(decomposition["epistemic"], 0.0),
        "variation_ratio": 1.0 - mode_counts / float(mc_probs.shape[0]),
        "predictive_variance": np.var(mc_probs, axis=0).sum(axis=1),
    }
    return mean_probs, signals


def enriched_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    signals: Mapping[str, np.ndarray],
    n_bins: int,
    coverage_levels: Sequence[float],
) -> Tuple[Dict, Dict[str, List[Dict[str, float]]]]:
    metrics = compute_metrics(probs, labels, CLASS_NAMES, n_bins=n_bins)
    metrics["macro_f1"] = float(
        metrics["classification_report"]["macro avg"]["f1-score"]
    )
    metrics["num_samples"] = int(len(labels))
    metrics["classwise_calibration"] = classwise_calibration(
        probs, labels, n_bins=n_bins
    )
    metrics["classwise_ece"] = float(
        np.mean([row["ece"] for row in metrics["classwise_calibration"].values()])
    )
    predictions = probs.argmax(axis=1)
    metrics["uncertainty_summary"] = {}
    metrics["error_detection"] = {}
    metrics["selective_prediction"] = {}
    risk_rows: Dict[str, List[Dict[str, float]]] = {}
    for signal_name, values in signals.items():
        values = np.asarray(values, dtype=np.float64)
        metrics["uncertainty_summary"][signal_name] = {
            "mean": float(values.mean()),
            "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median": float(np.median(values)),
        }
        metrics["error_detection"][signal_name] = error_detection_metrics(
            values, labels, predictions
        )
        selective, rows = selective_metrics(
            values, labels, predictions, coverage_levels
        )
        metrics["selective_prediction"][signal_name] = selective
        risk_rows[signal_name] = rows
    return metrics, risk_rows


def save_prediction_table(
    path: Path,
    image_paths: Sequence[str],
    labels: np.ndarray,
    probs: np.ndarray,
    signals: Mapping[str, np.ndarray],
    corruption: str,
    severity: int,
    method: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = probs.argmax(axis=1)
    signal_names = list(signals)
    fields = [
        "path",
        "corruption",
        "severity",
        "method",
        "label_index",
        "label",
        "prediction_index",
        "prediction",
        "correct",
        "confidence",
    ]
    fields.extend(f"prob_{name}" for name in CLASS_NAMES)
    fields.extend(signal_names)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, image_path in enumerate(image_paths):
            label = int(labels[index])
            prediction = int(predictions[index])
            row = {
                "path": image_path,
                "corruption": corruption,
                "severity": severity,
                "method": method,
                "label_index": label,
                "label": CLASS_NAMES[label],
                "prediction_index": prediction,
                "prediction": CLASS_NAMES[prediction],
                "correct": int(label == prediction),
                "confidence": float(probs[index].max()),
            }
            for class_index, class_name in enumerate(CLASS_NAMES):
                row[f"prob_{class_name}"] = float(probs[index, class_index])
            for signal_name, values in signals.items():
                row[signal_name] = float(values[index])
            writer.writerow(row)


def save_risk_coverage_table(
    path: Path,
    risk_rows: Mapping[str, Sequence[Mapping[str, float]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "uncertainty_signal",
        "requested_coverage",
        "coverage",
        "retained_count",
        "risk",
        "selective_accuracy",
        "uncertainty_threshold",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for signal_name, rows in risk_rows.items():
            for row in rows:
                writer.writerow({"uncertainty_signal": signal_name, **row})


def compact_summary_row(
    corruption: str,
    severity: int,
    parameter: Optional[float],
    method: str,
    metrics: Mapping,
    inference_seconds: float,
) -> Dict:
    def nested(section: str, signal: str, key: str):
        return metrics.get(section, {}).get(signal, {}).get(key)

    return {
        "corruption": corruption,
        "severity": severity,
        "corruption_parameter": parameter,
        "method": method,
        "num_samples": metrics["num_samples"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "nll": metrics["nll"],
        "brier_score": metrics["brier_score"],
        "ece": metrics["ece"],
        "classwise_ece": metrics["classwise_ece"],
        "inference_seconds": inference_seconds,
        "milliseconds_per_image": 1000.0 * inference_seconds / metrics["num_samples"],
        "error_auroc_confidence": nested(
            "error_detection", "confidence_uncertainty", "auroc"
        ),
        "error_auprc_confidence": nested(
            "error_detection", "confidence_uncertainty", "auprc"
        ),
        "error_auroc_entropy": nested("error_detection", "predictive_entropy", "auroc"),
        "error_auprc_entropy": nested("error_detection", "predictive_entropy", "auprc"),
        "error_auroc_epistemic": nested(
            "error_detection", "epistemic_mutual_information", "auroc"
        ),
        "error_auprc_epistemic": nested(
            "error_detection", "epistemic_mutual_information", "auprc"
        ),
        "aurc_confidence": nested(
            "selective_prediction", "confidence_uncertainty", "aurc"
        ),
        "aurc_entropy": nested("selective_prediction", "predictive_entropy", "aurc"),
        "aurc_epistemic": nested(
            "selective_prediction", "epistemic_mutual_information", "aurc"
        ),
        "mean_predictive_entropy": nested(
            "uncertainty_summary", "predictive_entropy", "mean"
        ),
        "mean_epistemic_uncertainty": nested(
            "uncertainty_summary", "epistemic_mutual_information", "mean"
        ),
    }


def write_summary_csv(path: Path, rows: Sequence[Mapping]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_method_outputs(
    condition_dir: Path,
    method: str,
    corruption: str,
    severity: int,
    probs: np.ndarray,
    labels: np.ndarray,
    paths: Sequence[str],
    signals: Mapping[str, np.ndarray],
    metrics: Mapping,
    risk_rows: Mapping[str, Sequence[Mapping[str, float]]],
    save_predictions: bool,
    save_reliability: bool,
    save_risk_coverage: bool,
) -> None:
    save_json(dict(metrics), condition_dir / f"{method}_metrics.json")
    save_confusion_matrix(
        metrics["confusion_matrix"],
        CLASS_NAMES,
        condition_dir / f"{method}_confusion_matrix.csv",
    )
    if save_predictions:
        save_prediction_table(
            condition_dir / f"{method}_predictions.csv",
            paths,
            labels,
            probs,
            signals,
            corruption,
            severity,
            method,
        )
    if save_reliability:
        save_reliability_diagram(
            metrics["calibration_bins"],
            metrics["ece"],
            condition_dir / f"{method}_reliability.png",
        )
    if save_risk_coverage:
        save_risk_coverage_table(
            condition_dir / f"{method}_risk_coverage.csv", risk_rows
        )


def _assert_argmax_preserved(
    uncalibrated: np.ndarray,
    calibrated: np.ndarray,
    method: str,
) -> None:
    """Fail loudly if a scalar temperature unexpectedly changes a prediction."""

    before = np.asarray(uncalibrated).argmax(axis=1)
    after = np.asarray(calibrated).argmax(axis=1)
    if not np.array_equal(before, after):
        changed = int(np.count_nonzero(before != after))
        raise RuntimeError(
            f"Temperature Scaling changed {changed} argmax predictions for {method}; "
            "this violates the scalar post-hoc calibration protocol"
        )


def _temperature_from_json_entry(value, name: str) -> float:
    if isinstance(value, Mapping):
        value = value.get("temperature")
    try:
        temperature = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid temperature for {name}: {value!r}") from exc
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Invalid temperature for {name}: {temperature!r}")
    return temperature


def _temperatures_from_json(path: Path) -> Dict[str, float]:
    """Load new multi-temperature or legacy single-temperature JSON files."""

    with path.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    if not isinstance(source, Mapping):
        raise TypeError(f"Expected a JSON object in {path}")

    container = source.get("temperatures", source)
    if not isinstance(container, Mapping):
        raise TypeError(f"Expected a temperature mapping in {path}")
    aliases = {
        "temperature_scaled": ("temperature_scaled", "deterministic", "baseline"),
        "mc_dropout_single_ts": ("mc_dropout_single_ts", "mc_dropout_single"),
        "mc_dropout_ts": ("mc_dropout_ts", "mc_dropout", "mc_dropout_mc"),
    }
    temperatures: Dict[str, float] = {}
    for method, candidates in aliases.items():
        for candidate in candidates:
            if candidate in container:
                temperatures[method] = _temperature_from_json_entry(
                    container[candidate], method
                )
                break
    if "temperature_scaled" not in temperatures and "temperature" in source:
        temperatures["temperature_scaled"] = _temperature_from_json_entry(
            source["temperature"], "temperature_scaled"
        )
    if not temperatures:
        raise KeyError(f"No recognised temperature values found in {path}")
    return temperatures


def _fit_clean_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    base_method: str,
    calibration_input: str,
) -> Dict:
    info = fit_temperature(
        logits,
        labels,
        CLASS_NAMES,
        n_bins=args.n_bins,
        device=device,
    )
    info.update(
        {
            "source": "clean_validation_split",
            "validation_split": args.validation_split,
            "validation_samples": int(len(labels)),
            "base_method": base_method,
            "calibration_input": calibration_input,
        }
    )
    return info


def resolve_temperatures(
    args: argparse.Namespace,
    det_model: nn.Module,
    mc_model: Optional[nn.Module],
    image_size: int,
    preprocess: str,
    device: torch.device,
    output_dir: Path,
) -> Dict[str, float]:
    """Fit or load three method-specific temperatures on clean validation data.

    MC-50 is calibrated *after* probability aggregation.  Its canonical logits are
    therefore ``log(mean_probs)`` rather than averaged network logits.
    """

    if args.skip_temperature_scaling:
        return {}

    supplied: Dict[str, float] = {}
    supplied_source: Optional[str] = None
    if args.temperature is not None:
        supplied["temperature_scaled"] = float(args.temperature)
        supplied_source = "command_line"
    elif args.temperature_json is not None:
        source_path = Path(args.temperature_json)
        supplied = _temperatures_from_json(source_path)
        supplied_source = f"json:{source_path}"

    required_methods = ["temperature_scaled"]
    if mc_model is not None:
        required_methods.extend(["mc_dropout_single_ts", "mc_dropout_ts"])
    missing = [method for method in required_methods if method not in supplied]

    fitted_info: Dict[str, Dict] = {}
    if missing:
        validation_loader = make_loader(
            data_dir=args.data_dir,
            split=args.validation_split,
            image_size=image_size,
            preprocess=preprocess,
            corruption="clean",
            severity=0,
            seed=args.seed,
            limit_per_class=args.limit_per_class,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        det_validation = None
        if "temperature_scaled" in missing:
            det_validation = evaluate_logits(
                det_model, validation_loader, nn.CrossEntropyLoss(), device
            )
            fitted_info["temperature_scaled"] = _fit_clean_temperature(
                det_validation["logits"],
                det_validation["labels"],
                args,
                device,
                base_method="deterministic",
                calibration_input="raw_network_logits",
            )

        if mc_model is not None and {
            "mc_dropout_single_ts",
            "mc_dropout_ts",
        }.intersection(missing):
            single_validation = evaluate_logits(
                mc_model, validation_loader, nn.CrossEntropyLoss(), device
            )
            if det_validation is not None and (
                list(single_validation["paths"]) != list(det_validation["paths"])
                or not np.array_equal(
                    single_validation["labels"], det_validation["labels"]
                )
            ):
                raise RuntimeError(
                    "Baseline and MC checkpoints did not receive identical ordered "
                    "clean validation samples"
                )
            if "mc_dropout_single_ts" in missing:
                fitted_info["mc_dropout_single_ts"] = _fit_clean_temperature(
                    single_validation["logits"],
                    single_validation["labels"],
                    args,
                    device,
                    base_method="mc_dropout_single",
                    calibration_input="raw_network_logits_with_dropout_disabled",
                )

            if "mc_dropout_ts" in missing:
                # The seed is reset so calibration is reproducible and independent of
                # whether another temperature was loaded or fitted above.
                torch.manual_seed(args.seed)
                torch.cuda.manual_seed_all(args.seed)
                mc_validation = predict_mc_dropout(
                    mc_model, validation_loader, device, passes=args.mc_passes
                )
                if (
                    list(mc_validation["paths"]) != list(single_validation["paths"])
                    or not np.array_equal(
                        mc_validation["labels"], single_validation["labels"]
                    )
                ):
                    raise RuntimeError(
                        "MC single-pass and MC-sampled validation evaluations did not "
                        "receive identical ordered samples"
                    )
                mean_validation_probs = np.asarray(
                    mc_validation["mc_probs"], dtype=np.float64
                ).mean(axis=0)
                fitted_info["mc_dropout_ts"] = _fit_clean_temperature(
                    canonical_logits_from_probabilities(mean_validation_probs),
                    mc_validation["labels"],
                    args,
                    device,
                    base_method="mc_dropout",
                    calibration_input=(
                        "canonical_logits_log_of_mean_mc_probabilities_"
                        f"after_{args.mc_passes}_passes"
                    ),
                )

    temperature_info: Dict[str, Dict] = {}
    temperatures: Dict[str, float] = {}
    for method in required_methods:
        if method in fitted_info:
            info = fitted_info[method]
        else:
            info = {
                "temperature": supplied[method],
                "source": supplied_source,
                "base_method": {
                    "temperature_scaled": "deterministic",
                    "mc_dropout_single_ts": "mc_dropout_single",
                    "mc_dropout_ts": "mc_dropout",
                }[method],
            }
        temperature = _temperature_from_json_entry(info, method)
        info["temperature"] = temperature
        temperatures[method] = temperature
        temperature_info[method] = info

    payload = {
        "protocol": (
            "method-specific scalar temperatures fitted only on the clean validation "
            "split and frozen for clean/corruption test evaluation"
        ),
        "mc_post_aggregation_transform": "softmax(log(mean_probs) / temperature)",
        "temperatures": temperature_info,
        # Retained for readers of the previous one-temperature schema.
        "temperature": temperatures["temperature_scaled"],
    }
    save_json(payload, output_dir / "temperature_scaling.json")
    return temperatures


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    set_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    det_checkpoint = load_checkpoint_file(Path(args.det_checkpoint))
    det_config = checkpoint_config(det_checkpoint)
    mc_checkpoint = None
    mc_config: Dict = {}
    if not args.skip_mc:
        mc_checkpoint = load_checkpoint_file(Path(args.mc_checkpoint))
        mc_config = checkpoint_config(mc_checkpoint)

    comparability = None
    if mc_checkpoint is not None:
        comparability = checkpoint_comparability(det_config, mc_config)
        if comparability["mismatches"] and not args.allow_config_mismatch:
            mismatch_text = ", ".join(
                f"{field}={values}"
                for field, values in comparability["mismatches"].items()
            )
            raise ValueError(
                "The checkpoints do not provide a controlled deterministic/MC "
                f"comparison: {mismatch_text}. Retrain with a matched recipe, or use "
                "--allow-config-mismatch only for a clearly labelled preliminary analysis."
            )

    shared_configs = [det_config] + ([mc_config] if mc_checkpoint is not None else [])
    preprocess = str(
        resolve_shared_setting("preprocess", args.preprocess, shared_configs, "torch")
    )
    image_size = int(
        resolve_shared_setting("image_size", args.image_size, shared_configs, 350)
    )
    det_model_name = resolve_model_name(args.det_model, det_config, "det")
    det_model = build_checkpoint_model(
        det_checkpoint,
        det_config,
        det_model_name,
        args.det_dropout_p,
        device,
    )
    del det_checkpoint

    mc_model = None
    mc_model_name = None
    if mc_checkpoint is not None:
        mc_model_name = resolve_model_name(args.mc_model, mc_config, "mc")
        if mc_model_name == "resnet50":
            raise ValueError(
                "The MC checkpoint resolves to deterministic resnet50 and contains no dropout; "
                "use the correct checkpoint or --skip-mc."
            )
        mc_model = build_checkpoint_model(
            mc_checkpoint,
            mc_config,
            mc_model_name,
            args.mc_dropout_p,
            device,
        )
        del mc_checkpoint

    temperatures = resolve_temperatures(
        args,
        det_model,
        mc_model,
        image_size=image_size,
        preprocess=preprocess,
        device=device,
        output_dir=output_dir,
    )

    conditions: List[Tuple[str, int]] = []
    if not args.no_clean:
        conditions.append(("clean", 0))
    conditions.extend(
        (corruption, severity)
        for corruption in args.corruptions
        for severity in sorted(set(args.severities))
    )
    if not conditions:
        raise ValueError("No evaluation conditions selected")

    run_config = vars(args).copy()
    run_config.update(
        {
            "device_resolved": str(device),
            "preprocess_resolved": preprocess,
            "image_size_resolved": image_size,
            "det_model_resolved": det_model_name,
            "mc_model_resolved": mc_model_name,
            "temperature_resolved": temperatures.get("temperature_scaled"),
            "temperatures_resolved": temperatures,
            "checkpoint_comparability": comparability,
            "class_names": CLASS_NAMES,
            "corruption_levels": {
                name: list(values) for name, values in CORRUPTION_LEVELS.items()
            },
        }
    )
    save_json(run_config, output_dir / "config.json")

    summary_rows: List[Dict] = []
    for condition_index, (corruption, severity) in enumerate(conditions, start=1):
        parameter = (
            None
            if corruption == "clean"
            else CORRUPTION_LEVELS[corruption][severity - 1]
        )
        print(
            f"[{condition_index}/{len(conditions)}] corruption={corruption} "
            f"severity={severity} parameter={parameter}",
            flush=True,
        )
        loader = make_loader(
            data_dir=args.data_dir,
            split=args.test_split,
            image_size=image_size,
            preprocess=preprocess,
            corruption=corruption,
            severity=severity,
            seed=args.seed,
            limit_per_class=args.limit_per_class,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        condition_dir = output_dir / f"{corruption}_severity_{severity}"

        start = time.perf_counter()
        det_evaluation = evaluate_logits(
            det_model, loader, nn.CrossEntropyLoss(), device
        )
        det_seconds = time.perf_counter() - start
        det_probs = det_evaluation["probs"]
        labels = det_evaluation["labels"]
        paths = det_evaluation["paths"]
        det_signals = deterministic_uncertainty(det_probs)
        det_metrics, det_risk = enriched_metrics(
            det_probs,
            labels,
            det_signals,
            n_bins=args.n_bins,
            coverage_levels=args.coverage_levels,
        )
        save_method_outputs(
            condition_dir,
            "deterministic",
            corruption,
            severity,
            det_probs,
            labels,
            paths,
            det_signals,
            det_metrics,
            det_risk,
            save_predictions=not args.no_save_predictions,
            save_reliability=args.save_reliability,
            save_risk_coverage=args.risk_coverage,
        )
        summary_rows.append(
            compact_summary_row(
                corruption,
                severity,
                parameter,
                "deterministic",
                det_metrics,
                det_seconds,
            )
        )

        baseline_temperature = temperatures.get("temperature_scaled")
        if baseline_temperature is not None:
            ts_probs = softmax_logits(
                det_evaluation["logits"], temperature=baseline_temperature
            )
            _assert_argmax_preserved(det_probs, ts_probs, "temperature_scaled")
            ts_signals = deterministic_uncertainty(ts_probs)
            ts_metrics, ts_risk = enriched_metrics(
                ts_probs,
                labels,
                ts_signals,
                n_bins=args.n_bins,
                coverage_levels=args.coverage_levels,
            )
            save_method_outputs(
                condition_dir,
                "temperature_scaled",
                corruption,
                severity,
                ts_probs,
                labels,
                paths,
                ts_signals,
                ts_metrics,
                ts_risk,
                save_predictions=not args.no_save_predictions,
                save_reliability=args.save_reliability,
                save_risk_coverage=args.risk_coverage,
            )
            # TS reuses the deterministic forward pass and adds only a scalar/logit transform.
            summary_rows.append(
                compact_summary_row(
                    corruption,
                    severity,
                    parameter,
                    "temperature_scaled",
                    ts_metrics,
                    det_seconds,
                )
            )

        if mc_model is not None:
            start = time.perf_counter()
            single_evaluation = evaluate_logits(
                mc_model, loader, nn.CrossEntropyLoss(), device
            )
            single_seconds = time.perf_counter() - start
            if list(single_evaluation["paths"]) != list(paths) or not np.array_equal(
                single_evaluation["labels"], labels
            ):
                raise RuntimeError(
                    "Deterministic and MC single-pass evaluations did not receive "
                    "identical ordered samples"
                )
            single_probs = single_evaluation["probs"]
            single_signals = deterministic_uncertainty(single_probs)
            single_metrics, single_risk = enriched_metrics(
                single_probs,
                labels,
                single_signals,
                n_bins=args.n_bins,
                coverage_levels=args.coverage_levels,
            )
            save_method_outputs(
                condition_dir,
                "mc_dropout_single",
                corruption,
                severity,
                single_probs,
                labels,
                paths,
                single_signals,
                single_metrics,
                single_risk,
                save_predictions=not args.no_save_predictions,
                save_reliability=args.save_reliability,
                save_risk_coverage=args.risk_coverage,
            )
            summary_rows.append(
                compact_summary_row(
                    corruption,
                    severity,
                    parameter,
                    "mc_dropout_single",
                    single_metrics,
                    single_seconds,
                )
            )

            single_temperature = temperatures.get("mc_dropout_single_ts")
            if single_temperature is not None:
                single_ts_probs = softmax_logits(
                    single_evaluation["logits"], temperature=single_temperature
                )
                _assert_argmax_preserved(
                    single_probs, single_ts_probs, "mc_dropout_single_ts"
                )
                single_ts_signals = deterministic_uncertainty(single_ts_probs)
                single_ts_metrics, single_ts_risk = enriched_metrics(
                    single_ts_probs,
                    labels,
                    single_ts_signals,
                    n_bins=args.n_bins,
                    coverage_levels=args.coverage_levels,
                )
                save_method_outputs(
                    condition_dir,
                    "mc_dropout_single_ts",
                    corruption,
                    severity,
                    single_ts_probs,
                    labels,
                    paths,
                    single_ts_signals,
                    single_ts_metrics,
                    single_ts_risk,
                    save_predictions=not args.no_save_predictions,
                    save_reliability=args.save_reliability,
                    save_risk_coverage=args.risk_coverage,
                )
                summary_rows.append(
                    compact_summary_row(
                        corruption,
                        severity,
                        parameter,
                        "mc_dropout_single_ts",
                        single_ts_metrics,
                        single_seconds,
                    )
                )

            # Reuse the same dropout-mask RNG stream for each condition, enabling paired curves.
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            start = time.perf_counter()
            mc_evaluation = predict_mc_dropout(
                mc_model, loader, device, passes=args.mc_passes
            )
            mc_seconds = time.perf_counter() - start
            if list(mc_evaluation["paths"]) != list(paths) or not np.array_equal(
                mc_evaluation["labels"], labels
            ):
                raise RuntimeError(
                    "Deterministic and MC evaluations did not receive identical ordered samples"
                )
            mean_probs, mc_signals = mc_uncertainty(mc_evaluation["mc_probs"])
            mc_metrics, mc_risk = enriched_metrics(
                mean_probs,
                labels,
                mc_signals,
                n_bins=args.n_bins,
                coverage_levels=args.coverage_levels,
            )
            save_method_outputs(
                condition_dir,
                "mc_dropout",
                corruption,
                severity,
                mean_probs,
                labels,
                paths,
                mc_signals,
                mc_metrics,
                mc_risk,
                save_predictions=not args.no_save_predictions,
                save_reliability=args.save_reliability,
                save_risk_coverage=args.risk_coverage,
            )
            summary_rows.append(
                compact_summary_row(
                    corruption,
                    severity,
                    parameter,
                    "mc_dropout",
                    mc_metrics,
                    mc_seconds,
                )
            )

            mc_temperature = temperatures.get("mc_dropout_ts")
            if mc_temperature is not None:
                mc_ts_probs = temperature_scale_probabilities(
                    mean_probs, temperature=mc_temperature
                )
                _assert_argmax_preserved(mean_probs, mc_ts_probs, "mc_dropout_ts")
                # This is ordinary confidence/predictive entropy after calibration.
                # MC mutual information remains defined only for the uncalibrated
                # per-pass decomposition saved above.
                mc_ts_signals = deterministic_uncertainty(mc_ts_probs)
                mc_ts_metrics, mc_ts_risk = enriched_metrics(
                    mc_ts_probs,
                    labels,
                    mc_ts_signals,
                    n_bins=args.n_bins,
                    coverage_levels=args.coverage_levels,
                )
                save_method_outputs(
                    condition_dir,
                    "mc_dropout_ts",
                    corruption,
                    severity,
                    mc_ts_probs,
                    labels,
                    paths,
                    mc_ts_signals,
                    mc_ts_metrics,
                    mc_ts_risk,
                    save_predictions=not args.no_save_predictions,
                    save_reliability=args.save_reliability,
                    save_risk_coverage=args.risk_coverage,
                )
                summary_rows.append(
                    compact_summary_row(
                        corruption,
                        severity,
                        parameter,
                        "mc_dropout_ts",
                        mc_ts_metrics,
                        mc_seconds,
                    )
                )

    clean_by_method = {
        row["method"]: row
        for row in summary_rows
        if row["corruption"] == "clean" and row["severity"] == 0
    }
    for row in summary_rows:
        clean = clean_by_method.get(row["method"])
        row["accuracy_drop_from_clean"] = (
            float(clean["accuracy"] - row["accuracy"]) if clean is not None else None
        )
        row["macro_f1_drop_from_clean"] = (
            float(clean["macro_f1"] - row["macro_f1"]) if clean is not None else None
        )
        row["nll_change_from_clean"] = (
            float(row["nll"] - clean["nll"]) if clean is not None else None
        )
        row["ece_change_from_clean"] = (
            float(row["ece"] - clean["ece"]) if clean is not None else None
        )
        row["brier_change_from_clean"] = (
            float(row["brier_score"] - clean["brier_score"])
            if clean is not None
            else None
        )

    write_summary_csv(output_dir / "corruption_summary.csv", summary_rows)
    save_json(
        {
            "temperature": temperatures.get("temperature_scaled"),
            "temperatures": temperatures,
            "conditions": len(conditions),
            "methods": sorted(set(row["method"] for row in summary_rows)),
            "results": summary_rows,
        },
        output_dir / "corruption_summary.json",
    )
    print(
        json.dumps({"output_dir": str(output_dir), "rows": len(summary_rows)}, indent=2)
    )


if __name__ == "__main__":
    main()
