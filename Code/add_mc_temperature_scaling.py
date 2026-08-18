#!/usr/bin/env python
"""Add MC-single+TS and pooled MC-50+TS outputs to completed clean runs.

The dropout-trained run already contains standard Temperature Scaling fitted
to its dropout-disabled validation logits; that is the MC-single+TS result.
This script validates those artifacts, then fits a separate scalar temperature
to the saved 50-pass validation predictive mean.  For a pooled categorical
distribution p_bar, the calibrated distribution is

    softmax(log(p_bar) / T) = p_bar**(1/T) / sum(p_bar**(1/T)).

The temperature is fitted only on the clean validation split and is frozen
before evaluation on the corresponding clean test split.  No model training or
network inference is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.chestct.calibration import (
    canonical_logits_from_probabilities,
    fit_temperature,
    temperature_scale_probabilities,
)
from src.chestct.data import CLASS_NAMES
from src.chestct.metrics import (
    compute_metrics,
    save_confusion_matrix,
    save_json,
    save_predictions,
    save_reliability_diagram,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/clean_repeated"),
        help="Directory containing seed_<seed>/mc_dropout runs.",
    )
    parser.add_argument(
        "--seeds",
        default="42,43,44,45,46",
        help="Comma/space/colon-separated clean split seeds.",
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    return parser.parse_args()


def parse_seeds(value: str) -> List[int]:
    normalized = value.replace(",", " ").replace(":", " ")
    seeds = [int(token) for token in normalized.split()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    if len(seeds) != len(set(seeds)):
        raise ValueError("--seeds contains duplicates")
    return seeds


def choose_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(value)


def read_json(path: Path) -> Dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_predictions(path: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    probability_fields = [f"prob_{name}" for name in CLASS_NAMES]
    class_index = {name: index for index, name in enumerate(CLASS_NAMES)}
    paths: List[str] = []
    labels: List[int] = []
    probabilities: List[List[float]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = ["path", "label", *probability_fields]
        missing = [field for field in required if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for row in reader:
            label = row["label"]
            if label not in class_index:
                raise ValueError(f"{path}: unknown class label {label!r}")
            paths.append(row["path"])
            labels.append(class_index[label])
            probabilities.append([float(row[field]) for field in probability_fields])
    if not paths or len(paths) != len(set(paths)):
        raise ValueError(f"{path}: paths must be non-empty and unique")
    probs = np.asarray(probabilities, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=np.int64)
    canonical_logits_from_probabilities(probs)
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5, rtol=0.0):
        raise ValueError(f"{path}: probabilities do not sum to one")
    return paths, labels_array, probs


def save_evaluation(
    run_dir: Path,
    stem: str,
    paths: Sequence[str],
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int,
) -> Dict:
    predictions = probabilities.argmax(axis=1)
    metrics = compute_metrics(probabilities, labels, CLASS_NAMES, n_bins=n_bins)
    save_json(metrics, run_dir / f"{stem}_metrics.json")
    save_confusion_matrix(
        metrics["confusion_matrix"],
        CLASS_NAMES,
        run_dir / f"{stem}_confusion_matrix.csv",
    )
    save_reliability_diagram(
        metrics["calibration_bins"],
        metrics["ece"],
        run_dir / f"{stem}_reliability.png",
    )
    save_predictions(
        run_dir / f"{stem}_predictions.csv",
        paths,
        labels,
        predictions,
        probabilities,
        CLASS_NAMES,
    )
    return metrics


def metric_aliases(prefix: str, metrics: Dict) -> Dict[str, float]:
    return {
        f"{prefix}_accuracy": float(metrics["accuracy"]),
        f"{prefix}_macro_f1": float(metrics["macro_f1"]),
        f"{prefix}_ece": float(metrics["ece"]),
        f"{prefix}_brier": float(metrics["brier_score"]),
        f"{prefix}_nll": float(metrics["nll"]),
    }


def process_seed(results_root: Path, seed: int, device: torch.device) -> Dict:
    run_dir = results_root / f"seed_{seed}" / "mc_dropout"
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary.json"
    single_temperature_path = run_dir / "temperature_scaling.json"
    required = [
        config_path,
        summary_path,
        single_temperature_path,
        run_dir / "test_deterministic_predictions.csv",
        run_dir / "test_temperature_scaled_predictions.csv",
        run_dir / "test_temperature_scaled_metrics.json",
        run_dir / "valid_mc_predictions.csv",
        run_dir / "test_mc_predictions.csv",
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Seed {seed} is incomplete:\n" + "\n".join(str(path) for path in missing)
        )

    config = read_json(config_path)
    n_bins = int(config.get("n_bins", 15))
    mc_passes = int(config.get("mc_passes", 0))
    if mc_passes != 50:
        raise ValueError(f"Seed {seed}: expected mc_passes=50, found {mc_passes}")

    single_paths, single_labels, single_probs = load_predictions(
        run_dir / "test_deterministic_predictions.csv"
    )
    single_ts_paths, single_ts_labels, single_ts_probs = load_predictions(
        run_dir / "test_temperature_scaled_predictions.csv"
    )
    if single_paths != single_ts_paths or not np.array_equal(single_labels, single_ts_labels):
        raise ValueError(f"Seed {seed}: MC-single and MC-single+TS test rows differ")
    if not np.array_equal(single_probs.argmax(axis=1), single_ts_probs.argmax(axis=1)):
        raise ValueError(f"Seed {seed}: MC-single Temperature Scaling changed an argmax")

    valid_paths, valid_labels, valid_mc_probs = load_predictions(
        run_dir / "valid_mc_predictions.csv"
    )
    test_paths, test_labels, test_mc_probs = load_predictions(
        run_dir / "test_mc_predictions.csv"
    )
    if test_paths != single_paths or not np.array_equal(test_labels, single_labels):
        raise ValueError(f"Seed {seed}: MC-single and MC-50 test rows differ")

    temperature_info = fit_temperature(
        canonical_logits_from_probabilities(valid_mc_probs),
        valid_labels,
        CLASS_NAMES,
        n_bins=n_bins,
        device=device,
    )
    if (
        float(temperature_info["validation_after"]["nll"])
        > float(temperature_info["validation_before"]["nll"]) + 1e-6
    ):
        raise RuntimeError(f"Seed {seed}: fitted MC-50 temperature increased validation NLL")
    temperature = float(temperature_info["temperature"])
    calibration_record = {
        "method": "MC-50 pooled predictive distribution Temperature Scaling",
        "definition": "softmax(log(mean_mc_probabilities) / temperature)",
        "fit_split": "clean_validation",
        "evaluation_split": "clean_test",
        "mc_passes": mc_passes,
        "source_artifacts": {
            "validation": "valid_mc_predictions.csv",
            "test": "test_mc_predictions.csv",
        },
        **temperature_info,
    }
    save_json(calibration_record, run_dir / "mc_temperature_scaling.json")

    valid_ts_probs = temperature_scale_probabilities(valid_mc_probs, temperature)
    test_ts_probs = temperature_scale_probabilities(test_mc_probs, temperature)
    if not np.array_equal(valid_mc_probs.argmax(axis=1), valid_ts_probs.argmax(axis=1)):
        raise RuntimeError(f"Seed {seed}: pooled validation TS changed an argmax")
    if not np.array_equal(test_mc_probs.argmax(axis=1), test_ts_probs.argmax(axis=1)):
        raise RuntimeError(f"Seed {seed}: pooled test TS changed an argmax")

    save_evaluation(
        run_dir,
        "valid_mc_temperature_scaled",
        valid_paths,
        valid_labels,
        valid_ts_probs,
        n_bins,
    )
    test_ts_metrics = save_evaluation(
        run_dir,
        "test_mc_temperature_scaled",
        test_paths,
        test_labels,
        test_ts_probs,
        n_bins,
    )

    single_temperature = read_json(single_temperature_path)
    single_ts_metrics = read_json(run_dir / "test_temperature_scaled_metrics.json")
    summary = read_json(summary_path)
    summary["mc_single_temperature"] = float(single_temperature["temperature"])
    summary.update(
        metric_aliases("mc_single_temperature_scaled_test", single_ts_metrics)
    )
    summary["mc50_post_aggregation_temperature"] = temperature
    summary.update(metric_aliases("mc50_temperature_scaled_test", test_ts_metrics))
    save_json(summary, summary_path)

    return {
        "seed": seed,
        "mc_single_temperature": float(single_temperature["temperature"]),
        "mc50_post_aggregation_temperature": temperature,
        "mc50_test_nll_before": float(
            read_json(run_dir / "test_mc_metrics.json")["nll"]
        ),
        "mc50_test_nll_after": float(test_ts_metrics["nll"]),
        "mc50_test_ece_after": float(test_ts_metrics["ece"]),
    }


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    device = choose_device(args.device)
    results_root = args.results_root.resolve()
    results = [process_seed(results_root, seed, device) for seed in seeds]
    print(
        json.dumps(
            {
                "results_root": str(results_root),
                "device": str(device),
                "definition": "post-aggregation Temperature Scaling of the 50-pass mean",
                "seeds": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
