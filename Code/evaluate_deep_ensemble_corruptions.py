#!/usr/bin/env python
"""Evaluate saved Deep Ensemble members under the established corruption suite.

The image transformations, severities, preprocessing, metrics, and ordered test
samples are shared with ``evaluate_corruptions.py``. Ensemble weights are
derived once from clean validation predictions and then frozen for every clean
and corrupted test condition. Test labels never affect the weights.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from evaluate_corruptions import (
    CORRUPTION_LEVELS,
    build_checkpoint_model,
    checkpoint_config,
    choose_device,
    compact_summary_row,
    enriched_metrics,
    load_checkpoint_file,
    make_loader,
    resolve_model_name,
    resolve_shared_setting,
    save_method_outputs,
    write_summary_csv,
)
from evaluate_deep_ensemble import (
    hard_vote,
    load_member_predictions,
    normalise_weights,
    soft_vote,
    validation_weight_basis,
)
from src.chestct.data import CLASS_NAMES
from src.chestct.metrics import compute_metrics, entropy, save_json
from src.chestct.training import evaluate_logits, set_seed


STRATEGIES = (
    ("unweighted_soft", "soft", "unweighted"),
    ("weighted_soft", "soft", "validation_weighted"),
    ("unweighted_hard", "hard", "unweighted"),
    ("weighted_hard", "hard", "validation_weighted"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-stem", default="valid_deterministic")
    parser.add_argument(
        "--weight-metric",
        choices=["accuracy", "macro_f1", "inverse_nll"],
        default="inverse_nll",
    )
    parser.add_argument("--model", choices=["resnet50", "tiny_cnn"], default=None)
    parser.add_argument(
        "--preprocess", choices=["keras", "torch", "zero_one"], default=None
    )
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit-per-class", type=int, default=None)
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
    parser.add_argument("--risk-coverage", action="store_true")
    parser.add_argument(
        "--coverage-levels",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
    )
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--save-reliability", action="store_true")
    args = parser.parse_args()
    if len(args.run_dirs) < 2:
        parser.error("Deep Ensemble evaluation requires at least two members")
    invalid_severities = [value for value in args.severities if value not in range(1, 6)]
    if invalid_severities:
        parser.error(f"severities must be integers from 1 to 5: {invalid_severities}")
    if any(not 0.0 < value <= 1.0 for value in args.coverage_levels):
        parser.error("coverage levels must lie in (0, 1]")
    return args


def audit_member_configs(configs: Sequence[Mapping]) -> Dict:
    """Require a matched recipe apart from the independent member seed."""

    fields = (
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
        "label_smoothing",
        "class_weights",
        "augment",
        "patience",
        "freeze_strategy",
        "limit_per_class",
    )
    reference = {field: configs[0].get(field) for field in fields}
    mismatches = []
    for index, config in enumerate(configs[1:], start=1):
        current = {field: config.get(field) for field in fields}
        if current != reference:
            mismatches.append({"member_index": index, "values": current})
    if mismatches:
        raise ValueError(f"Deep Ensemble member recipes are not matched: {mismatches}")
    return {
        "matched_fields": reference,
        "independent_member_seeds": [config.get("seed") for config in configs],
    }


def validation_weights(
    run_dirs: Sequence[Path],
    stem: str,
    weight_metric: str,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    _, labels, member_probs = load_member_predictions(run_dirs, stem)
    metrics = [
        compute_metrics(member_probs[index], labels, CLASS_NAMES, n_bins=n_bins)
        for index in range(len(run_dirs))
    ]
    basis = [validation_weight_basis(row, weight_metric) for row in metrics]
    weighted = normalise_weights(basis)
    unweighted = np.full(len(run_dirs), 1.0 / len(run_dirs), dtype=np.float64)
    rows = []
    for index, (run_dir, row) in enumerate(zip(run_dirs, metrics)):
        rows.append(
            {
                "member_index": index,
                "run_dir": str(run_dir),
                "validation_accuracy": row["accuracy"],
                "validation_macro_f1": row["macro_f1"],
                "validation_nll": row["nll"],
                "validation_brier_score": row["brier_score"],
                "validation_ece": row["ece"],
                "weight_basis": basis[index],
                "normalized_weight": float(weighted[index]),
            }
        )
    return unweighted, weighted, rows


def strategy_probabilities(
    member_probs: np.ndarray,
    strategy: str,
    unweighted: np.ndarray,
    weighted: np.ndarray,
) -> np.ndarray:
    weights = weighted if strategy.startswith("weighted_") else unweighted
    if strategy.endswith("_soft"):
        return soft_vote(member_probs, weights)
    tie_break = soft_vote(member_probs, weights)
    return hard_vote(member_probs, weights, tie_break_probs=tie_break)


def ensemble_uncertainty(
    member_probs: np.ndarray,
    aggregate_probs: np.ndarray,
    weights: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return confidence, entropy, and member-disagreement signals."""

    predictive_entropy = entropy(aggregate_probs)
    member_entropy = np.stack([entropy(row) for row in member_probs], axis=0)
    expected_entropy = np.tensordot(weights, member_entropy, axes=(0, 0))
    centered = member_probs - aggregate_probs[None, :, :]
    predictive_variance = np.tensordot(
        weights, np.square(centered).sum(axis=2), axes=(0, 0)
    )
    member_predictions = member_probs.argmax(axis=2)
    vote_mass = np.zeros((member_probs.shape[1], len(CLASS_NAMES)), dtype=np.float64)
    rows = np.arange(member_probs.shape[1])
    for member_index in range(member_probs.shape[0]):
        vote_mass[rows, member_predictions[member_index]] += weights[member_index]
    return {
        "confidence_uncertainty": 1.0 - aggregate_probs.max(axis=1),
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "epistemic_mutual_information": np.maximum(
            predictive_entropy - expected_entropy, 0.0
        ),
        "variation_ratio": 1.0 - vote_mass.max(axis=1),
        "predictive_variance": predictive_variance,
    }


def write_member_weights(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [Path(path) for path in args.run_dirs]
    for run_dir in run_dirs:
        if not (run_dir / "best.pt").is_file():
            raise FileNotFoundError(f"Missing checkpoint: {run_dir / 'best.pt'}")

    device = choose_device(args.device)
    set_seed(args.seed, deterministic=True)
    configs = [
        checkpoint_config(load_checkpoint_file(run_dir / "best.pt"))
        for run_dir in run_dirs
    ]
    comparability = audit_member_configs(configs)
    preprocess = str(
        resolve_shared_setting("preprocess", args.preprocess, configs, "torch")
    )
    image_size = int(
        resolve_shared_setting("image_size", args.image_size, configs, 350)
    )
    model_names = [
        resolve_model_name(args.model, config, "det") for config in configs
    ]
    if len(set(model_names)) != 1:
        raise ValueError(f"Member model types differ: {model_names}")

    unweighted, weighted, weight_rows = validation_weights(
        run_dirs,
        args.validation_stem,
        args.weight_metric,
        args.n_bins,
    )
    write_member_weights(output_dir / "member_validation_weights.csv", weight_rows)

    models = []
    for run_dir, config, model_name in zip(run_dirs, configs, model_names):
        checkpoint = load_checkpoint_file(run_dir / "best.pt")
        models.append(
            build_checkpoint_model(checkpoint, config, model_name, None, device)
        )
        del checkpoint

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

    config_payload = vars(args).copy()
    config_payload.update(
        {
            "device_resolved": str(device),
            "preprocess_resolved": preprocess,
            "image_size_resolved": image_size,
            "model_resolved": model_names[0],
            "member_count": len(models),
            "weight_source": "clean validation predictions only",
            "test_labels_used_for_weighting": False,
            "weights": [float(value) for value in weighted],
            "comparability": comparability,
            "corruption_levels": {
                name: list(values) for name, values in CORRUPTION_LEVELS.items()
            },
        }
    )
    save_json(config_payload, output_dir / "config.json")

    summary_rows: List[Dict] = []
    criterion = nn.CrossEntropyLoss()
    for condition_index, (corruption, severity) in enumerate(conditions, start=1):
        parameter = (
            None
            if corruption == "clean"
            else CORRUPTION_LEVELS[corruption][severity - 1]
        )
        print(
            f"[{condition_index}/{len(conditions)}] "
            f"corruption={corruption} severity={severity} parameter={parameter}",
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
        start = time.perf_counter()
        member_probabilities = []
        labels = None
        paths = None
        for model in models:
            evaluation = evaluate_logits(model, loader, criterion, device)
            if labels is None:
                labels = evaluation["labels"]
                paths = evaluation["paths"]
            elif (
                not np.array_equal(labels, evaluation["labels"])
                or list(paths) != list(evaluation["paths"])
            ):
                raise RuntimeError("Ensemble members received different ordered samples")
            member_probabilities.append(evaluation["probs"])
        inference_seconds = time.perf_counter() - start
        member_probs = np.stack(member_probabilities, axis=0)
        condition_dir = output_dir / f"{corruption}_severity_{severity}"

        for strategy, _, _ in STRATEGIES:
            weights = weighted if strategy.startswith("weighted_") else unweighted
            probs = strategy_probabilities(
                member_probs, strategy, unweighted, weighted
            )
            signals = ensemble_uncertainty(
                member_probs,
                probs if strategy.endswith("_soft") else soft_vote(member_probs, weights),
                weights,
            )
            if strategy.endswith("_hard"):
                signals["confidence_uncertainty"] = 1.0 - probs.max(axis=1)
                signals["predictive_entropy"] = entropy(probs)
            metrics, risk_rows = enriched_metrics(
                probs,
                labels,
                signals,
                n_bins=args.n_bins,
                coverage_levels=args.coverage_levels,
            )
            save_method_outputs(
                condition_dir,
                strategy,
                corruption,
                severity,
                probs,
                labels,
                paths,
                signals,
                metrics,
                risk_rows,
                save_predictions=not args.no_save_predictions,
                save_reliability=args.save_reliability,
                save_risk_coverage=args.risk_coverage,
            )
            summary_rows.append(
                compact_summary_row(
                    corruption,
                    severity,
                    parameter,
                    strategy,
                    metrics,
                    inference_seconds,
                )
            )

    clean_by_method = {
        row["method"]: row
        for row in summary_rows
        if row["corruption"] == "clean" and int(row["severity"]) == 0
    }
    for row in summary_rows:
        clean = clean_by_method.get(row["method"])
        row["accuracy_drop_from_clean"] = (
            float(clean["accuracy"] - row["accuracy"]) if clean else None
        )
        row["macro_f1_drop_from_clean"] = (
            float(clean["macro_f1"] - row["macro_f1"]) if clean else None
        )
        row["nll_change_from_clean"] = (
            float(row["nll"] - clean["nll"]) if clean else None
        )
        row["brier_change_from_clean"] = (
            float(row["brier_score"] - clean["brier_score"]) if clean else None
        )
        row["ece_change_from_clean"] = (
            float(row["ece"] - clean["ece"]) if clean else None
        )

    write_summary_csv(output_dir / "corruption_summary.csv", summary_rows)
    save_json(
        {
            "member_count": len(models),
            "conditions": len(conditions),
            "methods": [row[0] for row in STRATEGIES],
            "weight_metric": args.weight_metric,
            "weights": [float(value) for value in weighted],
            "weight_source": "clean validation predictions only",
            "test_labels_used_for_weighting": False,
            "results": summary_rows,
        },
        output_dir / "corruption_summary.json",
    )
    print(json.dumps({"output_dir": str(output_dir), "rows": len(summary_rows)}))


if __name__ == "__main__":
    main()
