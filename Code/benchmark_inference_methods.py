#!/usr/bin/env python
"""Matched-GPU timing of Baseline, five-member Ensemble, and MC-50."""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_corruptions import (
    build_checkpoint_model,
    checkpoint_config,
    load_checkpoint_file,
    resolve_model_name,
)
from src.chestct.data import CLASS_NAMES, ChestCTDataset
from src.chestct.metrics import compute_metrics
from src.chestct.model import enable_mc_dropout
from src.chestct.training import move_batch, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--mc-checkpoint", required=True)
    parser.add_argument(
        "--ensemble-checkpoints", nargs="+", required=True
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mc-passes", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--n-bins", type=int, default=15)
    return parser.parse_args()


def load_model(path: str, device: torch.device):
    checkpoint = load_checkpoint_file(Path(path))
    config = checkpoint_config(checkpoint)
    model_name = resolve_model_name(None, config, "det")
    model = build_checkpoint_model(
        checkpoint,
        config,
        model_name,
        None,
        device,
    )
    return model, config


@torch.no_grad()
def predict_single(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    enable_dropout: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    model.eval()
    if enable_dropout:
        enable_mc_dropout(model)
    probabilities = []
    labels_all = []
    paths_all: List[str] = []
    for batch in loader:
        images, labels, paths = move_batch(batch, device)
        probabilities.append(torch.softmax(model(images), dim=1).cpu().numpy())
        labels_all.append(labels.cpu().numpy())
        paths_all.extend(list(paths))
    return (
        np.concatenate(probabilities, axis=0),
        np.concatenate(labels_all, axis=0),
        paths_all,
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_baseline(model, loader, device) -> Tuple[float, np.ndarray, np.ndarray]:
    synchronize(device)
    start = time.perf_counter()
    probs, labels, _ = predict_single(model, loader, device)
    synchronize(device)
    return time.perf_counter() - start, probs, labels


def timed_ensemble(models, loader, device) -> Tuple[float, np.ndarray, np.ndarray]:
    synchronize(device)
    start = time.perf_counter()
    member_probabilities = []
    labels_reference = None
    for model in models:
        probs, labels, _ = predict_single(model, loader, device)
        if labels_reference is None:
            labels_reference = labels
        elif not np.array_equal(labels, labels_reference):
            raise RuntimeError("Ensemble member label order changed")
        member_probabilities.append(probs)
    synchronize(device)
    return (
        time.perf_counter() - start,
        np.mean(np.stack(member_probabilities, axis=0), axis=0),
        labels_reference,
    )


def timed_mc(
    model,
    loader,
    device,
    passes: int,
) -> Tuple[float, np.ndarray, np.ndarray]:
    synchronize(device)
    start = time.perf_counter()
    pass_probabilities = []
    labels_reference = None
    for _ in range(passes):
        probs, labels, _ = predict_single(
            model,
            loader,
            device,
            enable_dropout=True,
        )
        if labels_reference is None:
            labels_reference = labels
        elif not np.array_equal(labels, labels_reference):
            raise RuntimeError("MC pass label order changed")
        pass_probabilities.append(probs)
    synchronize(device)
    return (
        time.perf_counter() - start,
        np.mean(np.stack(pass_probabilities, axis=0), axis=0),
        labels_reference,
    )


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if len(args.ensemble_checkpoints) < 5:
        raise ValueError("Matched timing requires at least five ensemble members")
    if args.repeats < 2:
        raise ValueError("Use at least two timing repeats")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    set_seed(args.seed, deterministic=True)

    baseline, baseline_config = load_model(args.baseline_checkpoint, device)
    mc_model, mc_config = load_model(args.mc_checkpoint, device)
    ensemble_models = []
    ensemble_configs = []
    for path in args.ensemble_checkpoints:
        model, config = load_model(path, device)
        ensemble_models.append(model)
        ensemble_configs.append(config)

    preprocess = str(baseline_config.get("preprocess", "torch"))
    image_size = int(baseline_config.get("image_size", 350))
    expected_data = str(Path(args.data_dir).resolve())
    for config in [baseline_config, mc_config, *ensemble_configs]:
        configured_data = str(Path(config["data_dir"]).resolve())
        if configured_data != expected_data:
            raise RuntimeError(
                f"Checkpoint data split {configured_data} != benchmark split {expected_data}"
            )
        if str(config.get("preprocess", "torch")) != preprocess:
            raise RuntimeError("Checkpoint preprocessing differs")
        if int(config.get("image_size", 350)) != image_size:
            raise RuntimeError("Checkpoint image size differs")

    dataset = ChestCTDataset(
        data_dir=args.data_dir,
        split="test",
        image_size=image_size,
        preprocess=preprocess,
        augment="none",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # Warm each model and the data pipeline once; warm-up is excluded.
    predict_single(baseline, loader, device)
    predict_single(mc_model, loader, device, enable_dropout=True)
    for model in ensemble_models:
        predict_single(model, loader, device)
    synchronize(device)

    runners = {
        "baseline": lambda: timed_baseline(baseline, loader, device),
        "deep_ensemble_5": lambda: timed_ensemble(
            ensemble_models, loader, device
        ),
        "mc_dropout_50": lambda: timed_mc(
            mc_model, loader, device, args.mc_passes
        ),
    }
    base_order = list(runners)
    rows = []
    metrics_by_method = {}
    for repeat in range(args.repeats):
        order = base_order[repeat % len(base_order) :] + base_order[: repeat % len(base_order)]
        for method in order:
            seconds, probs, labels = runners[method]()
            metrics = compute_metrics(probs, labels, CLASS_NAMES, n_bins=args.n_bins)
            metrics_by_method[method] = metrics
            rows.append(
                {
                    "repeat": repeat + 1,
                    "sequence_position": order.index(method) + 1,
                    "method": method,
                    "seconds": seconds,
                    "milliseconds_per_image": 1000.0 * seconds / len(labels),
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "nll": metrics["nll"],
                    "brier_score": metrics["brier_score"],
                    "ece": metrics["ece"],
                }
            )

    write_csv(output_dir / "per_repeat_timing.csv", rows)
    summary = {}
    for method in base_order:
        method_rows = [row for row in rows if row["method"] == method]
        milliseconds = np.asarray(
            [row["milliseconds_per_image"] for row in method_rows],
            dtype=np.float64,
        )
        summary[method] = {
            "forward_passes_per_image": {
                "baseline": 1,
                "deep_ensemble_5": len(ensemble_models),
                "mc_dropout_50": args.mc_passes,
            }[method],
            "milliseconds_per_image_mean": float(milliseconds.mean()),
            "milliseconds_per_image_sample_std": float(milliseconds.std(ddof=1)),
            "metrics": metrics_by_method[method],
        }
    summary["ratios"] = {
        "ensemble_to_baseline": (
            summary["deep_ensemble_5"]["milliseconds_per_image_mean"]
            / summary["baseline"]["milliseconds_per_image_mean"]
        ),
        "mc50_to_baseline": (
            summary["mc_dropout_50"]["milliseconds_per_image_mean"]
            / summary["baseline"]["milliseconds_per_image_mean"]
        ),
        "mc50_to_ensemble": (
            summary["mc_dropout_50"]["milliseconds_per_image_mean"]
            / summary["deep_ensemble_5"]["milliseconds_per_image_mean"]
        ),
    }
    summary["protocol"] = {
        "device": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU"
        ),
        "test_images": len(dataset),
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "rotated_method_order": True,
        "warmup_excluded": True,
        "data_loading_and_preprocessing_included": True,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary["ratios"], indent=2))


if __name__ == "__main__":
    main()
