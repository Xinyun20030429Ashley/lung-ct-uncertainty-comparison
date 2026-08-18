#!/usr/bin/env python
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from src.chestct.calibration import (
    canonical_logits_from_probabilities,
    fit_temperature,
    softmax_logits,
    temperature_scale_probabilities,
)
from src.chestct.data import CLASS_NAMES, class_counts, make_dataloaders
from src.chestct.metrics import (
    compute_metrics,
    save_confusion_matrix,
    save_json,
    save_predictions,
    save_reliability_diagram,
    select_threshold,
    triage_metrics,
    uncertainty_error_auc,
    uncertainty_from_mc,
)
from src.chestct.model import build_model, count_parameters
from src.chestct.training import (
    evaluate_logits,
    load_checkpoint,
    predict_mc_dropout,
    save_checkpoint,
    set_seed,
    train_one_epoch,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chest CT lung cancer classification with deterministic and MC Dropout ResNet-50."
    )
    parser.add_argument("--data-dir", default="ChestCT-Scan")
    parser.add_argument("--output-dir", default="results/mc_dropout_resnet50")
    parser.add_argument(
        "--model",
        default="resnet50_mc_dropout",
        choices=["resnet50_mc_dropout", "resnet50", "tiny_cnn"],
    )
    parser.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    parser.add_argument("--cache-dir", default=".cache/torch")
    parser.add_argument("--preprocess", default="keras", choices=["keras", "torch", "zero_one"])
    parser.add_argument("--image-size", type=int, default=350)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", default="adam", choices=["adam", "adamw"])
    parser.add_argument("--scheduler", default="none", choices=["none", "plateau", "cosine"])
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--class-weights", default="none", choices=["none", "balanced"])
    parser.add_argument("--augment", default="none", choices=["none", "light", "strong"])
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dropout-p", type=float, default=0.2)
    parser.add_argument("--mc-passes", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--target-auto-accuracy", type=float, default=0.90)
    parser.add_argument("--freeze-strategy", default="paper", choices=["paper", "head", "all"])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic cuDNN kernels where available for reproducible repeated runs.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Fraction of each training class to keep; validation and test splits stay unchanged.",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=42,
        help="Seed for class-balanced training-subset selection when --train-fraction < 1.",
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")
    return torch.device(name)


def write_history(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "valid_loss",
                "valid_accuracy",
                "lr",
                "epoch_seconds",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def evaluate_and_save(
    split_name: str,
    output_dir: Path,
    probs: np.ndarray,
    labels: np.ndarray,
    paths,
    n_bins: int,
    uncertainty: Dict[str, np.ndarray] = None,
    tau: float = None,
) -> Dict:
    predictions = probs.argmax(axis=1)
    metrics = compute_metrics(probs, labels, CLASS_NAMES, n_bins=n_bins)
    save_json(metrics, output_dir / f"{split_name}_metrics.json")
    save_confusion_matrix(
        metrics["confusion_matrix"],
        CLASS_NAMES,
        output_dir / f"{split_name}_confusion_matrix.csv",
    )
    save_reliability_diagram(
        metrics["calibration_bins"],
        metrics["ece"],
        output_dir / f"{split_name}_reliability.png",
    )
    save_predictions(
        output_dir / f"{split_name}_predictions.csv",
        paths,
        labels,
        predictions,
        probs,
        CLASS_NAMES,
        uncertainty=uncertainty,
        tau=tau,
    )
    return metrics


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = set_seed(args.seed, deterministic=args.deterministic)
    device = choose_device(args.device)
    pin_memory = device.type == "cuda"
    torch.backends.cudnn.benchmark = device.type == "cuda" and not args.deterministic

    config = vars(args).copy()
    config["device_resolved"] = str(device)
    save_json(config, output_dir / "config.json")

    loaders = make_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        preprocess=args.preprocess,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit_per_class=args.limit_per_class,
        augment=args.augment,
        pin_memory=pin_memory,
        train_fraction=args.train_fraction,
        subset_seed=args.subset_seed,
        generator=generator,
    )
    dataset_counts = {split: class_counts(loader.dataset) for split, loader in loaders.items()}
    save_json(dataset_counts, output_dir / "dataset_counts.json")

    model = build_model(
        model_name=args.model,
        num_classes=len(CLASS_NAMES),
        dropout_p=args.dropout_p,
        weights=args.weights,
        cache_dir=args.cache_dir,
        freeze_strategy=args.freeze_strategy,
    ).to(device)
    total_params, trainable_params = count_parameters(model)
    print(
        json.dumps(
            {
                "device": str(device),
                "model": args.model,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "dataset_counts": dataset_counts,
            },
            indent=2,
        )
    )

    loss_weight = None
    if args.class_weights == "balanced":
        train_counts = np.array(
            [dataset_counts["train"][name] for name in CLASS_NAMES],
            dtype=np.float32,
        )
        balanced = train_counts.sum() / (len(CLASS_NAMES) * train_counts)
        loss_weight = torch.tensor(balanced, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=loss_weight, label_smoothing=args.label_smoothing)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.3, patience=1
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    else:
        scheduler = None
    best_checkpoint = output_dir / "best.pt"

    if args.checkpoint:
        checkpoint = load_checkpoint(Path(args.checkpoint), model, device)
        print(f"Loaded checkpoint from {args.checkpoint} (epoch={checkpoint.get('epoch')})")

    training_start = time.perf_counter()
    if not args.skip_train:
        history = []
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        for epoch in range(1, args.epochs + 1):
            train_stats = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
            valid_eval = evaluate_logits(model, loaders["valid"], criterion, device)
            valid_probs = valid_eval["probs"]
            valid_labels = valid_eval["labels"]
            valid_accuracy = float((valid_probs.argmax(axis=1) == valid_labels).mean())
            row = {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "train_accuracy": train_stats["accuracy"],
                "valid_loss": valid_eval["loss"],
                "valid_accuracy": valid_accuracy,
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_seconds": train_stats["seconds"],
            }
            history.append(row)
            write_history(output_dir / "history.csv", history)
            print(
                "epoch={epoch:03d} train_loss={train_loss:.4f} "
                "train_acc={train_accuracy:.4f} val_loss={valid_loss:.4f} "
                "val_acc={valid_accuracy:.4f}".format(**row),
                flush=True,
            )

            if valid_eval["loss"] < best_val_loss:
                best_val_loss = valid_eval["loss"]
                epochs_without_improvement = 0
                save_checkpoint(best_checkpoint, model, optimizer, epoch, best_val_loss, config)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"Early stopping at epoch {epoch}; best val loss={best_val_loss:.4f}")
                    break

            if scheduler is not None:
                if args.scheduler == "plateau":
                    scheduler.step(valid_eval["loss"])
                else:
                    scheduler.step()
    training_wall_seconds = (
        0.0 if args.skip_train else time.perf_counter() - training_start
    )

    if best_checkpoint.exists():
        checkpoint = load_checkpoint(best_checkpoint, model, device)
        print(f"Evaluating best checkpoint from epoch {checkpoint.get('epoch')}")

    valid_start = time.perf_counter()
    valid_eval = evaluate_logits(model, loaders["valid"], criterion, device)
    valid_deterministic_seconds = time.perf_counter() - valid_start
    test_start = time.perf_counter()
    test_eval = evaluate_logits(model, loaders["test"], criterion, device)
    test_deterministic_seconds = time.perf_counter() - test_start
    valid_det_metrics = evaluate_and_save(
        split_name="valid_deterministic",
        output_dir=output_dir,
        probs=valid_eval["probs"],
        labels=valid_eval["labels"],
        paths=valid_eval["paths"],
        n_bins=args.n_bins,
    )
    test_metrics = evaluate_and_save(
        split_name="test_deterministic",
        output_dir=output_dir,
        probs=test_eval["probs"],
        labels=test_eval["labels"],
        paths=test_eval["paths"],
        n_bins=args.n_bins,
    )
    temperature_info = fit_temperature(
        valid_eval["logits"],
        valid_eval["labels"],
        CLASS_NAMES,
        n_bins=args.n_bins,
        device=device,
    )
    temperature = temperature_info["temperature"]
    save_json(temperature_info, output_dir / "temperature_scaling.json")
    test_ts_probs = softmax_logits(test_eval["logits"], temperature=temperature)
    test_ts_metrics = evaluate_and_save(
        split_name="test_temperature_scaled",
        output_dir=output_dir,
        probs=test_ts_probs,
        labels=test_eval["labels"],
        paths=test_eval["paths"],
        n_bins=args.n_bins,
    )

    summary = {
        "training_wall_seconds": training_wall_seconds,
        "valid_deterministic_inference_seconds": valid_deterministic_seconds,
        "test_deterministic_inference_seconds": test_deterministic_seconds,
        "test_deterministic_inference_ms_per_image": (
            1000.0 * test_deterministic_seconds / max(len(test_eval["labels"]), 1)
        ),
        "valid_deterministic_accuracy": valid_det_metrics["accuracy"],
        "valid_deterministic_macro_f1": valid_det_metrics["macro_f1"],
        "valid_deterministic_ece": valid_det_metrics["ece"],
        "valid_deterministic_brier": valid_det_metrics["brier_score"],
        "valid_deterministic_nll": valid_det_metrics["nll"],
        "deterministic_test_accuracy": test_metrics["accuracy"],
        "deterministic_test_macro_f1": test_metrics["macro_f1"],
        "deterministic_test_ece": test_metrics["ece"],
        "deterministic_test_brier": test_metrics["brier_score"],
        "deterministic_test_nll": test_metrics["nll"],
        "temperature": temperature,
        "temperature_scaled_test_accuracy": test_ts_metrics["accuracy"],
        "temperature_scaled_test_macro_f1": test_ts_metrics["macro_f1"],
        "temperature_scaled_test_ece": test_ts_metrics["ece"],
        "temperature_scaled_test_brier": test_ts_metrics["brier_score"],
        "temperature_scaled_test_nll": test_ts_metrics["nll"],
    }

    if args.mc_passes > 1:
        valid_mc_start = time.perf_counter()
        valid_mc = predict_mc_dropout(model, loaders["valid"], device, args.mc_passes)
        valid_mc_seconds = time.perf_counter() - valid_mc_start
        valid_unc = uncertainty_from_mc(valid_mc["mc_probs"])
        mc_temperature_info = fit_temperature(
            canonical_logits_from_probabilities(valid_unc["mean_probs"]),
            valid_mc["labels"],
            CLASS_NAMES,
            n_bins=args.n_bins,
            device=device,
        )
        mc_temperature = float(mc_temperature_info["temperature"])
        save_json(
            {
                "method": "pooled MC predictive distribution Temperature Scaling",
                "definition": "softmax(log(mean_mc_probabilities) / temperature)",
                "fit_split": "validation",
                "mc_passes": args.mc_passes,
                **mc_temperature_info,
            },
            output_dir / "mc_temperature_scaling.json",
        )
        valid_mc_ts_probs = temperature_scale_probabilities(
            valid_unc["mean_probs"], mc_temperature
        )
        if not np.array_equal(
            valid_unc["mean_probs"].argmax(axis=1),
            valid_mc_ts_probs.argmax(axis=1),
        ):
            raise RuntimeError("MC pooled Temperature Scaling changed validation argmax")
        evaluate_and_save(
            split_name="valid_mc_temperature_scaled",
            output_dir=output_dir,
            probs=valid_mc_ts_probs,
            labels=valid_mc["labels"],
            paths=valid_mc["paths"],
            n_bins=args.n_bins,
        )
        valid_preds = valid_unc["mean_probs"].argmax(axis=1)
        tau, tau_info = select_threshold(
            valid_unc["entropy"],
            valid_mc["labels"],
            valid_preds,
            target_auto_accuracy=args.target_auto_accuracy,
        )
        valid_metrics = evaluate_and_save(
            split_name="valid_mc",
            output_dir=output_dir,
            probs=valid_unc["mean_probs"],
            labels=valid_mc["labels"],
            paths=valid_mc["paths"],
            n_bins=args.n_bins,
            uncertainty=valid_unc,
            tau=tau,
        )

        test_mc_start = time.perf_counter()
        test_mc = predict_mc_dropout(model, loaders["test"], device, args.mc_passes)
        test_mc_seconds = time.perf_counter() - test_mc_start
        test_unc = uncertainty_from_mc(test_mc["mc_probs"])
        test_preds = test_unc["mean_probs"].argmax(axis=1)
        test_mc_metrics = evaluate_and_save(
            split_name="test_mc",
            output_dir=output_dir,
            probs=test_unc["mean_probs"],
            labels=test_mc["labels"],
            paths=test_mc["paths"],
            n_bins=args.n_bins,
            uncertainty=test_unc,
            tau=tau,
        )
        test_mc_ts_probs = temperature_scale_probabilities(
            test_unc["mean_probs"], mc_temperature
        )
        if not np.array_equal(test_preds, test_mc_ts_probs.argmax(axis=1)):
            raise RuntimeError("MC pooled Temperature Scaling changed test argmax")
        test_mc_ts_metrics = evaluate_and_save(
            split_name="test_mc_temperature_scaled",
            output_dir=output_dir,
            probs=test_mc_ts_probs,
            labels=test_mc["labels"],
            paths=test_mc["paths"],
            n_bins=args.n_bins,
        )
        triage = triage_metrics(
            test_unc["entropy"],
            test_mc["labels"],
            test_preds,
            tau=tau,
        )
        triage["uncertainty_error_auc_entropy"] = uncertainty_error_auc(
            test_unc["entropy"], test_mc["labels"], test_preds
        )
        triage["uncertainty_error_auc_epistemic"] = uncertainty_error_auc(
            test_unc["epistemic"], test_mc["labels"], test_preds
        )
        save_json({"validation_threshold": tau_info, "test_triage": triage}, output_dir / "triage.json")

        summary.update(
            {
                "mc_dropout_aggregation": "unweighted_soft_voting_probability_mean",
                "mc_dropout_soft_voting_definition": "mean_probs = (1 / mc_passes) * sum_t p_t(y | x)",
                "valid_mc_inference_seconds": valid_mc_seconds,
                "test_mc_inference_seconds": test_mc_seconds,
                "test_mc_inference_ms_per_image": (
                    1000.0 * test_mc_seconds / max(len(test_mc["labels"]), 1)
                ),
                "valid_mc_accuracy": valid_metrics["accuracy"],
                "test_mc_accuracy": test_mc_metrics["accuracy"],
                "test_mc_macro_f1": test_mc_metrics["macro_f1"],
                "test_mc_ece": test_mc_metrics["ece"],
                "test_mc_brier": test_mc_metrics["brier_score"],
                "test_mc_nll": test_mc_metrics["nll"],
                "mc50_post_aggregation_temperature": mc_temperature,
                "mc50_temperature_scaled_test_accuracy": test_mc_ts_metrics["accuracy"],
                "mc50_temperature_scaled_test_macro_f1": test_mc_ts_metrics["macro_f1"],
                "mc50_temperature_scaled_test_ece": test_mc_ts_metrics["ece"],
                "mc50_temperature_scaled_test_brier": test_mc_ts_metrics["brier_score"],
                "mc50_temperature_scaled_test_nll": test_mc_ts_metrics["nll"],
                "tau": tau,
                "triage_coverage": triage["coverage"],
                "triage_automated_accuracy": triage["automated_accuracy"],
                "triage_deferred_rate": triage["deferred_rate"],
                "uncertainty_error_auc_entropy": triage["uncertainty_error_auc_entropy"],
            }
        )

    save_json(summary, output_dir / "summary.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
