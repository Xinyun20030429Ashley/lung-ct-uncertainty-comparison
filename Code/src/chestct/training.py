import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import enable_mc_dropout


def set_seed(seed: int, deterministic: bool = False) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def move_batch(batch, device: torch.device):
    images, labels, paths = batch
    return images.to(device, non_blocking=True), labels.to(device, non_blocking=True), paths


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    count = 0
    start = time.time()

    for batch in loader:
        images, labels, _ = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        count += batch_size

    return {
        "loss": total_loss / max(count, 1),
        "accuracy": correct / max(count, 1),
        "seconds": time.time() - start,
    }


@torch.no_grad()
def evaluate_logits(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict:
    model.eval()
    total_loss = 0.0
    labels_all: List[np.ndarray] = []
    logits_all: List[np.ndarray] = []
    probs_all: List[np.ndarray] = []
    paths_all: List[str] = []
    count = 0

    for batch in loader:
        images, labels, paths = move_batch(batch, device)
        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        count += batch_size
        labels_all.append(labels.cpu().numpy())
        logits_all.append(logits.cpu().numpy())
        probs_all.append(probs.cpu().numpy())
        paths_all.extend(list(paths))

    labels_np = np.concatenate(labels_all, axis=0)
    logits_np = np.concatenate(logits_all, axis=0)
    probs_np = np.concatenate(probs_all, axis=0)
    return {
        "loss": total_loss / max(count, 1),
        "labels": labels_np,
        "logits": logits_np,
        "probs": probs_np,
        "paths": paths_all,
    }


@torch.no_grad()
def predict_mc_dropout(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    passes: int,
) -> Dict:
    model.eval()
    mc_probs: List[np.ndarray] = []
    labels_np = None
    paths_all = None

    for _ in range(passes):
        model.eval()
        enable_mc_dropout(model)
        pass_probs: List[np.ndarray] = []
        pass_labels: List[np.ndarray] = []
        pass_paths: List[str] = []
        for batch in loader:
            images, labels, paths = move_batch(batch, device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            pass_probs.append(probs.cpu().numpy())
            pass_labels.append(labels.cpu().numpy())
            pass_paths.extend(list(paths))
        mc_probs.append(np.concatenate(pass_probs, axis=0))
        if labels_np is None:
            labels_np = np.concatenate(pass_labels, axis=0)
            paths_all = pass_paths

    return {
        "mc_probs": np.stack(mc_probs, axis=0),
        "labels": labels_np,
        "paths": paths_all,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    config: Dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "config": config,
        },
        path,
    )


def load_checkpoint(path: Path, model: nn.Module, device: torch.device) -> Dict:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint
