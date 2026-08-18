from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from .metrics import compute_metrics


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not np.isfinite(temperature) or float(temperature) <= 0.0:
        raise ValueError("temperature must be finite and positive")
    scaled = logits / float(temperature)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.sum(exp, axis=1, keepdims=True)


def canonical_logits_from_probabilities(
    probabilities: np.ndarray,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Return logits whose unit-temperature softmax is the input distribution.

    A categorical distribution has logits defined only up to an additive
    constant. log(p) is therefore a canonical representative because applying
    softmax recovers p. This representation lets Temperature Scaling calibrate
    a pooled predictive distribution, such as the mean of 50 MC-Dropout
    probability vectors, without pretending that averaged network logits were
    available.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] == 0:
        raise ValueError("probabilities must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities contain non-finite values")
    if np.any(probabilities < 0.0):
        raise ValueError("probabilities contain negative values")
    row_sums = probabilities.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("each probability row must have positive mass")
    normalized = probabilities / row_sums
    clipped = np.clip(normalized, float(epsilon), 1.0)
    clipped /= clipped.sum(axis=1, keepdims=True)
    return np.log(clipped)


def temperature_scale_probabilities(
    probabilities: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Apply post-aggregation Temperature Scaling to categorical probabilities."""
    logits = canonical_logits_from_probabilities(probabilities)
    return softmax_logits(logits, temperature=temperature)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    class_names,
    n_bins: int,
    device: torch.device,
) -> Dict:
    logits_tensor = torch.as_tensor(logits, dtype=torch.float32, device=device)
    labels_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)
    log_temperature = nn.Parameter(torch.zeros(1, device=device))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.01, max_iter=200)

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        loss = criterion(logits_tensor / temperature, labels_tensor)
        loss.backward()
        return loss

    before_probs = softmax_logits(logits, temperature=1.0)
    before_metrics = compute_metrics(before_probs, labels, class_names, n_bins=n_bins)
    optimizer.step(closure)
    temperature = float(torch.exp(log_temperature.detach()).cpu().item())
    after_probs = softmax_logits(logits, temperature=temperature)
    after_metrics = compute_metrics(after_probs, labels, class_names, n_bins=n_bins)

    return {
        "temperature": temperature,
        "validation_before": {
            "nll": before_metrics["nll"],
            "ece": before_metrics["ece"],
            "brier_score": before_metrics["brier_score"],
            "accuracy": before_metrics["accuracy"],
        },
        "validation_after": {
            "nll": after_metrics["nll"],
            "ece": after_metrics["ece"],
            "brier_score": after_metrics["brier_score"],
            "accuracy": after_metrics["accuracy"],
        },
    }
