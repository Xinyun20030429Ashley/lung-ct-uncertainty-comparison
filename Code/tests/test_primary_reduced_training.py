"""Unit tests for the primary reduced-training summary calculations."""

import math

from summarize_primary_reduced_training import (
    degradation,
    difference_in_degradation,
    summarise,
)


def test_degradation_uses_metric_specific_direction() -> None:
    """A positive value must always mean that the reduced condition is worse."""

    assert math.isclose(degradation(0.70, 0.90, "accuracy"), 0.20)
    assert math.isclose(degradation(0.60, 0.80, "macro_f1"), 0.20)
    assert math.isclose(degradation(0.80, 0.30, "nll"), 0.50)
    assert math.isclose(degradation(0.40, 0.20, "brier_score"), 0.20)


def test_summarise_uses_two_sided_student_t_interval() -> None:
    """Five repetitions use the four-degree-of-freedom Student-t critical value."""

    result = summarise([1, 2, 3, 4, 5], confidence=0.95)
    assert result["n"] == 5
    assert math.isclose(result["mean"], 3.0)
    assert math.isclose(result["critical_value"], 2.7764451051977987)
    assert math.isclose(result["ci_half_width"], 1.963243161477561)


def test_difference_in_degradation_preserves_candidate_minus_reference() -> None:
    """Positive interactions mean that DE-WS deteriorated more than its comparator."""

    rows = []
    methods = ("baseline", "baseline_ts", "mc_dropout_mc", "deep_ensemble_ws")
    for seed in range(5):
        for train_percent in (80.0, 60.0, 50.0, 20.0):
            for method in methods:
                for metric in ("accuracy", "macro_f1", "nll", "brier_score", "ece"):
                    rows.append(
                        {
                            "split_seed": seed,
                            "train_percent": train_percent,
                            "method": method,
                            "metric": metric,
                            "degradation": 0.2
                            if method == "deep_ensemble_ws"
                            else 0.1,
                        }
                    )

    per_seed, summary = difference_in_degradation(rows, confidence=0.95)
    assert len(per_seed) == 5 * 4 * 3 * 5
    assert len(summary) == 4 * 3 * 5
    assert all(
        math.isclose(row["difference_in_degradation"], 0.1)
        for row in per_seed
    )
    assert all(math.isclose(row["mean"], 0.1) for row in summary)
