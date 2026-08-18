#!/usr/bin/env python
"""Aggregate matched-GPU inference benchmarks over five clean splits."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_LABELS = {
    "baseline": "Baseline (1 pass)",
    "deep_ensemble_5": "Deep Ensemble (5 passes)",
    "mc_dropout_50": "MC Dropout (50 passes)",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/inference_benchmark"),
    )
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def summarise(values, confidence):
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1))
    from scipy.stats import t as student_t

    critical = float(student_t.ppf((1.0 + confidence) / 2.0, len(array) - 1))
    half = critical * std / math.sqrt(len(array))
    return {
        "n": len(array),
        "mean": mean,
        "sample_std": std,
        "critical_value": critical,
        "ci_half_width": half,
        "ci_lower": mean - half,
        "ci_upper": mean + half,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    seeds = [
        int(value)
        for value in args.seeds.replace(":", " ").replace(",", " ").split()
    ]
    per_seed = []
    devices = set()
    for seed in seeds:
        seed_dir = args.results_root / f"seed_{seed}"
        if not (seed_dir / ".complete").is_file():
            raise FileNotFoundError(f"Missing benchmark completion marker: {seed_dir}")
        with (seed_dir / "summary.json").open(encoding="utf-8") as handle:
            payload = json.load(handle)
        devices.add(payload["protocol"]["device"])
        for method in METHOD_LABELS:
            per_seed.append(
                {
                    "seed": seed,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "forward_passes_per_image": payload[method][
                        "forward_passes_per_image"
                    ],
                    "milliseconds_per_image": payload[method][
                        "milliseconds_per_image_mean"
                    ],
                }
            )
        for ratio, value in payload["ratios"].items():
            per_seed.append(
                {
                    "seed": seed,
                    "method": f"ratio:{ratio}",
                    "method_label": ratio,
                    "forward_passes_per_image": "",
                    "milliseconds_per_image": value,
                }
            )

    grouped = defaultdict(list)
    for row in per_seed:
        grouped[row["method"]].append(float(row["milliseconds_per_image"]))
    aggregate = []
    for method, values in sorted(grouped.items()):
        aggregate.append(
            {
                "method": method,
                "method_label": (
                    METHOD_LABELS[method]
                    if method in METHOD_LABELS
                    else method.removeprefix("ratio:")
                ),
                "quantity": (
                    "milliseconds_per_image"
                    if method in METHOD_LABELS
                    else "paired_time_ratio"
                ),
                **summarise(values, args.confidence),
            }
        )

    args.results_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.results_root / "per_seed_timing.csv", per_seed)
    write_csv(args.results_root / "aggregate_timing.csv", aggregate)
    with (args.results_root / "aggregate_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "seeds": seeds,
                "devices": sorted(devices),
                "confidence": args.confidence,
                "ci_method": "two-sided Student-t",
                "aggregate": aggregate,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )

    methods = list(METHOD_LABELS)
    lookup = {row["method"]: row for row in aggregate}
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    x = np.arange(len(methods))
    axis.bar(
        x,
        [lookup[method]["mean"] for method in methods],
        yerr=[lookup[method]["ci_half_width"] for method in methods],
        capsize=4,
        color=["#6b7280", "#54a24b", "#4c78a8"],
    )
    axis.set_xticks(x)
    axis.set_xticklabels([METHOD_LABELS[method] for method in methods])
    axis.set_ylabel("Milliseconds per image")
    axis.set_title("Matched-GPU sequential inference cost")
    axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.results_root / "inference_time_comparison.png", dpi=args.dpi)
    plt.close(fig)
    print(json.dumps({"devices": sorted(devices), "rows": len(aggregate)}, indent=2))


if __name__ == "__main__":
    main()
