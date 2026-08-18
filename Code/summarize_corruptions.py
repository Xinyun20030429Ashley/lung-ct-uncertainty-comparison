#!/usr/bin/env python
"""Aggregate corruption experiments across paired random seeds.

The script reports two-sided Student-t confidence intervals across repeated
split/training seeds, not confidence intervals across individual test images. It also
reports paired method differences because every method uses the same split seed.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t


DEFAULT_METRICS = [
    "accuracy",
    "macro_f1",
    "nll",
    "brier_score",
    "ece",
    "classwise_ece",
    "error_auroc_confidence",
    "error_auprc_confidence",
    "error_auroc_entropy",
    "error_auprc_entropy",
    "error_auroc_epistemic",
    "error_auprc_epistemic",
    "aurc_confidence",
    "aurc_entropy",
    "aurc_epistemic",
    "mean_predictive_entropy",
    "mean_epistemic_uncertainty",
    "inference_seconds",
    "milliseconds_per_image",
    "accuracy_drop_from_clean",
    "macro_f1_drop_from_clean",
    "nll_change_from_clean",
    "ece_change_from_clean",
    "brier_change_from_clean",
]

DEFAULT_PLOT_METRICS = [
    "accuracy",
    "macro_f1",
    "nll",
    "brier_score",
    "ece",
    "mean_predictive_entropy",
    "mean_epistemic_uncertainty",
]

IDENTITY_FIELDS = ("corruption", "severity", "corruption_parameter", "method")
METHOD_ORDER = (
    "deterministic",
    "temperature_scaled",
    "mc_dropout_single",
    "mc_dropout_single_ts",
    "mc_dropout",
    "mc_dropout_ts",
)
METHOD_LABELS = {
    "deterministic": "Baseline",
    "temperature_scaled": "Baseline + TS",
    "mc_dropout_single": "MC checkpoint, single pass",
    "mc_dropout_single_ts": "MC checkpoint, single pass + TS",
    "mc_dropout": "MC-50",
    "mc_dropout_ts": "MC-50 + TS",
}
# In addition to every method versus the CLI-selected reference, retain the
# within-checkpoint contrasts needed to isolate post-hoc calibration and MC
# sampling. Pairs are (comparison, reference).
DIRECT_METHOD_COMPARISONS = (
    ("temperature_scaled", "deterministic"),
    ("mc_dropout_single", "deterministic"),
    ("mc_dropout_single_ts", "mc_dropout_single"),
    ("mc_dropout", "mc_dropout_single"),
    ("mc_dropout_ts", "mc_dropout"),
)
CORRUPTION_ORDER = (
    "gaussian_noise",
    "gaussian_blur",
    "contrast_reduction",
    "jpeg_compression",
)

RISK_COVERAGE_METRICS = (
    "coverage",
    "retained_count",
    "risk",
    "selective_accuracy",
    "uncertainty_threshold",
)

# These signals answer the proposed fixed-coverage triage comparison.  The
# loader and aggregate CSV retain every signal written by the evaluator; this
# subset is used only to give the plots a focused, stable comparison.
PRIMARY_RISK_SIGNALS = (
    ("deterministic", "confidence_uncertainty", "Deterministic confidence"),
    (
        "temperature_scaled",
        "confidence_uncertainty",
        "Temperature-scaled confidence",
    ),
    (
        "mc_dropout_single",
        "confidence_uncertainty",
        "MC single-pass confidence",
    ),
    (
        "mc_dropout_single_ts",
        "confidence_uncertainty",
        "MC single-pass TS confidence",
    ),
    ("mc_dropout", "predictive_entropy", "MC predictive entropy"),
    (
        "mc_dropout",
        "epistemic_mutual_information",
        "MC epistemic mutual information",
    ),
    (
        "mc_dropout_ts",
        "confidence_uncertainty",
        "MC-50 TS confidence",
    ),
)
PRIMARY_RISK_LABELS = {
    (method, signal): label for method, signal, label in PRIMARY_RISK_SIGNALS
}
REFERENCE_RISK_SIGNAL = PRIMARY_RISK_SIGNALS[0]
RISK_DIFFERENCE_METRICS = ("risk", "selective_accuracy")

TIMING_REFERENCE_METHOD = "deterministic"
TIMING_COMPARISON_METHOD = "mc_dropout"
TIMING_RATIO_DEFINITION = (
    "mc_dropout_inference_seconds / deterministic_inference_seconds"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate clean/corruption evaluation over repeated split seeds."
    )
    parser.add_argument("--input-root", default="results/clean_corruptions")
    parser.add_argument("--output-dir", default="results/clean_corruptions/aggregate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--plot-metrics", nargs="+", default=DEFAULT_PLOT_METRICS)
    parser.add_argument("--reference-method", default="deterministic")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument(
        "--risk-plot-coverage",
        type=float,
        default=0.75,
        help=(
            "Requested automated coverage shown in the selective-risk severity "
            "plot (default: 0.75)."
        ),
    )
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be in (0, 1)")
    if not args.seeds:
        parser.error("at least one seed is required")
    if not 0.0 < args.risk_plot_coverage <= 1.0:
        parser.error("--risk-plot-coverage must be in (0, 1]")
    return args


def finite_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def normalize_identity(row: Mapping[str, str]) -> Tuple[str, int, Optional[float], str]:
    return (
        str(row["corruption"]),
        int(row["severity"]),
        finite_float(row.get("corruption_parameter")),
        str(row["method"]),
    )


def load_seed_rows(path: Path, seed: int) -> List[Dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(IDENTITY_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = []
        seen = set()
        for raw in reader:
            identity = normalize_identity(raw)
            if identity in seen:
                raise ValueError(f"Duplicate condition/method in {path}: {identity}")
            seen.add(identity)
            row = dict(raw)
            row["seed"] = seed
            row["_identity"] = identity
            rows.append(row)
    if not rows:
        raise ValueError(f"No result rows found in {path}")
    return rows


def discover_rows(
    input_root: Path, seeds: Sequence[int], allow_missing: bool
) -> Tuple[List[Dict], List[int]]:
    all_rows: List[Dict] = []
    loaded_seeds = []
    expected_identities = None
    for seed in seeds:
        path = input_root / f"seed_{seed}" / "corruption_summary.csv"
        if not path.exists():
            if allow_missing:
                print(f"warning: missing seed {seed}: {path}")
                continue
            raise FileNotFoundError(
                f"Missing seed result: {path}. Use --allow-missing only for a provisional summary."
            )
        rows = load_seed_rows(path, seed)
        identities = {row["_identity"] for row in rows}
        if expected_identities is None:
            expected_identities = identities
        elif identities != expected_identities:
            missing = sorted(expected_identities - identities, key=str)
            extra = sorted(identities - expected_identities, key=str)
            raise ValueError(
                f"Seed {seed} has a different evaluation grid; missing={missing}, extra={extra}"
            )
        all_rows.extend(rows)
        loaded_seeds.append(seed)
    if not loaded_seeds:
        raise RuntimeError("No completed seed results were found")
    return all_rows, loaded_seeds


def discover_mc_passes(input_root: Path, loaded_seeds: Sequence[int]) -> Optional[int]:
    """Read and cross-check the MC pass count recorded by each evaluator run."""

    values = {}
    for seed in loaded_seeds:
        path = input_root / f"seed_{seed}" / "config.json"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        raw_value = config.get("mc_passes")
        if raw_value is None:
            continue
        try:
            value = int(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} has invalid mc_passes={raw_value!r}") from exc
        if value <= 0 or float(raw_value) != value:
            raise ValueError(f"{path} has invalid mc_passes={raw_value!r}")
        values[int(seed)] = value

    if not values:
        return None
    if len(values) != len(loaded_seeds):
        missing = sorted(set(int(seed) for seed in loaded_seeds) - set(values))
        raise ValueError(
            "Cannot reproducibly label MC timing because config.json/mc_passes "
            f"is missing for seeds {missing}"
        )
    unique = set(values.values())
    if len(unique) != 1:
        raise ValueError(f"Inconsistent mc_passes across seeds: {values}")
    return unique.pop()


def load_risk_coverage_rows(
    path: Path,
    seed: int,
    condition_identity: Tuple[str, int, Optional[float], str],
) -> List[Dict]:
    """Load one method's selective-risk table and attach its condition identity."""

    required = {
        "uncertainty_signal",
        "requested_coverage",
        *RISK_COVERAGE_METRICS,
    }
    corruption, severity, parameter, method = condition_identity
    rows = []
    seen = set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for raw in reader:
            signal = str(raw["uncertainty_signal"])
            requested_coverage = finite_float(raw.get("requested_coverage"))
            if requested_coverage is None or not 0.0 < requested_coverage <= 1.0:
                raise ValueError(
                    f"{path} has invalid requested coverage: "
                    f"{raw.get('requested_coverage')!r}"
                )
            row_identity = signal, requested_coverage
            if row_identity in seen:
                raise ValueError(
                    f"Duplicate signal/requested coverage in {path}: {row_identity}"
                )
            seen.add(row_identity)
            row = dict(raw)
            row.update(
                {
                    "seed": seed,
                    "corruption": corruption,
                    "severity": severity,
                    "corruption_parameter": parameter,
                    "method": method,
                    "uncertainty_signal": signal,
                    "requested_coverage": requested_coverage,
                    "_risk_identity": (
                        corruption,
                        severity,
                        parameter,
                        method,
                        signal,
                        requested_coverage,
                    ),
                }
            )
            for metric in RISK_COVERAGE_METRICS:
                if finite_float(row.get(metric)) is None:
                    raise ValueError(
                        f"{path} has a missing or non-finite {metric!r} value"
                    )
            rows.append(row)
    if not rows:
        raise ValueError(f"No risk-coverage rows found in {path}")
    return rows


def discover_risk_coverage_rows(
    input_root: Path,
    summary_rows: Sequence[Mapping],
    loaded_seeds: Sequence[int],
    allow_missing: bool,
) -> List[Dict]:
    """Discover per-condition risk tables and verify a matched grid over seeds.

    Requested coverage, rather than realised coverage, forms part of the grid.
    This matters when split sizes differ and ``ceil(coverage * n) / n`` is not
    identical between repetitions.
    """

    loaded_seed_set = set(int(seed) for seed in loaded_seeds)
    paths = []
    for summary_row in summary_rows:
        seed = int(summary_row["seed"])
        if seed not in loaded_seed_set:
            continue
        corruption, severity, parameter, method = summary_row["_identity"]
        path = (
            input_root
            / f"seed_{seed}"
            / f"{corruption}_severity_{severity}"
            / f"{method}_risk_coverage.csv"
        )
        paths.append((path, seed, (corruption, severity, parameter, method)))

    existing_count = sum(path.exists() for path, _, _ in paths)
    if existing_count == 0:
        print(
            "warning: no *_risk_coverage.csv files found; "
            "skipping fixed-coverage aggregation"
        )
        return []

    all_rows = []
    missing_paths = []
    for path, seed, identity in paths:
        if not path.exists():
            missing_paths.append(path)
            continue
        all_rows.extend(load_risk_coverage_rows(path, seed, identity))

    if missing_paths and not allow_missing:
        preview = ", ".join(str(path) for path in missing_paths[:3])
        suffix = "" if len(missing_paths) <= 3 else f" (+{len(missing_paths) - 3} more)"
        raise FileNotFoundError(
            f"Missing {len(missing_paths)} risk-coverage tables: {preview}{suffix}. "
            "Use --allow-missing only for a provisional summary."
        )
    if missing_paths:
        print(
            f"warning: missing {len(missing_paths)} risk-coverage tables; "
            "the provisional aggregate may have unequal n"
        )

    grid_by_seed: Dict[int, set] = defaultdict(set)
    for row in all_rows:
        grid_by_seed[int(row["seed"])].add(row["_risk_identity"])
    populated_seeds = [seed for seed in loaded_seeds if grid_by_seed.get(int(seed))]
    if populated_seeds and not allow_missing:
        reference_seed = int(populated_seeds[0])
        reference_grid = grid_by_seed[reference_seed]
        for seed in populated_seeds[1:]:
            seed = int(seed)
            if grid_by_seed[seed] != reference_grid:
                missing = sorted(reference_grid - grid_by_seed[seed], key=str)
                extra = sorted(grid_by_seed[seed] - reference_grid, key=str)
                raise ValueError(
                    f"Seed {seed} has a different risk-coverage grid from seed "
                    f"{reference_seed}; missing={missing}, extra={extra}"
                )
    return all_rows


def mean_t_interval(values: Sequence[float], confidence: float) -> Dict:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    count = int(len(array))
    if count == 0:
        raise ValueError("Cannot summarize an empty metric")
    mean = float(array.mean())
    if count > 1:
        standard_deviation = float(array.std(ddof=1))
        critical = float(student_t.ppf((1.0 + confidence) / 2.0, df=count - 1))
        half_width = float(critical * standard_deviation / math.sqrt(count))
        low, high = mean - half_width, mean + half_width
    else:
        standard_deviation = critical = half_width = low = high = None
    return {
        "n": count,
        "mean": mean,
        "standard_deviation": standard_deviation,
        "t_critical": critical,
        "ci_half_width": half_width,
        "ci_low": low,
        "ci_high": high,
        "formatted": (
            f"{mean:.4f} ± {half_width:.4f}"
            if half_width is not None
            else f"{mean:.4f} (n=1; CI unavailable)"
        ),
    }


def condition_sort_key(identity: Tuple[str, int, Optional[float], str]):
    corruption, severity, _, method = identity
    corruption_rank = (
        -1 if corruption == "clean" else CORRUPTION_ORDER.index(corruption)
    )
    method_rank = (
        METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER)
    )
    return corruption_rank, severity, method_rank, method


def aggregate_metrics(
    rows: Sequence[Mapping], metrics: Sequence[str], confidence: float
) -> List[Dict]:
    grouped: Dict[Tuple, List[Mapping]] = defaultdict(list)
    for row in rows:
        grouped[row["_identity"]].append(row)

    output = []
    for identity in sorted(grouped, key=condition_sort_key):
        corruption, severity, parameter, method = identity
        for metric in metrics:
            values = [finite_float(row.get(metric)) for row in grouped[identity]]
            values = [value for value in values if value is not None]
            if not values:
                continue
            stats = mean_t_interval(values, confidence)
            output.append(
                {
                    "corruption": corruption,
                    "severity": severity,
                    "corruption_parameter": parameter,
                    "method": method,
                    "metric": metric,
                    **stats,
                }
            )
    return output


def risk_coverage_sort_key(
    identity: Tuple[str, int, Optional[float], str, str, float]
):
    corruption, severity, parameter, method, signal, requested_coverage = identity
    primary_rank = next(
        (
            index
            for index, (candidate_method, candidate_signal, _) in enumerate(
                PRIMARY_RISK_SIGNALS
            )
            if (candidate_method, candidate_signal) == (method, signal)
        ),
        len(PRIMARY_RISK_SIGNALS),
    )
    return (
        *condition_sort_key((corruption, severity, parameter, method)),
        primary_rank,
        signal,
        requested_coverage,
    )


def aggregate_risk_coverage(
    rows: Sequence[Mapping], confidence: float
) -> List[Dict]:
    """Aggregate selective risk at matched *requested* coverage over seeds."""

    grouped: Dict[Tuple, List[Mapping]] = defaultdict(list)
    for row in rows:
        grouped[row["_risk_identity"]].append(row)

    output = []
    for identity in sorted(grouped, key=risk_coverage_sort_key):
        (
            corruption,
            severity,
            parameter,
            method,
            signal,
            requested_coverage,
        ) = identity
        row = {
            "corruption": corruption,
            "severity": severity,
            "corruption_parameter": parameter,
            "method": method,
            "uncertainty_signal": signal,
            "comparison_label": PRIMARY_RISK_LABELS.get(
                (method, signal), f"{method}: {signal}"
            ),
            "requested_coverage": requested_coverage,
            "seeds": ",".join(
                str(int(item["seed"]))
                for item in sorted(grouped[identity], key=lambda item: int(item["seed"]))
            ),
        }
        for metric in RISK_COVERAGE_METRICS:
            values = [finite_float(item.get(metric)) for item in grouped[identity]]
            values = [value for value in values if value is not None]
            if not values:
                continue
            stats = mean_t_interval(values, confidence)
            for statistic, value in stats.items():
                row[f"{metric}_{statistic}"] = value
        output.append(row)
    return output


def paired_risk_coverage_differences(
    rows: Sequence[Mapping], confidence: float
) -> List[Dict]:
    """Compare primary triage signals using within-seed paired differences.

    Pairing is performed at the condition, requested-coverage, and seed level.
    The first entry in :data:`PRIMARY_RISK_SIGNALS` is the fixed reference, and
    every reported difference is ``comparison - reference``.  Realised
    coverage is deliberately not used as a key because finite test-set sizes
    can make it differ slightly between seeds at the same requested coverage.
    """

    primary_keys = {
        (method, signal) for method, signal, _ in PRIMARY_RISK_SIGNALS
    }
    reference_method, reference_signal, reference_label = REFERENCE_RISK_SIGNAL
    reference_key = reference_method, reference_signal

    by_pairing_key: Dict[
        Tuple[str, int, Optional[float], float, int],
        Dict[Tuple[str, str], Mapping],
    ] = defaultdict(dict)
    for row in rows:
        method_signal = str(row["method"]), str(row["uncertainty_signal"])
        if method_signal not in primary_keys:
            continue
        key = (
            str(row["corruption"]),
            int(row["severity"]),
            finite_float(row.get("corruption_parameter")),
            float(row["requested_coverage"]),
            int(row["seed"]),
        )
        if method_signal in by_pairing_key[key]:
            raise ValueError(
                "Duplicate primary risk signal for paired comparison: "
                f"key={key}, method/signal={method_signal}"
            )
        by_pairing_key[key][method_signal] = row

    condition_coverages = {
        key[:4] for key in by_pairing_key
    }
    output = []
    for condition_coverage in sorted(
        condition_coverages,
        key=lambda item: (
            condition_sort_key((*item[:3], reference_method)),
            item[3],
        ),
    ):
        corruption, severity, parameter, requested_coverage = condition_coverage
        paired_keys = sorted(
            (
                key
                for key in by_pairing_key
                if key[:4] == condition_coverage
            ),
            key=lambda key: key[4],
        )
        for comparison_method, comparison_signal, comparison_label in (
            PRIMARY_RISK_SIGNALS[1:]
        ):
            comparison_key = comparison_method, comparison_signal
            for metric in RISK_DIFFERENCE_METRICS:
                differences = []
                paired_seeds = []
                for key in paired_keys:
                    signal_rows = by_pairing_key[key]
                    if reference_key not in signal_rows or comparison_key not in signal_rows:
                        continue
                    reference = finite_float(signal_rows[reference_key].get(metric))
                    comparison = finite_float(signal_rows[comparison_key].get(metric))
                    if reference is None or comparison is None:
                        continue
                    differences.append(comparison - reference)
                    paired_seeds.append(key[4])
                if not differences:
                    continue
                output.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "corruption_parameter": parameter,
                        "requested_coverage": requested_coverage,
                        "reference_method": reference_method,
                        "reference_uncertainty_signal": reference_signal,
                        "reference_label": reference_label,
                        "comparison_method": comparison_method,
                        "comparison_uncertainty_signal": comparison_signal,
                        "comparison_label": comparison_label,
                        "difference_definition": "comparison_minus_reference",
                        "metric": metric,
                        "paired_seeds": ",".join(str(seed) for seed in paired_seeds),
                        **mean_t_interval(differences, confidence),
                    }
                )
    return output


def paired_method_differences(
    rows: Sequence[Mapping],
    metrics: Sequence[str],
    confidence: float,
    reference_method: str,
) -> List[Dict]:
    by_condition_seed: Dict[
        Tuple[str, int, Optional[float], int], Dict[str, Mapping]
    ] = defaultdict(dict)
    for row in rows:
        corruption, severity, parameter, method = row["_identity"]
        key = corruption, severity, parameter, int(row["seed"])
        by_condition_seed[key][method] = row

    condition_methods: Dict[Tuple[str, int, Optional[float]], set] = defaultdict(set)
    for (corruption, severity, parameter, _), methods in by_condition_seed.items():
        condition_methods[(corruption, severity, parameter)].update(methods)

    output = []
    for condition, methods in sorted(
        condition_methods.items(),
        key=lambda item: condition_sort_key((*item[0], reference_method)),
    ):
        corruption, severity, parameter = condition
        if reference_method not in methods:
            raise ValueError(
                f"Reference method {reference_method!r} is missing for {condition}"
            )
        comparison_pairs = {
            (method, reference_method)
            for method in methods
            if method != reference_method
        }
        comparison_pairs.update(
            (comparison, reference)
            for comparison, reference in DIRECT_METHOD_COMPARISONS
            if comparison in methods and reference in methods
        )
        for method, pair_reference in sorted(
            comparison_pairs,
            key=lambda pair: (
                METHOD_ORDER.index(pair[0])
                if pair[0] in METHOD_ORDER
                else len(METHOD_ORDER),
                METHOD_ORDER.index(pair[1])
                if pair[1] in METHOD_ORDER
                else len(METHOD_ORDER),
                pair,
            ),
        ):
            for metric in metrics:
                differences = []
                paired_seeds = []
                for key, method_rows in by_condition_seed.items():
                    if key[:3] != condition:
                        continue
                    if pair_reference not in method_rows or method not in method_rows:
                        continue
                    reference = finite_float(method_rows[pair_reference].get(metric))
                    comparison = finite_float(method_rows[method].get(metric))
                    if reference is None or comparison is None:
                        continue
                    differences.append(comparison - reference)
                    paired_seeds.append(key[3])
                if not differences:
                    continue
                stats = mean_t_interval(differences, confidence)
                output.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "corruption_parameter": parameter,
                        "comparison_method": method,
                        "reference_method": pair_reference,
                        "comparison": f"{method}_minus_{pair_reference}",
                        "metric": metric,
                        "paired_seeds": ",".join(str(seed) for seed in paired_seeds),
                        **stats,
                    }
                )
    return output


def aggregate_timing_ratios(
    rows: Sequence[Mapping],
    confidence: float,
    reference_method: str = TIMING_REFERENCE_METHOD,
    comparison_method: str = TIMING_COMPARISON_METHOD,
    mc_passes: Optional[int] = None,
) -> Dict:
    """Aggregate paired MC/deterministic inference-time ratios.

    A ratio is first calculated within every seed and corruption condition so
    that differences in split size or machine speed cannot be mixed across
    seeds.  The condition summaries are Student-t intervals over those paired
    ratios.  The overall ratio for a seed is deliberately calculated as

    ``sum(MC inference seconds) / sum(deterministic inference seconds)``

    over all evaluated conditions; it is not the unweighted mean of the
    condition ratios.
    """

    by_condition_seed: Dict[
        Tuple[str, int, Optional[float], int], Dict[str, Mapping]
    ] = defaultdict(dict)
    available_methods = set()
    for row in rows:
        corruption, severity, parameter, method = row["_identity"]
        available_methods.add(method)
        key = corruption, severity, parameter, int(row["seed"])
        if method in by_condition_seed[key]:
            raise ValueError(
                "Duplicate method row while aggregating timing ratios: "
                f"condition/seed={key}, method={method!r}"
            )
        by_condition_seed[key][method] = row

    empty_result = {
        "definition": TIMING_RATIO_DEFINITION,
        "reference_method": reference_method,
        "comparison_method": comparison_method,
        "mc_passes": mc_passes,
        "condition_count": 0,
        "per_seed_condition_ratios": [],
        "condition_summaries": [],
        "per_seed_overall_ratios": [],
        "overall_summary": None,
        "summary_rows": [],
    }
    # A deterministic-only evaluation is a supported mode of the evaluator.
    # In that case there is no timing comparison to aggregate.
    if comparison_method not in available_methods:
        return empty_result
    if reference_method not in available_methods:
        raise ValueError(
            f"Timing reference method {reference_method!r} is absent while "
            f"comparison method {comparison_method!r} is present"
        )

    conditions = sorted(
        {key[:3] for key in by_condition_seed},
        key=lambda condition: condition_sort_key((*condition, reference_method)),
    )
    seeds = sorted({key[3] for key in by_condition_seed})
    per_seed_condition = []
    condition_summaries = []

    for corruption, severity, parameter in conditions:
        ratios = []
        paired_seeds = []
        for seed in seeds:
            key = corruption, severity, parameter, seed
            method_rows = by_condition_seed.get(key, {})
            missing = {
                reference_method,
                comparison_method,
            } - set(method_rows)
            if missing:
                raise ValueError(
                    "Cannot form paired timing ratio for "
                    f"condition/seed={key}; missing methods={sorted(missing)}"
                )
            reference_seconds = finite_float(
                method_rows[reference_method].get("inference_seconds")
            )
            comparison_seconds = finite_float(
                method_rows[comparison_method].get("inference_seconds")
            )
            if reference_seconds is None or reference_seconds <= 0.0:
                raise ValueError(
                    "Deterministic inference_seconds must be finite and positive "
                    f"for condition/seed={key}; got {reference_seconds!r}"
                )
            if comparison_seconds is None or comparison_seconds <= 0.0:
                raise ValueError(
                    "MC inference_seconds must be finite and positive for "
                    f"condition/seed={key}; got {comparison_seconds!r}"
                )
            ratio = comparison_seconds / reference_seconds
            ratios.append(ratio)
            paired_seeds.append(seed)
            per_seed_condition.append(
                {
                    "seed": seed,
                    "corruption": corruption,
                    "severity": severity,
                    "corruption_parameter": parameter,
                    "deterministic_inference_seconds": reference_seconds,
                    "mc_dropout_inference_seconds": comparison_seconds,
                    "timing_ratio": ratio,
                }
            )

        condition_summaries.append(
            {
                "scope": "condition",
                "corruption": corruption,
                "severity": severity,
                "corruption_parameter": parameter,
                "condition_count": 1,
                "ratio_definition": TIMING_RATIO_DEFINITION,
                "mc_passes": mc_passes,
                "paired_seeds": ",".join(str(seed) for seed in paired_seeds),
                **mean_t_interval(ratios, confidence),
            }
        )

    raw_by_seed: Dict[int, List[Mapping]] = defaultdict(list)
    for row in per_seed_condition:
        raw_by_seed[int(row["seed"])].append(row)

    per_seed_overall = []
    for seed in seeds:
        seed_rows = raw_by_seed[seed]
        if len(seed_rows) != len(conditions):
            raise ValueError(
                f"Seed {seed} has timing for {len(seed_rows)} of "
                f"{len(conditions)} conditions"
            )
        deterministic_sum = float(
            sum(row["deterministic_inference_seconds"] for row in seed_rows)
        )
        mc_sum = float(sum(row["mc_dropout_inference_seconds"] for row in seed_rows))
        per_seed_overall.append(
            {
                "seed": seed,
                "condition_count": len(seed_rows),
                "deterministic_inference_seconds_sum": deterministic_sum,
                "mc_dropout_inference_seconds_sum": mc_sum,
                "timing_ratio": mc_sum / deterministic_sum,
            }
        )

    overall_stats = mean_t_interval(
        [row["timing_ratio"] for row in per_seed_overall], confidence
    )
    overall_summary = {
        "scope": "overall_summed_conditions",
        "corruption": "all_conditions",
        "severity": None,
        "corruption_parameter": None,
        "condition_count": len(conditions),
        "ratio_definition": TIMING_RATIO_DEFINITION,
        "mc_passes": mc_passes,
        "paired_seeds": ",".join(str(seed) for seed in seeds),
        **overall_stats,
    }
    return {
        "definition": TIMING_RATIO_DEFINITION,
        "reference_method": reference_method,
        "comparison_method": comparison_method,
        "mc_passes": mc_passes,
        "condition_count": len(conditions),
        "per_seed_condition_ratios": per_seed_condition,
        "condition_summaries": condition_summaries,
        "per_seed_overall_ratios": per_seed_overall,
        "overall_summary": overall_summary,
        "summary_rows": [*condition_summaries, overall_summary],
    }


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def plot_metric_curves(
    aggregate_rows: Sequence[Mapping],
    metric: str,
    output_dir: Path,
    dpi: int,
    confidence: float,
) -> Optional[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {
        (row["corruption"], int(row["severity"]), row["method"]): row
        for row in aggregate_rows
        if row["metric"] == metric
    }
    if not lookup:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    colors = {
        "deterministic": "#4C72B0",
        "temperature_scaled": "#55A868",
        "mc_dropout_single": "#DD8452",
        "mc_dropout_single_ts": "#937860",
        "mc_dropout": "#C44E52",
        "mc_dropout_ts": "#DA8BC3",
    }
    plotted_any = False
    for axis, corruption in zip(axes.ravel(), CORRUPTION_ORDER):
        for method in METHOD_ORDER:
            points = []
            clean = lookup.get(("clean", 0, method))
            if clean is not None:
                points.append((0, clean))
            points.extend(
                (severity, lookup[(corruption, severity, method)])
                for severity in range(1, 6)
                if (corruption, severity, method) in lookup
            )
            if not points:
                continue
            x = np.asarray([point[0] for point in points])
            means = np.asarray([point[1]["mean"] for point in points], dtype=float)
            half_widths = np.asarray(
                [
                    point[1]["ci_half_width"]
                    if point[1]["ci_half_width"] is not None
                    else np.nan
                    for point in points
                ],
                dtype=float,
            )
            axis.plot(
                x,
                means,
                marker="o",
                linewidth=2,
                color=colors.get(method),
                label=METHOD_LABELS.get(method, method.replace("_", " ")),
            )
            finite = np.isfinite(half_widths)
            if finite.any():
                axis.fill_between(
                    x[finite],
                    means[finite] - half_widths[finite],
                    means[finite] + half_widths[finite],
                    color=colors.get(method),
                    alpha=0.16,
                )
            plotted_any = True
        axis.set_title(corruption.replace("_", " "))
        axis.set_xticks(range(0, 6))
        axis.set_xlabel("Severity (0 = clean)")
        axis.set_ylabel(metric.replace("_", " "))
        axis.grid(alpha=0.25)

    if not plotted_any:
        plt.close(fig)
        return None
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if not handles:
        for axis in axes.ravel()[1:]:
            handles, labels = axis.get_legend_handles_labels()
            if handles:
                break
    fig.suptitle(
        f"{metric.replace('_', ' ').title()}: mean and t-based "
        f"{100.0 * confidence:g}% CI",
        y=0.995,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=max(1, min(3, len(labels))),
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    output_path = output_dir / "plots" / f"{metric}_by_severity.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def _risk_plot_style():
    colors = {
        ("deterministic", "confidence_uncertainty"): "#4C72B0",
        ("temperature_scaled", "confidence_uncertainty"): "#55A868",
        ("mc_dropout_single", "confidence_uncertainty"): "#DD8452",
        ("mc_dropout_single_ts", "confidence_uncertainty"): "#937860",
        ("mc_dropout", "predictive_entropy"): "#C44E52",
        ("mc_dropout", "epistemic_mutual_information"): "#8172B3",
        ("mc_dropout_ts", "confidence_uncertainty"): "#DA8BC3",
    }
    return colors


def plot_clean_risk_coverage(
    aggregate_rows: Sequence[Mapping],
    output_dir: Path,
    dpi: int,
    confidence: float,
) -> Optional[Path]:
    """Compare the pre-specified triage signals on clean test images."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = {
        (method, signal): label for method, signal, label in PRIMARY_RISK_SIGNALS
    }
    selected = [
        row
        for row in aggregate_rows
        if row["corruption"] == "clean"
        and (row["method"], row["uncertainty_signal"]) in primary
    ]
    if not selected:
        return None

    colors = _risk_plot_style()
    fig, axis = plt.subplots(figsize=(8.5, 5.5))
    plotted = False
    for method, signal, label in PRIMARY_RISK_SIGNALS:
        points = sorted(
            (
                row
                for row in selected
                if row["method"] == method and row["uncertainty_signal"] == signal
            ),
            key=lambda row: float(row["requested_coverage"]),
        )
        if not points:
            continue
        x = np.asarray([float(row["requested_coverage"]) for row in points])
        means = np.asarray([float(row["risk_mean"]) for row in points])
        half_widths = np.asarray(
            [
                float(row["risk_ci_half_width"])
                if row.get("risk_ci_half_width") is not None
                else np.nan
                for row in points
            ]
        )
        color = colors[(method, signal)]
        axis.plot(x, means, marker="o", linewidth=2, color=color, label=label)
        finite = np.isfinite(half_widths)
        if finite.any():
            axis.fill_between(
                x[finite],
                np.clip(means[finite] - half_widths[finite], 0.0, 1.0),
                np.clip(means[finite] + half_widths[finite], 0.0, 1.0),
                color=color,
                alpha=0.14,
            )
        plotted = True

    if not plotted:
        plt.close(fig)
        return None
    axis.set_xlabel("Requested automated coverage")
    axis.set_ylabel("Selective risk (error rate among retained cases)")
    axis.set_xlim(0.0, 1.02)
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    axis.set_title(
        f"Clean-data risk–coverage comparison (mean and {100 * confidence:g}% t CI)"
    )
    fig.tight_layout()
    output_path = output_dir / "plots" / "clean_risk_coverage.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_selective_risk_by_severity(
    aggregate_rows: Sequence[Mapping],
    requested_coverage: float,
    output_dir: Path,
    dpi: int,
    confidence: float,
) -> Optional[Path]:
    """Plot fixed-coverage selective risk as image quality deteriorates."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [
        row
        for row in aggregate_rows
        if (row["method"], row["uncertainty_signal"]) in PRIMARY_RISK_LABELS
        and math.isclose(
            float(row["requested_coverage"]),
            requested_coverage,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ]
    if not selected:
        return None

    lookup = {
        (
            row["corruption"],
            int(row["severity"]),
            row["method"],
            row["uncertainty_signal"],
        ): row
        for row in selected
    }
    colors = _risk_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    plotted_any = False
    for axis, corruption in zip(axes.ravel(), CORRUPTION_ORDER):
        for method, signal, label in PRIMARY_RISK_SIGNALS:
            points = []
            clean = lookup.get(("clean", 0, method, signal))
            if clean is not None:
                points.append((0, clean))
            points.extend(
                (severity, lookup[(corruption, severity, method, signal)])
                for severity in range(1, 6)
                if (corruption, severity, method, signal) in lookup
            )
            if not points:
                continue
            x = np.asarray([point[0] for point in points])
            means = np.asarray([float(point[1]["risk_mean"]) for point in points])
            half_widths = np.asarray(
                [
                    float(point[1]["risk_ci_half_width"])
                    if point[1].get("risk_ci_half_width") is not None
                    else np.nan
                    for point in points
                ]
            )
            color = colors[(method, signal)]
            axis.plot(x, means, marker="o", linewidth=2, color=color, label=label)
            finite = np.isfinite(half_widths)
            if finite.any():
                axis.fill_between(
                    x[finite],
                    np.clip(means[finite] - half_widths[finite], 0.0, 1.0),
                    np.clip(means[finite] + half_widths[finite], 0.0, 1.0),
                    color=color,
                    alpha=0.12,
                )
            plotted_any = True
        axis.set_title(corruption.replace("_", " "))
        axis.set_xticks(range(0, 6))
        axis.set_xlabel("Severity (0 = clean)")
        axis.set_ylabel("Selective risk")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.25)

    if not plotted_any:
        plt.close(fig)
        return None
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if not handles:
        for axis in axes.ravel()[1:]:
            handles, labels = axis.get_legend_handles_labels()
            if handles:
                break
    fig.suptitle(
        f"Selective risk at {requested_coverage:g} requested coverage "
        f"(mean and {100 * confidence:g}% t CI)",
        y=0.995,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    coverage_stem = f"{requested_coverage:.4f}".rstrip("0").rstrip(".").replace(".", "p")
    output_path = (
        output_dir
        / "plots"
        / f"selective_risk_at_coverage_{coverage_stem}_by_severity.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, loaded_seeds = discover_rows(input_root, args.seeds, args.allow_missing)
    mc_passes = discover_mc_passes(input_root, loaded_seeds)
    aggregate = aggregate_metrics(rows, args.metrics, args.confidence)
    paired = paired_method_differences(
        rows,
        args.metrics,
        args.confidence,
        reference_method=args.reference_method,
    )
    timing_ratio = aggregate_timing_ratios(
        rows, args.confidence, mc_passes=mc_passes
    )
    risk_rows = discover_risk_coverage_rows(
        input_root,
        rows,
        loaded_seeds,
        allow_missing=args.allow_missing,
    )
    risk_aggregate = aggregate_risk_coverage(risk_rows, args.confidence)
    paired_risk = paired_risk_coverage_differences(risk_rows, args.confidence)
    write_csv(output_dir / "corruption_mean_t_ci.csv", aggregate)
    write_csv(output_dir / "corruption_paired_differences_t_ci.csv", paired)
    write_csv(output_dir / "timing_ratio_summary.csv", timing_ratio["summary_rows"])
    write_csv(output_dir / "aggregate_risk_coverage.csv", risk_aggregate)
    write_csv(
        output_dir / "paired_risk_coverage_differences.csv",
        paired_risk,
    )

    plot_paths = []
    for metric in args.plot_metrics:
        path = plot_metric_curves(
            aggregate, metric, output_dir, dpi=args.dpi, confidence=args.confidence
        )
        if path is not None:
            plot_paths.append(str(path))

    risk_plot_paths = []
    if risk_aggregate:
        path = plot_clean_risk_coverage(
            risk_aggregate,
            output_dir,
            dpi=args.dpi,
            confidence=args.confidence,
        )
        if path is not None:
            risk_plot_paths.append(str(path))
        path = plot_selective_risk_by_severity(
            risk_aggregate,
            requested_coverage=args.risk_plot_coverage,
            output_dir=output_dir,
            dpi=args.dpi,
            confidence=args.confidence,
        )
        if path is not None:
            risk_plot_paths.append(str(path))

    report = {
        "input_root": str(input_root),
        "requested_seeds": args.seeds,
        "loaded_seeds": loaded_seeds,
        "confidence": args.confidence,
        "interval": "two-sided Student-t confidence interval over repeated seeds",
        "formula": "mean ± t_(1-alpha/2,n-1) * sample_std / sqrt(n)",
        "reference_method": args.reference_method,
        "aggregate": aggregate,
        "paired_method_differences": paired,
        "timing_ratio": timing_ratio,
        "risk_coverage": {
            "grouping": "matched requested coverage across repeated seeds",
            "primary_comparisons": [
                {"method": method, "uncertainty_signal": signal, "label": label}
                for method, signal, label in PRIMARY_RISK_SIGNALS
            ],
            "aggregate": risk_aggregate,
            "paired_differences_from_deterministic_confidence": paired_risk,
            "plots": risk_plot_paths,
        },
        "plots": plot_paths,
    }
    with (output_dir / "corruption_aggregate.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(json_ready(report), handle, indent=2, ensure_ascii=False)
    print(
        json.dumps(
            {
                "loaded_seeds": loaded_seeds,
                "aggregate_rows": len(aggregate),
                "paired_rows": len(paired),
                "timing_ratio_rows": len(timing_ratio["summary_rows"]),
                "risk_coverage_rows": len(risk_aggregate),
                "paired_risk_coverage_rows": len(paired_risk),
                "plots": len(plot_paths) + len(risk_plot_paths),
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
