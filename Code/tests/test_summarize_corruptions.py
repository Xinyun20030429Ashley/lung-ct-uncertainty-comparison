import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

import summarize_corruptions as corruption_summary
import evaluate_corruptions as corruption_evaluator


class CorruptionTemperatureProtocolTest(unittest.TestCase):
    def test_fits_three_clean_validation_temperatures_with_post_aggregation_mc(self):
        labels = np.asarray([0, 2], dtype=np.int64)
        paths = ["first.png", "second.png"]
        det_logits = np.asarray([[2.0, 0.0, -1.0], [-1.0, 0.0, 2.0]])
        single_logits = np.asarray([[1.5, 0.0, -0.5], [-0.5, 0.0, 1.5]])
        mc_probs = np.asarray(
            [
                [[0.70, 0.20, 0.10], [0.10, 0.25, 0.65]],
                [[0.60, 0.25, 0.15], [0.15, 0.20, 0.65]],
            ],
            dtype=np.float64,
        )
        det_model = object()
        mc_model = object()
        args = SimpleNamespace(
            skip_temperature_scaling=False,
            temperature=None,
            temperature_json=None,
            data_dir="unused",
            validation_split="valid",
            seed=17,
            limit_per_class=None,
            batch_size=2,
            num_workers=0,
            n_bins=5,
            mc_passes=2,
        )

        def fake_evaluate(model, loader, criterion, device):
            logits = det_logits if model is det_model else single_logits
            shifted = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
            return {"logits": logits, "probs": probs, "labels": labels, "paths": paths}

        fitted_logits = []

        def fake_fit(logits, fit_labels, class_names, n_bins, device):
            fitted_logits.append(np.asarray(logits))
            self.assertTrue(np.array_equal(fit_labels, labels))
            return {"temperature": float(len(fitted_logits) + 1)}

        with tempfile.TemporaryDirectory() as tempdir, mock.patch.object(
            corruption_evaluator, "make_loader", return_value=object()
        ), mock.patch.object(
            corruption_evaluator, "evaluate_logits", side_effect=fake_evaluate
        ), mock.patch.object(
            corruption_evaluator,
            "predict_mc_dropout",
            return_value={"mc_probs": mc_probs, "labels": labels, "paths": paths},
        ), mock.patch.object(
            corruption_evaluator, "fit_temperature", side_effect=fake_fit
        ):
            output_dir = Path(tempdir)
            temperatures = corruption_evaluator.resolve_temperatures(
                args,
                det_model,
                mc_model,
                image_size=224,
                preprocess="torch",
                device=corruption_evaluator.torch.device("cpu"),
                output_dir=output_dir,
            )

            self.assertEqual(
                temperatures,
                {
                    "temperature_scaled": 2.0,
                    "mc_dropout_single_ts": 3.0,
                    "mc_dropout_ts": 4.0,
                },
            )
            np.testing.assert_allclose(fitted_logits[0], det_logits)
            np.testing.assert_allclose(fitted_logits[1], single_logits)
            expected_mc_logits = corruption_evaluator.canonical_logits_from_probabilities(
                mc_probs.mean(axis=0)
            )
            np.testing.assert_allclose(fitted_logits[2], expected_mc_logits)

            with (output_dir / "temperature_scaling.json").open(
                encoding="utf-8"
            ) as handle:
                report = json.load(handle)
            self.assertEqual(
                set(report["temperatures"]),
                {
                    "temperature_scaled",
                    "mc_dropout_single_ts",
                    "mc_dropout_ts",
                },
            )
            self.assertEqual(
                report["mc_post_aggregation_transform"],
                "softmax(log(mean_probs) / temperature)",
            )


class CorruptionRiskCoverageSummaryTest(unittest.TestCase):
    METHODS_AND_SIGNALS = {
        "deterministic": ("confidence_uncertainty",),
        "temperature_scaled": ("confidence_uncertainty",),
        "mc_dropout_single": ("confidence_uncertainty",),
        "mc_dropout_single_ts": ("confidence_uncertainty",),
        "mc_dropout": (
            "predictive_entropy",
            "epistemic_mutual_information",
        ),
        "mc_dropout_ts": ("confidence_uncertainty",),
    }

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name) / "corruptions"
        self.output = self.root / "aggregate"
        for seed in (11, 22):
            self._write_seed(seed)

    def tearDown(self):
        self.tempdir.cleanup()

    @staticmethod
    def _write_csv(path, fieldnames, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _write_seed(self, seed):
        seed_dir = self.root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        with (seed_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump({"mc_passes": 50}, handle)
        deterministic_seconds = 2.0 if seed == 11 else 4.0
        timing_seconds = {
            "deterministic": deterministic_seconds,
            "temperature_scaled": deterministic_seconds,
            "mc_dropout_single": 3.0 if seed == 11 else 5.0,
            "mc_dropout_single_ts": 3.0 if seed == 11 else 5.0,
            "mc_dropout": 100.0 if seed == 11 else 240.0,
            "mc_dropout_ts": 100.0 if seed == 11 else 240.0,
        }
        summary_rows = [
            {
                "corruption": "clean",
                "severity": 0,
                "corruption_parameter": "",
                "method": method,
                "accuracy": 0.8 if seed == 11 else 0.7,
                "inference_seconds": timing_seconds[method],
            }
            for method in self.METHODS_AND_SIGNALS
        ]
        self._write_csv(
            seed_dir / "corruption_summary.csv",
            list(summary_rows[0]),
            summary_rows,
        )

        for method, signals in self.METHODS_AND_SIGNALS.items():
            risk_rows = []
            for signal_index, signal in enumerate(signals):
                for requested_coverage in (0.5, 1.0):
                    first_seed = seed == 11
                    coverage = (
                        0.5 if first_seed else 0.6
                    ) if requested_coverage == 0.5 else 1.0
                    signal_offset = {
                        ("deterministic", "confidence_uncertainty"): 0.0,
                        ("temperature_scaled", "confidence_uncertainty"): 0.02,
                        ("mc_dropout_single", "confidence_uncertainty"): -0.02,
                        ("mc_dropout_single_ts", "confidence_uncertainty"): -0.03,
                        ("mc_dropout", "predictive_entropy"): -0.01,
                        (
                            "mc_dropout",
                            "epistemic_mutual_information",
                        ): 0.01,
                        ("mc_dropout_ts", "confidence_uncertainty"): -0.04,
                    }[(method, signal)]
                    risk = (0.1 if first_seed else 0.3) + signal_offset
                    risk_rows.append(
                        {
                            "uncertainty_signal": signal,
                            "requested_coverage": requested_coverage,
                            "coverage": coverage,
                            "retained_count": 5 if first_seed else 6,
                            "risk": risk,
                            "selective_accuracy": 1.0 - risk,
                            "uncertainty_threshold": 0.2 + 0.1 * signal_index,
                        }
                    )
            self._write_csv(
                seed_dir
                / "clean_severity_0"
                / f"{method}_risk_coverage.csv",
                list(risk_rows[0]),
                risk_rows,
            )

    def _run_summary(self):
        return subprocess.run(
            [
                sys.executable,
                str(CODE_DIR / "summarize_corruptions.py"),
                "--input-root",
                str(self.root),
                "--output-dir",
                str(self.output),
                "--seeds",
                "11",
                "22",
                "--metrics",
                "accuracy",
                "--plot-metrics",
                "accuracy",
                "--risk-plot-coverage",
                "0.5",
                "--dpi",
                "50",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_aggregates_all_primary_signals_at_matched_requested_coverage(self):
        completed = self._run_summary()
        self.assertEqual(completed.returncode, 0, completed.stderr)

        aggregate_path = self.output / "aggregate_risk_coverage.csv"
        self.assertTrue(aggregate_path.exists())
        with aggregate_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 7 * 2)
        supported = {
            (row["method"], row["uncertainty_signal"]) for row in rows
        }
        self.assertEqual(
            supported,
            {
                ("deterministic", "confidence_uncertainty"),
                ("temperature_scaled", "confidence_uncertainty"),
                ("mc_dropout_single", "confidence_uncertainty"),
                ("mc_dropout_single_ts", "confidence_uncertainty"),
                ("mc_dropout", "predictive_entropy"),
                ("mc_dropout", "epistemic_mutual_information"),
                ("mc_dropout_ts", "confidence_uncertainty"),
            },
        )

        row = next(
            row
            for row in rows
            if row["method"] == "deterministic"
            and row["uncertainty_signal"] == "confidence_uncertainty"
            and float(row["requested_coverage"]) == 0.5
        )
        # Requested coverage is the matching key even though realised coverage
        # differs because the synthetic split sizes differ.
        self.assertAlmostEqual(float(row["coverage_mean"]), 0.55)
        self.assertAlmostEqual(float(row["risk_mean"]), 0.2)
        self.assertAlmostEqual(float(row["risk_t_critical"]), 12.7062047364)
        self.assertAlmostEqual(float(row["risk_ci_half_width"]), 1.2706204736)
        self.assertEqual(row["seeds"], "11,22")
        self.assertTrue((self.output / "plots" / "clean_risk_coverage.png").exists())

    def test_reports_paired_primary_signal_differences_from_confidence(self):
        completed = self._run_summary()
        self.assertEqual(completed.returncode, 0, completed.stderr)

        path = self.output / "paired_risk_coverage_differences.csv"
        self.assertTrue(path.exists())
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        # Six non-reference signals x two coverage levels x two metrics.
        self.assertEqual(len(rows), 6 * 2 * 2)
        row = next(
            row
            for row in rows
            if row["comparison_method"] == "temperature_scaled"
            and row["metric"] == "risk"
            and float(row["requested_coverage"]) == 0.5
        )
        self.assertEqual(row["reference_method"], "deterministic")
        self.assertEqual(
            row["reference_uncertainty_signal"], "confidence_uncertainty"
        )
        self.assertEqual(row["difference_definition"], "comparison_minus_reference")
        self.assertEqual(row["paired_seeds"], "11,22")
        self.assertEqual(row["n"], "2")
        self.assertAlmostEqual(float(row["mean"]), 0.02)
        self.assertAlmostEqual(float(row["standard_deviation"]), 0.0)
        self.assertAlmostEqual(float(row["ci_half_width"]), 0.0)

        selective_row = next(
            candidate
            for candidate in rows
            if candidate["comparison_method"] == "mc_dropout"
            and candidate["comparison_uncertainty_signal"] == "predictive_entropy"
            and candidate["metric"] == "selective_accuracy"
            and float(candidate["requested_coverage"]) == 1.0
        )
        # MC predictive entropy has risk -0.01 and selective accuracy +0.01
        # relative to deterministic confidence in each paired seed.
        self.assertAlmostEqual(float(selective_row["mean"]), 0.01)

        with (self.output / "corruption_aggregate.json").open(
            encoding="utf-8"
        ) as handle:
            report = json.load(handle)
        json_rows = report["risk_coverage"][
            "paired_differences_from_deterministic_confidence"
        ]
        self.assertEqual(len(json_rows), len(rows))

    def test_method_order_and_direct_calibration_comparisons_cover_six_methods(self):
        self.assertEqual(
            corruption_summary.METHOD_ORDER,
            (
                "deterministic",
                "temperature_scaled",
                "mc_dropout_single",
                "mc_dropout_single_ts",
                "mc_dropout",
                "mc_dropout_ts",
            ),
        )
        primary_keys = {
            (method, signal)
            for method, signal, _ in corruption_summary.PRIMARY_RISK_SIGNALS
        }
        self.assertIn(
            ("mc_dropout_single_ts", "confidence_uncertainty"), primary_keys
        )
        self.assertIn(("mc_dropout_ts", "confidence_uncertainty"), primary_keys)
        self.assertNotIn(
            ("mc_dropout_ts", "epistemic_mutual_information"), primary_keys
        )

        completed = self._run_summary()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        with (self.output / "corruption_paired_differences_t_ci.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            comparisons = {row["comparison"] for row in csv.DictReader(handle)}
        self.assertTrue(
            {
                "temperature_scaled_minus_deterministic",
                "mc_dropout_single_minus_deterministic",
                "mc_dropout_single_ts_minus_mc_dropout_single",
                "mc_dropout_minus_mc_dropout_single",
                "mc_dropout_ts_minus_mc_dropout",
            }.issubset(comparisons)
        )

    def test_writes_paired_timing_ratios_and_json(self):
        completed = self._run_summary()
        self.assertEqual(completed.returncode, 0, completed.stderr)

        path = self.output / "timing_ratio_summary.csv"
        self.assertTrue(path.exists())
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 2)
        condition = next(row for row in rows if row["scope"] == "condition")
        self.assertEqual(condition["corruption"], "clean")
        self.assertEqual(condition["paired_seeds"], "11,22")
        self.assertEqual(condition["n"], "2")
        # Ratios are formed within seed: 100/2=50 and 240/4=60.
        self.assertAlmostEqual(float(condition["mean"]), 55.0)

        overall = next(
            row for row in rows if row["scope"] == "overall_summed_conditions"
        )
        self.assertEqual(overall["condition_count"], "1")
        self.assertAlmostEqual(float(overall["mean"]), 55.0)

        with (self.output / "corruption_aggregate.json").open(
            encoding="utf-8"
        ) as handle:
            report = json.load(handle)
        timing = report["timing_ratio"]
        self.assertEqual(timing["mc_passes"], 50)
        self.assertEqual(timing["condition_count"], 1)
        self.assertEqual(len(timing["per_seed_condition_ratios"]), 2)
        self.assertEqual(len(timing["per_seed_overall_ratios"]), 2)
        self.assertAlmostEqual(
            timing["per_seed_overall_ratios"][1]["timing_ratio"], 60.0
        )

    def test_overall_timing_ratio_uses_summed_seconds_not_mean_ratio(self):
        rows = []
        times = {
            1: {
                ("clean", 0, None): (1.0, 10.0),
                ("gaussian_noise", 1, 0.02): (9.0, 18.0),
            },
            2: {
                ("clean", 0, None): (2.0, 10.0),
                ("gaussian_noise", 1, 0.02): (2.0, 10.0),
            },
        }
        for seed, conditions in times.items():
            for (corruption, severity, parameter), (det_seconds, mc_seconds) in (
                conditions.items()
            ):
                for method, seconds in (
                    ("deterministic", det_seconds),
                    ("mc_dropout", mc_seconds),
                ):
                    rows.append(
                        {
                            "seed": seed,
                            "inference_seconds": seconds,
                            "_identity": (
                                corruption,
                                severity,
                                parameter,
                                method,
                            ),
                        }
                    )

        result = corruption_summary.aggregate_timing_ratios(rows, confidence=0.95)
        per_seed = {
            row["seed"]: row["timing_ratio"]
            for row in result["per_seed_overall_ratios"]
        }
        # Seed 1 condition ratios are 10 and 2, but the summed-time ratio is
        # (10+18)/(1+9)=2.8 rather than their arithmetic mean of 6.
        self.assertAlmostEqual(per_seed[1], 2.8)
        self.assertAlmostEqual(per_seed[2], 5.0)
        self.assertEqual(result["overall_summary"]["condition_count"], 2)
        self.assertAlmostEqual(result["overall_summary"]["mean"], 3.9)

    def test_rejects_an_unmatched_signal_coverage_grid(self):
        path = (
            self.root
            / "seed_22"
            / "clean_severity_0"
            / "mc_dropout_risk_coverage.csv"
        )
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
            fieldnames = list(rows[0])
        rows = [
            row
            for row in rows
            if not (
                row["uncertainty_signal"] == "epistemic_mutual_information"
                and float(row["requested_coverage"]) == 1.0
            )
        ]
        self._write_csv(path, fieldnames, rows)

        completed = self._run_summary()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("different risk-coverage grid", completed.stderr)


if __name__ == "__main__":
    unittest.main()
