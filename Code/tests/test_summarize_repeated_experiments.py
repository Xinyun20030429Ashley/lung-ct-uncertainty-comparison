import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from src.chestct.metrics import compute_metrics  # noqa: E402


CLASS_NAMES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]


class RepeatedSummaryTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name) / "results"
        for seed in (11, 22):
            self._write_seed(seed)

    def tearDown(self):
        self.tempdir.cleanup()

    @staticmethod
    def _config(seed, data_dir, model, mc_passes):
        return {
            "data_dir": data_dir,
            "weights": "imagenet",
            "preprocess": "torch",
            "image_size": 350,
            "epochs": 20,
            "batch_size": 16,
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "optimizer": "adamw",
            "scheduler": "plateau",
            "label_smoothing": 0.0,
            "class_weights": "none",
            "augment": "light",
            "patience": 4,
            "n_bins": 15,
            "target_auto_accuracy": 0.9,
            "freeze_strategy": "paper",
            "num_workers": 4,
            "seed": seed,
            "limit_per_class": None,
            "model": model,
            "mc_passes": mc_passes,
        }

    @staticmethod
    def _write_json(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def _write_predictions(path, probs, labels):
        fieldnames = ["path", "label", "prediction", "confidence"] + [
            f"prob_{name}" for name in CLASS_NAMES
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for index, (prob_row, label) in enumerate(zip(probs, labels)):
                predicted = int(np.argmax(prob_row))
                row = {
                    "path": f"test/{CLASS_NAMES[label]}/image_{index}.png",
                    "label": CLASS_NAMES[label],
                    "prediction": CLASS_NAMES[predicted],
                    "confidence": float(np.max(prob_row)),
                }
                row.update(
                    {f"prob_{name}": float(prob_row[i]) for i, name in enumerate(CLASS_NAMES)}
                )
                writer.writerow(row)

    def _write_method(self, run_dir, stem, probs, labels):
        metrics = compute_metrics(probs, labels, CLASS_NAMES, n_bins=15)
        self._write_json(run_dir / f"{stem}_metrics.json", metrics)
        self._write_predictions(run_dir / f"{stem}_predictions.csv", probs, labels)

    def _write_seed(self, seed):
        seed_dir = self.root / f"seed_{seed}"
        baseline_dir = seed_dir / "baseline"
        mc_dir = seed_dir / "mc_dropout"
        baseline_dir.mkdir(parents=True)
        mc_dir.mkdir(parents=True)
        data_dir = f"data/clean_splits/seed_{seed}"
        self._write_json(
            baseline_dir / "config.json",
            self._config(seed, data_dir, "resnet50", 1),
        )
        self._write_json(
            mc_dir / "config.json",
            self._config(seed, data_dir, "resnet50_mc_dropout", 50),
        )
        counts = {
            split: {class_name: 2 for class_name in CLASS_NAMES}
            for split in ("train", "valid", "test")
        }
        self._write_json(baseline_dir / "dataset_counts.json", counts)
        self._write_json(mc_dir / "dataset_counts.json", counts)

        labels = np.asarray([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
        baseline_probs = np.full((8, 4), 0.1, dtype=np.float64)
        baseline_probs[np.arange(8), labels] = 0.7
        if seed == 22:
            baseline_probs[0] = [0.1, 0.7, 0.1, 0.1]
        ts_probs = baseline_probs * 0.9 + 0.025
        ts_probs /= ts_probs.sum(axis=1, keepdims=True)
        single_probs = baseline_probs.copy()
        single_probs[0] = [0.7, 0.1, 0.1, 0.1]
        single_ts_probs = single_probs * 0.9 + 0.025
        single_ts_probs /= single_ts_probs.sum(axis=1, keepdims=True)
        mc_probs = single_probs * 0.95 + 0.0125
        mc_probs /= mc_probs.sum(axis=1, keepdims=True)
        mc_ts_probs = mc_probs * 0.9 + 0.025
        mc_ts_probs /= mc_ts_probs.sum(axis=1, keepdims=True)

        self._write_method(baseline_dir, "test_deterministic", baseline_probs, labels)
        self._write_method(baseline_dir, "test_temperature_scaled", ts_probs, labels)
        self._write_method(mc_dir, "test_deterministic", single_probs, labels)
        self._write_method(mc_dir, "test_temperature_scaled", single_ts_probs, labels)
        self._write_method(mc_dir, "test_mc", mc_probs, labels)
        self._write_method(mc_dir, "test_mc_temperature_scaled", mc_ts_probs, labels)

    def _run_summary(self, *extra):
        return subprocess.run(
            [
                sys.executable,
                str(CODE_DIR / "summarize_repeated_experiments.py"),
                "--results-root",
                str(self.root),
                "--expected-seeds",
                "11,22",
                "--ci-method",
                "fixed",
                "--critical-value",
                "1.65",
                *extra,
            ],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_writes_method_classwise_and_paired_summaries(self):
        completed = self._run_summary()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        output_dir = self.root / "summary"
        payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["included_seeds"], [11, 22])
        self.assertTrue(all(row["valid"] for row in payload["paired_recipe_validation"]))
        self.assertIsNone(payload["ci"]["confidence"])
        self.assertEqual(payload["ci"]["fixed_critical_value"], 1.65)
        report = (output_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("no confidence level is implied", report)
        self.assertNotIn("nominal confidence", report)
        self.assertIn(
            "both the sampling procedure and fitted temperature change", report
        )

        with (output_dir / "paired_differences_summary.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            paired = list(csv.DictReader(handle))
        self.assertEqual(len(paired), 5 * 10)
        self.assertEqual(
            {row["comparison"] for row in paired},
            {
                "baseline_ts_minus_baseline",
                "mc_single_minus_baseline",
                "mc_single_ts_minus_mc_single",
                "mc_sampling_minus_mc_single",
                "mc_mc_ts_minus_mc_mc",
            },
        )

        with (output_dir / "per_seed_metrics.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            method_rows = list(csv.DictReader(handle))
        self.assertEqual(len(method_rows), 2 * 6)
        expected_methods = [
            "baseline",
            "baseline_ts",
            "mc_dropout_single",
            "mc_dropout_single_ts",
            "mc_dropout_mc",
            "mc_dropout_mc_ts",
        ]
        self.assertEqual(
            {row["method"] for row in method_rows},
            set(expected_methods),
        )
        self.assertEqual(
            [row["method"] for row in method_rows], expected_methods * 2
        )
        self.assertEqual(list(payload["methods"]), expected_methods)

        with (output_dir / "per_seed_class_metrics.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            class_rows = list(csv.DictReader(handle))
        self.assertEqual(len(class_rows), 2 * 6 * 4)
        self.assertIn("one_vs_rest_ece", class_rows[0])
        self.assertIn("true_class_nll", class_rows[0])

    def test_rejects_unmatched_training_recipe(self):
        path = self.root / "seed_22" / "mc_dropout" / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["lr"] = 2e-4
        self._write_json(path, config)
        completed = self._run_summary()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("violates the matched recipe", completed.stderr)


if __name__ == "__main__":
    unittest.main()
