import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from add_mc_temperature_scaling import process_seed
from src.chestct.calibration import temperature_scale_probabilities
from src.chestct.data import CLASS_NAMES
from src.chestct.metrics import compute_metrics


class AddMCTemperatureScalingTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name) / "clean_repeated"
        self.run_dir = self.root / "seed_7" / "mc_dropout"
        self.run_dir.mkdir(parents=True)

        labels = np.asarray([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
        single = np.full((8, 4), 0.08, dtype=np.float64)
        single[np.arange(8), labels] = 0.76
        single[0] = [0.08, 0.76, 0.08, 0.08]
        single_ts = temperature_scale_probabilities(single, 1.2)

        valid_mc = np.full((8, 4), 0.04, dtype=np.float64)
        valid_mc[np.arange(8), labels] = 0.88
        valid_mc[0] = [0.02, 0.94, 0.02, 0.02]
        test_mc = valid_mc * 0.95 + 0.0125
        test_mc /= test_mc.sum(axis=1, keepdims=True)

        self._write_json(self.run_dir / "config.json", {"n_bins": 5, "mc_passes": 50})
        self._write_json(self.run_dir / "summary.json", {})
        self._write_json(self.run_dir / "temperature_scaling.json", {"temperature": 1.2})
        self._write_json(
            self.run_dir / "test_temperature_scaled_metrics.json",
            compute_metrics(single_ts, labels, CLASS_NAMES, n_bins=5),
        )
        self._write_json(
            self.run_dir / "test_mc_metrics.json",
            compute_metrics(test_mc, labels, CLASS_NAMES, n_bins=5),
        )
        self._write_predictions(
            self.run_dir / "test_deterministic_predictions.csv", single, labels, "test"
        )
        self._write_predictions(
            self.run_dir / "test_temperature_scaled_predictions.csv",
            single_ts,
            labels,
            "test",
        )
        self._write_predictions(
            self.run_dir / "valid_mc_predictions.csv", valid_mc, labels, "valid"
        )
        self._write_predictions(
            self.run_dir / "test_mc_predictions.csv", test_mc, labels, "test"
        )

    def tearDown(self):
        self.tempdir.cleanup()

    @staticmethod
    def _write_json(path, payload):
        path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def _write_predictions(path, probabilities, labels, split):
        fields = ["path", "label", "prediction", "confidence"] + [
            f"prob_{name}" for name in CLASS_NAMES
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index, (row, label) in enumerate(zip(probabilities, labels)):
                prediction = int(np.argmax(row))
                output = {
                    "path": f"{split}/image_{index}.png",
                    "label": CLASS_NAMES[int(label)],
                    "prediction": CLASS_NAMES[prediction],
                    "confidence": float(np.max(row)),
                }
                output.update(
                    {f"prob_{name}": float(row[i]) for i, name in enumerate(CLASS_NAMES)}
                )
                writer.writerow(output)

    def test_process_seed_writes_pooled_ts_artifacts(self):
        result = process_seed(self.root, seed=7, device=torch.device("cpu"))
        self.assertGreater(result["mc50_post_aggregation_temperature"], 0.0)
        for name in (
            "mc_temperature_scaling.json",
            "valid_mc_temperature_scaled_metrics.json",
            "valid_mc_temperature_scaled_predictions.csv",
            "test_mc_temperature_scaled_metrics.json",
            "test_mc_temperature_scaled_predictions.csv",
            "test_mc_temperature_scaled_reliability.png",
        ):
            self.assertTrue((self.run_dir / name).is_file(), name)
        summary = json.loads((self.run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["mc_single_temperature"], 1.2)
        self.assertIn("mc50_temperature_scaled_test_nll", summary)


if __name__ == "__main__":
    unittest.main()
