import unittest

import numpy as np

from src.chestct.calibration import (
    canonical_logits_from_probabilities,
    softmax_logits,
    temperature_scale_probabilities,
)


class ProbabilityTemperatureScalingTest(unittest.TestCase):
    def setUp(self):
        self.probabilities = np.asarray(
            [
                [0.70, 0.10, 0.10, 0.10],
                [0.05, 0.15, 0.30, 0.50],
                [0.25, 0.25, 0.25, 0.25],
            ],
            dtype=np.float64,
        )

    def test_canonical_logits_recover_distribution(self):
        logits = canonical_logits_from_probabilities(self.probabilities)
        recovered = softmax_logits(logits)
        np.testing.assert_allclose(recovered, self.probabilities, atol=1e-12, rtol=0.0)

    def test_positive_temperature_preserves_argmax(self):
        scaled = temperature_scale_probabilities(self.probabilities, temperature=1.7)
        np.testing.assert_array_equal(
            scaled.argmax(axis=1),
            self.probabilities.argmax(axis=1),
        )
        np.testing.assert_allclose(scaled.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            canonical_logits_from_probabilities(np.asarray([[0.0, 0.0]]))
        with self.assertRaises(ValueError):
            canonical_logits_from_probabilities(np.asarray([[0.5, -0.1, 0.6]]))
        with self.assertRaises(ValueError):
            temperature_scale_probabilities(self.probabilities, temperature=0.0)


if __name__ == "__main__":
    unittest.main()
