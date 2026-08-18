import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_deep_ensemble import (
    hard_vote,
    normalise_weights,
    soft_vote,
    validation_weight_basis,
)
from evaluate_deep_ensemble_corruptions import (
    ensemble_uncertainty,
    strategy_probabilities,
)
from src.chestct.data import CLASS_NAMES, ChestCTDataset


class NestedTrainingFractionTest(unittest.TestCase):
    def test_class_stratified_fractions_are_nested(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            for class_name in CLASS_NAMES:
                class_dir = root / "train" / class_name
                class_dir.mkdir(parents=True)
                for index in range(10):
                    Image.new("RGB", (4, 4), color=(index, index, index)).save(
                        class_dir / f"image_{index:02d}.png"
                    )

            memberships = {}
            for fraction in (0.2, 0.5, 0.6, 0.8):
                dataset = ChestCTDataset(
                    data_dir=str(root),
                    split="train",
                    image_size=4,
                    fraction=fraction,
                    subset_seed=123,
                )
                memberships[fraction] = {str(path) for path, _ in dataset.samples}

            self.assertTrue(memberships[0.2] <= memberships[0.5])
            self.assertTrue(memberships[0.5] <= memberships[0.6])
            self.assertTrue(memberships[0.6] <= memberships[0.8])
            self.assertEqual(
                [len(memberships[value]) for value in (0.2, 0.5, 0.6, 0.8)],
                [8, 20, 24, 32],
            )


class DeepEnsembleVotingTest(unittest.TestCase):
    def test_soft_voting_is_probability_mean(self):
        member_probs = np.asarray(
            [
                [[0.8, 0.2], [0.4, 0.6]],
                [[0.2, 0.8], [0.6, 0.4]],
            ],
            dtype=np.float64,
        )
        weights = np.asarray([0.25, 0.75])
        expected = 0.25 * member_probs[0] + 0.75 * member_probs[1]
        np.testing.assert_allclose(soft_vote(member_probs, weights), expected)

    def test_hard_vote_uses_soft_tie_break_without_changing_vote_mass(self):
        member_probs = np.asarray(
            [
                [[0.51, 0.49, 0.00, 0.00]],
                [[0.10, 0.90, 0.00, 0.00]],
            ],
            dtype=np.float64,
        )
        weights = np.asarray([0.5, 0.5])
        tie_break = soft_vote(member_probs, weights)
        voted = hard_vote(member_probs, weights, tie_break_probs=tie_break)
        self.assertEqual(int(voted.argmax(axis=1)[0]), 1)
        np.testing.assert_allclose(voted.sum(axis=1), 1.0)
        np.testing.assert_allclose(voted, [[0.5, 0.5, 0.0, 0.0]], atol=1e-11)

    def test_validation_inverse_nll_weights_are_normalised(self):
        values = [
            validation_weight_basis({"nll": 0.5}, "inverse_nll"),
            validation_weight_basis({"nll": 1.0}, "inverse_nll"),
        ]
        weights = normalise_weights(values)
        np.testing.assert_allclose(weights, [2.0 / 3.0, 1.0 / 3.0])

    def test_corruption_evaluator_reuses_frozen_validation_weights(self):
        member_probs = np.asarray(
            [
                [[0.7, 0.2, 0.1, 0.0], [0.1, 0.8, 0.1, 0.0]],
                [[0.3, 0.6, 0.1, 0.0], [0.2, 0.7, 0.1, 0.0]],
            ],
            dtype=np.float64,
        )
        unweighted = np.asarray([0.5, 0.5])
        weighted = np.asarray([0.75, 0.25])
        actual = strategy_probabilities(
            member_probs,
            "weighted_soft",
            unweighted,
            weighted,
        )
        expected = 0.75 * member_probs[0] + 0.25 * member_probs[1]
        np.testing.assert_allclose(actual, expected)
        signals = ensemble_uncertainty(member_probs, actual, weighted)
        self.assertEqual(signals["predictive_entropy"].shape, (2,))
        self.assertTrue(
            np.all(signals["epistemic_mutual_information"] >= 0.0)
        )


if __name__ == "__main__":
    unittest.main()
