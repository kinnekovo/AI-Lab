import unittest

import torch
from torch.utils.data import TensorDataset

from experiments.compare_augmentations import FixedOcclusion, first_epoch_at


class ComparisonTests(unittest.TestCase):
    def test_fixed_occlusion_repeats_and_has_expected_area(self):
        source = TensorDataset(torch.ones(2, 3, 32, 32), torch.tensor([0, 1]))
        wrapped = FixedOcclusion(source, size=10, seed=2026)
        first, label = wrapped[0]
        repeated, _ = wrapped[0]
        self.assertEqual(label, 0)
        self.assertTrue(torch.equal(first, repeated))
        self.assertEqual(int((first[0] == 0).sum()), 100)
        self.assertEqual(int((source[0][0][0] == 0).sum()), 0)

    def test_convergence_threshold(self):
        history = [{"epoch": "1", "val_accuracy": "0.75"},
                   {"epoch": "2", "val_accuracy": "0.81"}]
        self.assertEqual(first_epoch_at(history, 0.80), 2)
        self.assertIsNone(first_epoch_at(history, 0.85))


if __name__ == "__main__":
    unittest.main()
