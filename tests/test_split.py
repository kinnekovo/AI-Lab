import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.split import load_or_create_split, training_statistics


class SplitTests(unittest.TestCase):
    def test_stratification_and_reuse(self):
        labels = np.repeat(np.arange(10), 12)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "split.npz"
            train, val = load_or_create_split(labels, path, seed=42, val_per_class=2)
            self.assertEqual(len(train), 100)
            self.assertEqual(np.bincount(labels[val]).tolist(), [2] * 10)
            again_train, again_val = load_or_create_split(labels, path, seed=42, val_per_class=2)
            np.testing.assert_array_equal(train, again_train)
            np.testing.assert_array_equal(val, again_val)
            with self.assertRaises(ValueError):
                load_or_create_split(labels, path, seed=7, val_per_class=2)

    def test_statistics_use_only_training_indices(self):
        images = np.zeros((3, 2, 2, 3), dtype=np.uint8)
        images[1] = 255
        images[2] = 255  # Validation/test-like image must not affect statistics.
        mean, std = training_statistics(images, np.array([0, 1]))
        np.testing.assert_allclose(mean, [0.5] * 3)
        np.testing.assert_allclose(std, [0.5] * 3)


if __name__ == "__main__":
    unittest.main()
