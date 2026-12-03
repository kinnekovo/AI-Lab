import unittest
from unittest.mock import patch

import torch

from src.augment import mix_batch, train_transform
from src.engine import run_epoch
from src.model import build_model


class AugmentTests(unittest.TestCase):
    def test_image_transform_keeps_shape(self):
        from PIL import Image
        import numpy as np
        image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        for strategy in ("a0", "a1", "a2", "a3", "a4"):
            result = train_transform(strategy, [0.5] * 3, [0.5] * 3)(image)
            self.assertEqual(result.shape, (3, 32, 32))

    def test_mixed_targets_are_distributions(self):
        images = torch.rand(4, 3, 32, 32)
        targets = torch.tensor([0, 1, 2, 3])
        for strategy in ("a3", "a4"):
            mixed, soft, weight = mix_batch(images, targets, strategy)
            self.assertEqual(mixed.shape, images.shape)
            self.assertEqual(soft.shape, (4, 10))
            torch.testing.assert_close(soft.sum(1), torch.ones(4))
            self.assertTrue(0 <= weight <= 1)
            self.assertTrue(torch.isfinite(torch.nn.functional.cross_entropy(torch.randn(4, 10), soft)))

    def test_cutmix_label_weight_uses_clipped_area(self):
        images = torch.stack((torch.zeros(3, 32, 32), torch.ones(3, 32, 32)))
        targets = torch.tensor([0, 1])
        with patch("src.augment.torch.randperm", return_value=torch.tensor([1, 0])):
            mixed, soft, weight = mix_batch(images, targets, "a4")
        pasted_fraction = (mixed[0, 0] != 0).float().mean().item()
        self.assertAlmostEqual(weight, 1 - pasted_fraction)
        self.assertAlmostEqual(soft[0, 0].item(), weight)
        self.assertAlmostEqual(soft[0, 1].item(), pasted_fraction)

    def test_mixed_train_accuracy_is_not_reported(self):
        from torch.utils.data import DataLoader, TensorDataset
        data = DataLoader(TensorDataset(torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 2, 3])), batch_size=4)
        model = build_model("baseline_cnn")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        result = run_epoch(model, data, torch.nn.CrossEntropyLoss(), torch.device("cpu"), optimizer,
                           lambda x, y: mix_batch(x, y, "a3"))
        self.assertIsNone(result["accuracy"])


if __name__ == "__main__":
    unittest.main()
