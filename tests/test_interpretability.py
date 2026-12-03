import unittest

import numpy as np
import torch

from src.interpretability import gradcam, select_cases
from src.model import build_model


class InterpretabilityTests(unittest.TestCase):
    def test_case_selection_is_deterministic_and_prioritizes_cat_dog(self):
        labels = np.array([0, 1, 2, 3, 5, 6, 7, 8])
        predictions = {
            "m0": [0, 0, 0, 4, 6, 6, 0, 0],
            "m1": [0, 1, 2, 4, 6, 6, 0, 0],
            "m2": [0, 1, 2, 3, 6, 0, 0, 0],
            "r2": [0, 1, 2, 3, 7, 6, 7, 0],
        }
        selected, counts = select_cases(labels, predictions, seed=12)
        self.assertEqual(selected, select_cases(labels, predictions, seed=12)[0])
        self.assertEqual(selected["all_wrong"], 4)
        self.assertIn(selected["m0_wrong_m2_correct"], (2, 3))
        self.assertIn(selected["m2_wrong_r2_correct"], (5, 6))
        self.assertEqual(counts["all_wrong"], 1)

    def test_true_class_gradcam_has_valid_size_and_range(self):
        for name, size in (("baseline_cnn", 32), ("cbam_cnn", 32),
                           ("transformer_cnn", 32), ("resnet18", 128)):
            with self.subTest(model=name):
                model = build_model(name).eval()
                image = torch.rand(1, 3, size, size)
                cam = gradcam(model, image, true_class=3)
                self.assertEqual(cam.shape, (size, size))
                self.assertTrue(np.isfinite(cam).all())
                self.assertGreaterEqual(cam.min(), 0)
                self.assertLessEqual(cam.max(), 1)
                self.assertEqual(len(model.gradcam_target_layer._forward_hooks), 0)
                if name == "resnet18":
                    target_layer = model.backbone.layer4[-1].conv1
                    alternate = gradcam(model, image, true_class=3, target_layer=target_layer)
                    self.assertEqual(alternate.shape, (128, 128))
                    self.assertEqual(len(target_layer._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
