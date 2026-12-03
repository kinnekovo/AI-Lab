import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision import models

from experiments.analyze_resnet import analyze
from src.augment import train_transform
from src.complexity import profile_model
from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.model import build_model


class ResNetTests(unittest.TestCase):
    def test_resnet_shape_head_gradcam_and_cost(self):
        model = build_model("resnet18", pretrained=False)
        self.assertEqual(model.backbone.fc.in_features, 512)
        self.assertEqual(model.backbone.fc.out_features, 10)
        self.assertEqual(model(torch.randn(2, 3, 128, 128)).shape, (2, 10))
        self.assertIs(model.gradcam_target_layer, model.backbone.layer4[-1].conv2)
        self.assertTrue(all(value > 0 for value in profile_model(model, 128)))

    def test_imagenet_pipeline_uses_128_and_correct_statistics(self):
        image = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
        transformed = train_transform("a3", IMAGENET_MEAN, IMAGENET_STD, 128)(image)
        self.assertEqual(transformed.shape, (3, 128, 128))
        expected = (128 / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        self.assertAlmostEqual(transformed[0, 64, 64].item(), expected, places=5)

    def test_pretrained_weights_verified_and_failure_propagates(self):
        original_builder = models.resnet18
        expected = torch.full_like(original_builder(weights=None).conv1.weight, 0.125)
        seen = []

        def fake_builder(weights):
            seen.append(weights)
            model = original_builder(weights=None)
            model.conv1.weight.data.copy_(expected)
            return model

        weights = SimpleNamespace(name="IMAGENET1K_V1", get_state_dict=lambda **kwargs: {"conv1.weight": expected})
        with patch("src.model.models.resnet18", side_effect=fake_builder), \
             patch("src.model.models.ResNet18_Weights", SimpleNamespace(DEFAULT=weights)):
            model = build_model("resnet18", pretrained=True)
        self.assertIs(seen[0], weights)
        self.assertTrue(model.pretrained_verified)
        self.assertEqual(model.pretrained_weights_name, "IMAGENET1K_V1")

        failing = SimpleNamespace(name="IMAGENET1K_V1", get_state_dict=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("download failed")))
        with patch("src.model.models.resnet18", side_effect=fake_builder), \
             patch("src.model.models.ResNet18_Weights", SimpleNamespace(DEFAULT=failing)):
            with self.assertRaisesRegex(RuntimeError, "download failed"):
                build_model("resnet18", pretrained=True)

    def test_resnet_report_uses_same_control_for_r1_r2(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            r0 = root / "m2"
            out = root / "resnet"
            classes = [str(i) for i in range(10)]
            for name, model_name in (("r0", "transformer_cnn"), ("r1", "resnet18"), ("r2", "resnet18")):
                path = r0 if name == "r0" else out / name
                path.mkdir(parents=True)
                is_resnet = name != "r0"
                config = {"seed": 42, "val_per_class": 500, "batch_size": 128,
                    "epochs": 30, "learning_rate": 3e-4 if is_resnet else 1e-3,
                    "weight_decay": 1e-4, "num_workers": 2, "augmentation": "a3",
                    "cosine": True, "label_smoothing": True, "smoothing_epsilon": 0.05,
                    "t_max": 30, "eta_min": 1e-5, "device": "cuda",
                    "model_name": model_name, "augmentation_parameters": {"mixup_alpha": 0.2}}
                if is_resnet:
                    config.update(input_size=128, normalization="imagenet", pretrained=name == "r2",
                                  pretrained_weights_name="IMAGENET1K_V1" if name == "r2" else None,
                                  pretrained_verified=name == "r2")
                (path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
                mean = IMAGENET_MEAN if is_resnet else [0.5] * 3
                std = IMAGENET_STD if is_resnet else [0.25] * 3
                metadata = {"mean": mean, "std": std, "classes": classes}
                if is_resnet:
                    metadata.update(input_size=128, normalization="imagenet")
                (path / "data_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                matrix = [[100 if i == j else 0 for j in range(10)] for i in range(10)]
                (path / "test_metrics.json").write_text(json.dumps({"total_accuracy": 0.9,
                    "test_loss": 0.3, "per_class_accuracy": {cls: 0.9 for cls in classes},
                    "confusion_matrix": matrix}), encoding="utf-8")
                np.savez(path / "split.npz", train_idx=np.array([0, 1]), val_idx=np.array([2]))
                with (path / "history.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=("epoch", "val_accuracy", "val_loss", "epoch_seconds"))
                    writer.writeheader()
                    for epoch in range(1, 31):
                        writer.writerow({"epoch": epoch, "val_accuracy": 0.5 + epoch / 100,
                                         "val_loss": 1 / epoch, "epoch_seconds": 1})
                torch.save({"epoch": 30, "val_accuracy": 0.8, "model_state": {}}, path / "best_model.pt")
            result = analyze(r0, out)
            with (result / "resnet_comparison.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["experiment"] for row in rows], ["R0", "R1", "R2"])
            self.assertEqual(rows[1]["forward_flops"], rows[2]["forward_flops"])
            self.assertTrue((result / "validation_comparison.png").exists())


if __name__ == "__main__":
    unittest.main()
