import unittest
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.complexity import profile_model
from src.model import CBAM, build_model
from experiments.analyze_attention import analyze


class AttentionTests(unittest.TestCase):
    def test_cbam_is_between_second_relu_and_pool_in_all_blocks(self):
        model = build_model("cbam_cnn")
        for block in model.features:
            self.assertIsInstance(block[5], nn.ReLU)
            self.assertIsInstance(block[6], CBAM)
            self.assertIsInstance(block[7], nn.MaxPool2d)
            self.assertEqual(block[6].channel.mlp[0].out_channels,
                             block[3].out_channels // 16)
            self.assertEqual(block[6].spatial.conv.kernel_size, (7, 7))

    def test_transformer_configuration_and_gradcam_interface(self):
        model = build_model("transformer_cnn")
        layer = model.encoder.layers[0]
        self.assertEqual(model.position_embedding.shape, (1, 16, 256))
        self.assertEqual(layer.self_attn.embed_dim, 256)
        self.assertEqual(layer.self_attn.num_heads, 4)
        self.assertEqual(layer.linear1.out_features, 512)
        self.assertAlmostEqual(layer.dropout.p, 0.1)
        for name in ("baseline_cnn", "cbam_cnn", "transformer_cnn"):
            candidate = build_model(name)
            self.assertEqual(candidate(torch.rand(2, 3, 32, 32)).shape, (2, 10))
            self.assertIsInstance(candidate.gradcam_target_layer, nn.Conv2d)

    def test_complexity_is_reported_for_same_input(self):
        values = [profile_model(build_model(name)) for name in
                  ("baseline_cnn", "cbam_cnn", "transformer_cnn")]
        self.assertTrue(values[0][0] < values[1][0] < values[2][0])
        self.assertTrue(values[0][1] < values[1][1] < values[2][1])

    def test_report_artifacts_from_complete_synthetic_logs(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            m0 = root / "t3"
            output_root = root / "attention"
            names = (("m0", "baseline_cnn"), ("m1", "cbam_cnn"), ("m2", "transformer_cnn"))
            classes = [str(i) for i in range(10)]
            for index, (arm, model_name) in enumerate(names):
                run = m0 if arm == "m0" else output_root / arm
                run.mkdir(parents=True)
                config = {"seed": 42, "val_per_class": 500, "batch_size": 128,
                    "epochs": 30, "learning_rate": 1e-3, "weight_decay": 1e-4,
                    "num_workers": 2, "augmentation": "a3", "cosine": True,
                    "label_smoothing": True, "smoothing_epsilon": 0.05,
                    "t_max": 30, "eta_min": 1e-5, "device": "cuda",
                    "model_name": model_name, "augmentation_parameters": {"mixup_alpha": 0.2}}
                (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
                (run / "data_metadata.json").write_text(json.dumps({"mean": [0.5] * 3,
                    "std": [0.25] * 3, "classes": classes}), encoding="utf-8")
                matrix = [[100 if i == j else 0 for j in range(10)] for i in range(10)]
                metrics = {"total_accuracy": 0.9 + index / 100, "test_loss": 0.3,
                    "per_class_accuracy": {name: 0.9 for name in classes},
                    "confusion_matrix": matrix}
                (run / "test_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
                np.savez(run / "split.npz", train_idx=np.array([0, 1]), val_idx=np.array([2]))
                with (run / "history.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=("epoch", "val_accuracy", "val_loss", "epoch_seconds"))
                    writer.writeheader()
                    for epoch in range(1, 31):
                        writer.writerow({"epoch": epoch, "val_accuracy": 0.5 + epoch / 100,
                                         "val_loss": 1 / epoch, "epoch_seconds": 2})
                torch.save({"epoch": 30, "val_accuracy": 0.8, "model_state": {}}, run / "best_model.pt")
            result = analyze(m0, output_root)
            with (result / "attention_comparison.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["experiment"] for row in rows], ["M0", "M1", "M2"])
            self.assertTrue((result / "validation_comparison.png").exists())
            self.assertTrue((result / "class_accuracy.png").exists())
            self.assertTrue((result / "confusion_matrices.png").exists())


if __name__ == "__main__":
    unittest.main()
