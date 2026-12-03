import math
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.augment import mix_batch
from src.optimization import simulate_early_stopping
from experiments.analyze_optimization import analyze
from experiments.train import parse_args


class OptimizationTests(unittest.TestCase):
    def test_experiment_cli_maps_to_fixed_optimization_flags(self):
        for name, expected in (("t1", (True, False)), ("t2", (False, True)),
                               ("t3", (True, True))):
            with patch("sys.argv", ["experiments.train", "--experiment", name,
                                    "--augmentation", "a4"]):
                args = parse_args()
            self.assertEqual((args.cosine, args.label_smoothing), expected)
            self.assertEqual(args.output_dir, Path("outputs/optimization/a4") / name)

    def test_smoothing_accepts_mixup_and_cutmix_soft_targets(self):
        torch.manual_seed(7)
        images = torch.rand(4, 3, 32, 32)
        targets = torch.tensor([0, 1, 2, 3])
        logits = torch.randn(4, 10, requires_grad=True)
        for strategy in ("a3", "a4"):
            _, soft_targets, _ = mix_batch(images, targets, strategy)
            criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
            loss = criterion(logits, soft_targets)
            expected_targets = 0.95 * soft_targets + 0.05 / 10
            expected = -(expected_targets * logits.log_softmax(1)).sum(1).mean()
            torch.testing.assert_close(loss, expected)
            loss.backward(retain_graph=True)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_smoothing_accepts_hard_targets(self):
        loss = torch.nn.CrossEntropyLoss(label_smoothing=0.1)(
            torch.randn(3, 10), torch.tensor([0, 1, 2]))
        self.assertTrue(math.isfinite(loss.item()))

    def test_cosine_scheduler_reaches_minimum(self):
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.AdamW([parameter], lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)
        used = []
        for _ in range(30):
            used.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertEqual(len(used), 30)
        self.assertAlmostEqual(used[0], 1e-3)
        self.assertTrue(all(a > b for a, b in zip(used, used[1:])))
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-5)

    def test_offline_early_stop_and_missing_timing(self):
        accuracies = [0.5, 0.6, 0.6, 0.59, 0.58, 0.65]
        history = [{"epoch": i + 1, "val_accuracy": value, "epoch_seconds": 10}
                   for i, value in enumerate(accuracies)]
        result = simulate_early_stopping(history, patience=3)
        self.assertEqual(result["stop_epoch"], 5)
        self.assertEqual(result["best_epoch_before_stop"], 2)
        self.assertEqual(result["saved_epochs"], 1)
        self.assertEqual(result["estimated_saved_seconds"], 10)
        self.assertAlmostEqual(result["val_change_pp"], -5)
        history[-1].pop("epoch_seconds")
        self.assertIsNone(simulate_early_stopping(history, patience=3)["estimated_saved_seconds"])

    def test_min_delta_does_not_hide_true_best_checkpoint(self):
        history = [{"epoch": 1, "val_accuracy": 0.7},
                   {"epoch": 2, "val_accuracy": 0.71},
                   {"epoch": 3, "val_accuracy": 0.70}]
        result = simulate_early_stopping(history, patience=2, min_delta=0.02)
        self.assertEqual(result["stop_epoch"], 3)
        self.assertEqual(result["best_epoch_before_stop"], 2)

    def test_offline_report_generates_eight_distinct_rows(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            output_root = root / "optimization" / "a1"
            t0_dir = root / "a1"
            for index, name in enumerate(("t0", "t1", "t2", "t3")):
                run = t0_dir if name == "t0" else output_root / name
                run.mkdir(parents=True)
                cosine = name in ("t1", "t3")
                smoothing = name in ("t2", "t3")
                config = {"seed": 42, "val_per_class": 500, "batch_size": 128,
                          "epochs": 30, "learning_rate": 1e-3, "weight_decay": 1e-4,
                          "model_name": "baseline_cnn", "device": "cuda", "augmentation": "a1",
                          "cosine": cosine, "label_smoothing": smoothing}
                (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
                (run / "data_metadata.json").write_text(json.dumps({"mean": [0.5] * 3, "std": [0.25] * 3}), encoding="utf-8")
                (run / "test_metrics.json").write_text(json.dumps({"total_accuracy": 0.8 + index / 100,
                                                                     "test_loss": 0.6}), encoding="utf-8")
                import numpy as np
                np.savez(run / "split.npz", train_idx=np.array([0, 1]), val_idx=np.array([2]))
                with (run / "history.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=("epoch", "val_accuracy", "val_loss", "epoch_seconds", "learning_rate"))
                    writer.writeheader()
                    for epoch in range(1, 31):
                        writer.writerow({"epoch": epoch, "val_accuracy": 0.5 + epoch / 100,
                                         "val_loss": 1 / epoch, "epoch_seconds": 2,
                                         "learning_rate": 1e-3 if not cosine else 1e-3 / epoch})
                torch.save({"epoch": 30, "val_accuracy": 0.8, "model_state": {}}, run / "best_model.pt")
            out = analyze("a1", t0_dir, output_root)
            with (out / "optimization_comparison.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            with (out / "early_stopping_analysis.csv").open(newline="", encoding="utf-8") as f:
                early = list(csv.DictReader(f))
            self.assertEqual([row["experiment"] for row in rows], [f"T{i}" for i in range(8)])
            self.assertTrue(all(row["test_accuracy"] == "" for row in rows[4:]))
            self.assertEqual(len(early), 12)
            self.assertTrue((out / "validation_comparison.png").exists())
            self.assertTrue((out / "learning_rate.png").exists())


if __name__ == "__main__":
    unittest.main()
