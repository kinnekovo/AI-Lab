"""Train CIFAR-10 baseline, augmentation, or T1-T3 optimization experiments."""
import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.config import ExperimentConfig
from src.augment import AUGMENT_PARAMETERS, STRATEGIES, mix_batch
from src.data import build_loaders
from src.engine import run_epoch
from src.evaluate import evaluate
from src.model import build_model
from src.optimization import EXPERIMENTS
from src.plots import plot_confusion, plot_errors, plot_history


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--augmentation", choices=STRATEGIES, default="a0")
    parser.add_argument("--experiment", choices=("t1", "t2", "t3"), help="Optimization factorial arm")
    parser.add_argument("--cosine", action="store_true", help="Use cosine annealing in a standalone run")
    parser.add_argument("--label-smoothing", action="store_true", help="Use label smoothing in a standalone run")
    parser.add_argument("--smoothing-epsilon", type=float, default=0.1)
    parser.add_argument("--t-max", type=int, default=30)
    parser.add_argument("--eta-min", type=float, default=1e-5)
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if absent")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-per-class", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--model", default="baseline_cnn")
    parser.add_argument("--input-size", type=int, default=32)
    parser.add_argument("--normalization", choices=("cifar_train", "imagenet"), default="cifar_train")
    parser.add_argument("--pretrained", action="store_true", help="Load and verify ImageNet ResNet-18 weights")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.experiment:
        expected_cosine, expected_smoothing = EXPERIMENTS[args.experiment]
        if (args.cosine and not expected_cosine) or (args.label_smoothing and not expected_smoothing):
            parser.error("Optimization flags conflict with the selected experiment")
        args.cosine, args.label_smoothing = expected_cosine, expected_smoothing
    if args.output_dir is None:
        args.output_dir = (Path("outputs/optimization") / args.augmentation / args.experiment
                           if args.experiment else Path("outputs/baseline" if args.augmentation == "a0" else f"outputs/{args.augmentation}"))
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch-size must be positive; num-workers must be nonnegative")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning-rate must be positive; weight-decay must be nonnegative")
    if args.experiment and (args.seed, args.val_per_class, args.batch_size, args.epochs,
                            args.learning_rate, args.weight_decay, args.model,
                            args.input_size, args.normalization, args.pretrained) != (
                            42, 500, 128, 30, 1e-3, 1e-4, "baseline_cnn",
                            32, "cifar_train", False):
        parser.error("T1-T3 require the controlled baseline model and 30-epoch training settings")
    if args.input_size < 32 or (args.pretrained and args.model != "resnet18"):
        parser.error("Require input-size >= 32; pretrained is only valid for resnet18")
    if not 0 <= args.smoothing_epsilon < 1 or args.t_max < 1 or args.eta_min < 0:
        parser.error("Require 0 <= smoothing-epsilon < 1, positive t-max, nonnegative eta-min")
    if args.cosine and args.eta_min >= args.learning_rate:
        parser.error("eta-min must be less than learning-rate for cosine annealing")
    return args


def save_history(history, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate", "epoch_seconds"))
        writer.writeheader()
        writer.writerows(history)


def main():
    args = parse_args()
    config = ExperimentConfig(seed=args.seed, val_per_class=args.val_per_class,
                              batch_size=args.batch_size, epochs=args.epochs,
                              learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                              num_workers=args.num_workers, model_name=args.model,
                              augmentation=args.augmentation, experiment=args.experiment,
                              cosine=args.cosine, label_smoothing=args.label_smoothing,
                              smoothing_epsilon=args.smoothing_epsilon,
                              t_max=args.t_max, eta_min=args.eta_min,
                              input_size=args.input_size, normalization=args.normalization,
                              pretrained=args.pretrained)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if (args.output_dir / "run_config.json").exists() or (args.output_dir / "best_model.pt").exists():
        raise FileExistsError(f"Output directory already contains a run: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)
    train_loader, val_loader, test_loader, metadata = build_loaders(
        args.data_dir, args.output_dir, config.seed, config.val_per_class,
        config.batch_size, config.num_workers, args.download, config.augmentation,
        config.input_size, config.normalization)
    model = build_model(config.model_name, num_classes=len(metadata["classes"]),
                        pretrained=config.pretrained).to(device)
    backbone_hash = (hashlib.sha256(model.backbone.conv1.weight.detach().cpu().numpy().tobytes()).hexdigest()
                     if config.model_name == "resnet18" else None)
    (args.output_dir / "run_config.json").write_text(json.dumps({**config.to_dict(), "device": str(device),
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "augmentation_parameters": AUGMENT_PARAMETERS,
        "pretrained_weights_name": getattr(model, "pretrained_weights_name", None),
        "pretrained_verified": getattr(model, "pretrained_verified", False),
        "initial_backbone_conv1_sha256": backbone_hash}, indent=2), encoding="utf-8")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    train_criterion = nn.CrossEntropyLoss(
        label_smoothing=config.smoothing_epsilon if config.label_smoothing else 0.0)
    validation_criterion = nn.CrossEntropyLoss()
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.t_max, eta_min=config.eta_min) if config.cosine else None)
    history = []
    best_accuracy = -1.0
    checkpoint_path = args.output_dir / "best_model.pt"
    print(f"Device: {device}; train/val/test: {metadata['train_count']}/{metadata['val_count']}/{metadata['test_count']}", flush=True)
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        batch_transform = (lambda images, targets: mix_batch(images, targets, config.augmentation)) if config.augmentation in ("a3", "a4") else None
        train_metrics = run_epoch(model, train_loader, train_criterion, device, optimizer, batch_transform)
        val_metrics = run_epoch(model, val_loader, validation_criterion, device)
        if scheduler is not None:
            scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        row = {"epoch": epoch, "train_loss": train_metrics["loss"],
               "train_accuracy": train_metrics["accuracy"], "val_loss": val_metrics["loss"],
               "val_accuracy": val_metrics["accuracy"], "learning_rate": learning_rate,
               "epoch_seconds": time.perf_counter() - start}
        history.append(row)
        save_history(history, args.output_dir / "history.csv")
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_accuracy": best_accuracy, "config": config.to_dict()}, checkpoint_path)
        train_accuracy = (f"{train_metrics['accuracy']:.4f}" if train_metrics["accuracy"] is not None
                          else "n/a (mixed labels)")
        print(f"Epoch {epoch:02d}/{config.epochs}: train acc {train_accuracy}, "
              f"val acc {val_metrics['accuracy']:.4f}, val loss {val_metrics['loss']:.4f}, "
              f"seconds {row['epoch_seconds']:.1f}", flush=True)
    if config.experiment is None:
        plot_history(history, args.output_dir)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    results, errors = evaluate(model, test_loader, device, metadata["classes"], args.output_dir)
    if config.experiment is None:
        plot_confusion(results["confusion_matrix"], metadata["classes"], args.output_dir)
        plot_errors(errors, metadata["classes"], metadata["mean"], metadata["std"], args.output_dir)
    print(f"Best epoch: {checkpoint['epoch']}; validation accuracy: {best_accuracy:.4f}; "
          f"test accuracy: {results['total_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
