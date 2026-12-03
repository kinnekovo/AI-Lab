"""Train the CIFAR-10 baseline and evaluate the selected checkpoint once."""
import argparse
import csv
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.config import ExperimentConfig
from src.data import build_loaders
from src.engine import run_epoch
from src.evaluate import evaluate
from src.model import build_model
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
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if absent")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-per-class", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--model", default="baseline_cnn")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch-size must be positive; num-workers must be nonnegative")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning-rate must be positive; weight-decay must be nonnegative")
    return args


def save_history(history, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"))
        writer.writeheader()
        writer.writerows(history)


def main():
    args = parse_args()
    config = ExperimentConfig(seed=args.seed, val_per_class=args.val_per_class,
                              batch_size=args.batch_size, epochs=args.epochs,
                              learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                              num_workers=args.num_workers, model_name=args.model)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)
    (args.output_dir / "run_config.json").write_text(json.dumps({**config.to_dict(), "device": str(device),
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__}, indent=2), encoding="utf-8")
    train_loader, val_loader, test_loader, metadata = build_loaders(
        args.data_dir, args.output_dir, config.seed, config.val_per_class,
        config.batch_size, config.num_workers, args.download)
    model = build_model(config.model_name, num_classes=len(metadata["classes"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_accuracy = -1.0
    checkpoint_path = args.output_dir / "best_model.pt"
    print(f"Device: {device}; train/val/test: {metadata['train_count']}/{metadata['val_count']}/{metadata['test_count']}", flush=True)
    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": train_metrics["loss"],
               "train_accuracy": train_metrics["accuracy"], "val_loss": val_metrics["loss"],
               "val_accuracy": val_metrics["accuracy"]}
        history.append(row)
        save_history(history, args.output_dir / "history.csv")
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_accuracy": best_accuracy, "config": config.to_dict()}, checkpoint_path)
        print(f"Epoch {epoch:02d}/{config.epochs}: train acc {train_metrics['accuracy']:.4f}, "
              f"val acc {val_metrics['accuracy']:.4f}, val loss {val_metrics['loss']:.4f}", flush=True)
    plot_history(history, args.output_dir)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    results, errors = evaluate(model, test_loader, device, metadata["classes"], args.output_dir)
    plot_confusion(results["confusion_matrix"], metadata["classes"], args.output_dir)
    plot_errors(errors, metadata["classes"], metadata["mean"], metadata["std"], args.output_dir)
    print(f"Best epoch: {checkpoint['epoch']}; validation accuracy: {best_accuracy:.4f}; "
          f"test accuracy: {results['total_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
