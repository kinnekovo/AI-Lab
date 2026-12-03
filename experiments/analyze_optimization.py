"""Create compact T0-T7 reports; T4-T7 are offline simulations, not trained models."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.augment import STRATEGIES
from src.engine import run_epoch
from src.model import build_model
from src.optimization import DEFAULT_PATIENCES, EXPERIMENTS, simulate_early_stopping


def read_run(directory: Path, name: str):
    required = ("run_config.json", "history.csv", "split.npz", "data_metadata.json", "best_model.pt", "test_metrics.json")
    missing = [item for item in required if not (directory / item).exists()]
    if missing:
        raise FileNotFoundError(f"{name} incomplete in {directory}: {missing}")
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    metadata = json.loads((directory / "data_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))
    with (directory / "history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    with np.load(directory / "split.npz") as saved:
        split = (saved["train_idx"], saved["val_idx"])
    checkpoint = torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True)
    if len(history) != 30 or int(history[-1]["epoch"]) != 30:
        raise ValueError(f"{name} needs a complete 30-epoch history")
    expected_best = max(float(row["val_accuracy"]) for row in history)
    if abs(float(checkpoint["val_accuracy"]) - expected_best) > 1e-9:
        raise ValueError(f"{name} checkpoint disagrees with validation history")
    return {"config": config, "metadata": metadata, "metrics": metrics,
            "history": history, "split": split, "checkpoint": checkpoint}


def validate_runs(runs, augmentation):
    baseline = runs["t0"]
    controlled = ("seed", "val_per_class", "batch_size", "epochs", "learning_rate",
                  "weight_decay", "model_name", "device")
    for name, run in runs.items():
        config = run["config"]
        if config.get("augmentation", "a0") != augmentation:
            raise ValueError(f"{name} uses a different augmentation")
        if any(config[key] != baseline["config"][key] for key in controlled):
            raise ValueError(f"{name} changes a controlled training variable")
        if any(not np.array_equal(run["split"][j], baseline["split"][j]) for j in (0, 1)):
            raise ValueError(f"{name} uses a different data split")
        if not np.allclose(run["metadata"]["mean"], baseline["metadata"]["mean"]) or not np.allclose(run["metadata"]["std"], baseline["metadata"]["std"]):
            raise ValueError(f"{name} uses different normalization")
        if (bool(config.get("cosine", False)), bool(config.get("label_smoothing", False))) != EXPERIMENTS[name]:
            raise ValueError(f"{name} optimization flags do not match its experiment ID")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def missing_test_loss(run, data_dir):
    """Evaluate an old T0 checkpoint with ordinary CE, without changing its files."""
    mean, std = run["metadata"]["mean"], run["metadata"]["std"]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    dataset = datasets.CIFAR10(root=str(data_dir), train=False, download=False, transform=transform)
    loader = DataLoader(dataset, batch_size=run["config"]["batch_size"], shuffle=False, num_workers=0,
                        pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(run["config"]["model_name"], num_classes=len(dataset.classes)).to(device)
    model.load_state_dict(run["checkpoint"]["model_state"])
    return run_epoch(model, loader, nn.CrossEntropyLoss(), device)["loss"]


def plot_comparison(runs, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, run in runs.items():
        history = run["history"]
        epochs = [int(row["epoch"]) for row in history]
        axes[0].plot(epochs, [float(row["val_loss"]) for row in history], label=name.upper())
        axes[1].plot(epochs, [float(row["val_accuracy"]) for row in history], label=name.upper())
    for ax, label in zip(axes, ("Validation loss", "Validation accuracy")):
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "validation_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for name, run in runs.items():
        history = run["history"]
        base_lr = float(run["config"]["learning_rate"])
        lrs = [float(row["learning_rate"]) if row.get("learning_rate") not in (None, "") else base_lr
               for row in history]
        ax.plot([int(row["epoch"]) for row in history], lrs, label=name.upper())
    ax.set(xlabel="Epoch", ylabel="Learning rate", title="Learning-rate schedule")
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "learning_rate.png", dpi=180)
    plt.close(fig)


def analyze(augmentation, t0_dir, output_root, patience=5, min_delta=0.0,
            patience_grid=DEFAULT_PATIENCES, analysis_name="analysis", data_dir=Path("data")):
    if (augmentation not in STRATEGIES or patience < 1 or min_delta < 0
            or not analysis_name or Path(analysis_name).name != analysis_name):
        raise ValueError("Invalid augmentation or early-stopping parameters")
    directories = {"t0": t0_dir, **{name: output_root / name for name in ("t1", "t2", "t3")}}
    runs = {name: read_run(directory, name) for name, directory in directories.items()}
    validate_runs(runs, augmentation)
    for run in runs.values():
        if "test_loss" not in run["metrics"]:
            run["metrics"]["test_loss"] = missing_test_loss(run, data_dir)
    out = output_root / analysis_name
    if (out / "optimization_comparison.csv").exists():
        raise FileExistsError(f"Analysis already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    early_rows = []
    comparison_rows = []
    t0_best = float(runs["t0"]["checkpoint"]["val_accuracy"])
    for i, (name, run) in enumerate(runs.items()):
        config = run["config"]
        best_val = float(run["checkpoint"]["val_accuracy"])
        actual = {"experiment": name.upper(), "result_type": "trained",
                  "source_run": str(directories[name]), "augmentation": augmentation,
                  "cosine": bool(config.get("cosine", False)),
                  "label_smoothing": bool(config.get("label_smoothing", False)),
                  "early_stopping": False, "stop_epoch": 30,
                  "best_epoch": int(run["checkpoint"]["epoch"]),
                  "best_val_accuracy": best_val,
                  "test_accuracy": run["metrics"]["total_accuracy"],
                  "test_loss": run["metrics"]["test_loss"],
                  "saved_epochs": 0, "estimated_saved_seconds": 0,
                  "delta_vs_t0_val_pp": 100 * (best_val - t0_best)}
        comparison_rows.append(actual)
        for p in sorted(set((*patience_grid, patience))):
            simulated = simulate_early_stopping(run["history"], p, min_delta)
            early_rows.append({"source_experiment": name.upper(), "result_type": "offline_simulation",
                               "augmentation": augmentation, "patience": p, "min_delta": min_delta,
                               **simulated, "test_accuracy": None})
            if p == patience:
                comparison_rows.append({"experiment": f"T{i + 4}", "result_type": "offline_simulation",
                    "source_run": str(directories[name]), "augmentation": augmentation,
                    "cosine": actual["cosine"], "label_smoothing": actual["label_smoothing"],
                    "early_stopping": True, "stop_epoch": simulated["stop_epoch"],
                    "best_epoch": simulated["best_epoch_before_stop"],
                    "best_val_accuracy": simulated["best_val_accuracy_before_stop"],
                    "test_accuracy": None, "test_loss": None, "saved_epochs": simulated["saved_epochs"],
                    "estimated_saved_seconds": simulated["estimated_saved_seconds"],
                    "delta_vs_t0_val_pp": 100 * (simulated["best_val_accuracy_before_stop"] - t0_best)})
    comparison_rows.sort(key=lambda row: int(row["experiment"][1:]))
    save_csv(out / "optimization_comparison.csv", comparison_rows)
    save_csv(out / "early_stopping_analysis.csv", early_rows)
    (out / "analysis_config.json").write_text(json.dumps({"augmentation": augmentation,
        "t0_dir": str(t0_dir), "patience": patience, "min_delta": min_delta,
        "patience_grid": sorted(set((*patience_grid, patience))),
        "simulation_note": "T4-T7 have no trained checkpoint or measured test accuracy. Missing timing remains blank."},
        indent=2), encoding="utf-8")
    plot_comparison(runs, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--augmentation", choices=STRATEGIES, required=True)
    parser.add_argument("--t0-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--analysis-name", default="analysis", help="New analysis subdirectory name")
    args = parser.parse_args()
    output_root = args.output_root or Path("outputs/optimization") / args.augmentation
    print(analyze(args.augmentation, args.t0_dir, output_root, args.patience,
                  args.min_delta, analysis_name=args.analysis_name, data_dir=args.data_dir))


if __name__ == "__main__":
    main()
