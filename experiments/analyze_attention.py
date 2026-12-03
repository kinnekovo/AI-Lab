"""Summarize completed M0-M2 runs with compact figures and one FLOP convention."""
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

from src.complexity import FLOP_CONVENTION, profile_model
from src.model import build_model

MODEL_NAMES = {"m0": "baseline_cnn", "m1": "cbam_cnn", "m2": "transformer_cnn"}
CONTROLLED_KEYS = ("seed", "val_per_class", "batch_size", "epochs", "learning_rate",
                   "weight_decay", "num_workers", "augmentation", "cosine",
                   "label_smoothing", "smoothing_epsilon", "t_max", "eta_min", "device")


def load_run(path: Path, name: str):
    required = ("run_config.json", "data_metadata.json", "history.csv", "split.npz", "best_model.pt", "test_metrics.json")
    missing = [file for file in required if not (path / file).exists()]
    if missing:
        raise FileNotFoundError(f"{name} is incomplete at {path}: {missing}")
    config = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
    metadata = json.loads((path / "data_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((path / "test_metrics.json").read_text(encoding="utf-8"))
    with (path / "history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    with np.load(path / "split.npz") as saved:
        split = (saved["train_idx"], saved["val_idx"])
    if len(history) != 30 or int(history[-1]["epoch"]) != 30:
        raise ValueError(f"{name} must contain all 30 epochs")
    if "test_loss" not in metrics:
        raise ValueError(f"{name} needs ordinary-CE test loss")
    checkpoint = torch.load(path / "best_model.pt", map_location="cpu", weights_only=True)
    best = max(history, key=lambda row: float(row["val_accuracy"]))
    if (int(checkpoint["epoch"]) != int(best["epoch"]) or
            abs(float(checkpoint["val_accuracy"]) - float(best["val_accuracy"])) > 1e-9):
        raise ValueError(f"{name} checkpoint disagrees with its validation history")
    return {"path": path, "config": config, "metadata": metadata,
            "metrics": metrics, "history": history, "split": split}


def validate_runs(runs):
    reference = runs["m0"]
    for name, run in runs.items():
        config = run["config"]
        if config["model_name"] != MODEL_NAMES[name]:
            raise ValueError(f"{name} has the wrong model")
        if any(config[key] != reference["config"][key] for key in CONTROLLED_KEYS):
            raise ValueError(f"{name} changes a controlled setting")
        if config["augmentation_parameters"] != reference["config"]["augmentation_parameters"]:
            raise ValueError(f"{name} changes the data-augmentation parameters")
        if any(not np.array_equal(run["split"][j], reference["split"][j]) for j in (0, 1)):
            raise ValueError(f"{name} changes the train/validation split")
        if not np.allclose(run["metadata"]["mean"], reference["metadata"]["mean"]) or not np.allclose(run["metadata"]["std"], reference["metadata"]["std"]):
            raise ValueError(f"{name} changes normalization")
    c = reference["config"]
    if not (c["model_name"] == "baseline_cnn" and c["augmentation"] == "a3" and
            c["cosine"] and c["label_smoothing"] and c["smoothing_epsilon"] == 0.05 and
            c["epochs"] == 30):
        raise ValueError("M0 must be the completed A3 + Cosine + Label Smoothing T3")


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(runs, out, display_names=None):
    display_names = display_names or {name: name.upper() for name in runs}
    colors = dict(zip(runs, ("#3265a8", "#ce7742", "#4a936b")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name, run in runs.items():
        history = run["history"]
        epochs = [int(row["epoch"]) for row in history]
        axes[0].plot(epochs, [float(row["val_loss"]) for row in history], label=display_names[name], color=colors[name])
        axes[1].plot(epochs, [float(row["val_accuracy"]) for row in history], label=display_names[name], color=colors[name])
    for ax, label in zip(axes, ("Validation loss", "Validation accuracy")):
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "validation_comparison.png", dpi=180)
    plt.close(fig)

    classes = next(iter(runs.values()))["metadata"]["classes"]
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for offset, (name, run) in enumerate(runs.items()):
        values = [run["metrics"]["per_class_accuracy"][cls] for cls in classes]
        ax.bar(x + (offset - 1) * 0.26, values, width=0.26, label=display_names[name], color=colors[name])
    ax.set(xticks=x, xticklabels=classes, ylim=(0, 1), ylabel="Accuracy", title="Test accuracy by class")
    ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "class_accuracy.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, (name, run) in zip(axes, runs.items()):
        matrix = np.asarray(run["metrics"]["confusion_matrix"], dtype=float)
        fractions = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        image = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        ax.set(title=display_names[name], xticks=range(10), yticks=range(10),
               xticklabels=classes, yticklabels=classes, xlabel="Predicted")
        ax.tick_params(axis="x", labelrotation=90, labelsize=6)
        ax.tick_params(axis="y", labelsize=6)
    axes[0].set_ylabel("True")
    fig.colorbar(image, ax=axes, label="Row fraction", shrink=0.75, pad=0.02)
    fig.subplots_adjust(left=0.07, right=0.91, bottom=0.23, top=0.87, wspace=0.15)
    fig.savefig(out / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def analyze(m0_dir: Path, output_root: Path):
    paths = {"m0": m0_dir, "m1": output_root / "m1", "m2": output_root / "m2"}
    runs = {name: load_run(path, name) for name, path in paths.items()}
    validate_runs(runs)
    out = output_root / "analysis"
    if (out / "attention_comparison.csv").exists():
        raise FileExistsError(f"Attention analysis already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, run in runs.items():
        model = build_model(MODEL_NAMES[name])
        parameters, flops = profile_model(model)
        history = run["history"]
        best = max(history, key=lambda row: float(row["val_accuracy"]))
        train_seconds = sum(float(row["epoch_seconds"]) for row in history)
        rows.append({"experiment": name.upper(), "model": MODEL_NAMES[name],
                     "best_epoch": int(best["epoch"]),
                     "best_val_accuracy": float(best["val_accuracy"]),
                     "test_accuracy": run["metrics"]["total_accuracy"],
                     "test_loss": run["metrics"]["test_loss"],
                     "trainable_parameters": parameters, "forward_flops": flops,
                     "train_seconds": train_seconds,
                     "delta_val_vs_m0_pp": 0.0, "delta_test_vs_m0_pp": 0.0,
                     "parameter_ratio_vs_m0": 1.0, "flops_ratio_vs_m0": 1.0,
                     "train_time_ratio_vs_m0": 1.0})
    base = rows[0]
    for row in rows:
        row["delta_val_vs_m0_pp"] = 100 * (row["best_val_accuracy"] - base["best_val_accuracy"])
        row["delta_test_vs_m0_pp"] = 100 * (row["test_accuracy"] - base["test_accuracy"])
        row["parameter_ratio_vs_m0"] = row["trainable_parameters"] / base["trainable_parameters"]
        row["flops_ratio_vs_m0"] = row["forward_flops"] / base["forward_flops"]
        row["train_time_ratio_vs_m0"] = row["train_seconds"] / base["train_seconds"]
    save_rows(out / "attention_comparison.csv", rows)
    (out / "analysis_config.json").write_text(json.dumps({"m0_source": str(m0_dir),
        "flop_convention": FLOP_CONVENTION,
        "train_time_note": "Sum of logged epoch_seconds; excludes loading, checkpointing, and final testing.",
        "selection_note": "Each checkpoint was selected only by validation accuracy; test metrics are reported afterwards."},
        indent=2), encoding="utf-8")
    plot_results(runs, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m0-dir", type=Path, default=Path("outputs/optimization/a3/t3"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/attention"))
    args = parser.parse_args()
    print(analyze(args.m0_dir, args.output_root))


if __name__ == "__main__":
    main()
