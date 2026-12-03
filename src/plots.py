from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_history(history, output_dir: Path):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        train_values = [r[f"train_{metric}"] for r in history]
        if all(value is not None for value in train_values):
            label = "train (mixed targets)" if metric == "loss" and history[0]["train_accuracy"] is None else "train"
            ax.plot(epochs, train_values, label=label)
        ax.plot(epochs, [r[f"val_{metric}"] for r in history], label="validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"Training and validation {metric}")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def plot_confusion(matrix, names, output_dir: Path):
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(np.asarray(matrix), cmap="Blues")
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="True", title="Test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def plot_errors(errors, names, mean, std, output_dir: Path):
    if not errors:
        return
    columns = 6
    rows = (len(errors) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.2, rows * 2.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, true, pred, confidence) in zip(axes.flat, errors):
        pixels = image.numpy().transpose(1, 2, 0) * np.asarray(std) + np.asarray(mean)
        ax.imshow(np.clip(pixels, 0, 1))
        ax.set_title(f"{names[true]} → {names[pred]}\n{confidence:.1%}", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "misclassified.png", dpi=160)
    plt.close(fig)
