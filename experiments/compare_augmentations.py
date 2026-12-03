"""Compare completed A0-A4 runs without using test results for model selection."""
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
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.augment import AUGMENT_PARAMETERS, STRATEGIES
from src.model import build_model


class FixedOcclusion(Dataset):
    def __init__(self, source, size=10, seed=2026):
        self.source, self.size, self.seed = source, size, seed

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        image, target = self.source[index]
        height, width = image.shape[-2:]
        rng = np.random.default_rng(self.seed + index)
        top = int(rng.integers(0, height - self.size + 1))
        left = int(rng.integers(0, width - self.size + 1))
        image = image.clone()
        image[:, top:top + self.size, left:left + self.size] = 0
        return image, target


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        predictions = model(images.to(device, non_blocking=True)).argmax(1).cpu()
        correct += (predictions == labels).sum().item()
        total += labels.numel()
    return correct / total


def first_epoch_at(history, threshold):
    return next((int(row["epoch"]) for row in history if float(row["val_accuracy"]) >= threshold), None)


def read_history(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_comparison(histories, rows, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for strategy, history in histories.items():
        epochs = [int(row["epoch"]) for row in history]
        axes[0].plot(epochs, [float(row["val_accuracy"]) for row in history], label=strategy.upper())
        axes[1].plot(epochs, [float(row["val_loss"]) for row in history], label=strategy.upper())
    for ax, label in zip(axes, ("Validation accuracy", "Validation loss")):
        ax.set(xlabel="Epoch", ylabel=label, title=label)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "validation_curves.png", dpi=160)
    plt.close(fig)

    labels = [row["strategy"].upper() for row in rows]
    clean = [row["test_accuracy"] for row in rows]
    occluded = [row["occluded_accuracy"] for row in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.18, clean, width=0.36, label="Clean test")
    ax.bar(x + 0.18, occluded, width=0.36, label="Fixed occlusion")
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel="Accuracy", title="Clean and occluded test accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "occlusion_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--a0-dir", type=Path, default=Path("outputs/baseline-gpu"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    directories = {"a0": args.a0_dir, **{name: args.output_root / name for name in STRATEGIES[1:]}}
    configs, histories, splits, metadata = {}, {}, {}, {}
    for strategy, directory in directories.items():
        required = ("run_config.json", "data_metadata.json", "history.csv", "split.npz", "best_model.pt", "test_metrics.json")
        missing = [name for name in required if not (directory / name).exists()]
        if missing:
            raise FileNotFoundError(f"{strategy} is unfinished: missing {missing} in {directory}")
        configs[strategy] = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
        histories[strategy] = read_history(directory / "history.csv")
        metadata[strategy] = json.loads((directory / "data_metadata.json").read_text(encoding="utf-8"))
        with np.load(directory / "split.npz") as saved:
            splits[strategy] = (saved["train_idx"], saved["val_idx"])
        if len(histories[strategy]) != configs[strategy]["epochs"]:
            raise ValueError(f"{strategy} has not completed all configured epochs")
        if configs[strategy].get("augmentation", "a0") != strategy:
            raise ValueError(f"Wrong augmentation in {strategy} configuration")
    controlled = ("seed", "val_per_class", "batch_size", "epochs", "learning_rate", "weight_decay", "model_name", "device")
    reference = configs["a0"]
    for strategy in STRATEGIES[1:]:
        if any(configs[strategy][key] != reference[key] for key in controlled):
            raise ValueError(f"Training controls differ in {strategy}")
        if any(not np.array_equal(splits[strategy][j], splits["a0"][j]) for j in (0, 1)):
            raise ValueError(f"Data split differs in {strategy}")
        if not np.allclose(metadata[strategy]["mean"], metadata["a0"]["mean"]):
            raise ValueError(f"Normalization differs in {strategy}")
    mean, std = metadata["a0"]["mean"], metadata["a0"]["std"]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    clean_train = datasets.CIFAR10(root=str(args.data_dir), train=True, download=False, transform=transform)
    clean_test = datasets.CIFAR10(root=str(args.data_dir), train=False, download=False, transform=transform)
    rng = np.random.default_rng(1001)
    train_indices = splits["a0"][0]
    labels = np.asarray(clean_train.targets)
    probe_indices = np.sort(np.concatenate([
        rng.choice(train_indices[labels[train_indices] == cls], size=500, replace=False)
        for cls in range(10)]))
    common = dict(batch_size=reference["batch_size"], shuffle=False, num_workers=args.num_workers,
                  pin_memory=device.type == "cuda")
    probe_loader = DataLoader(Subset(clean_train, probe_indices.tolist()), **common)
    occluded_loader = DataLoader(FixedOcclusion(clean_test,
        AUGMENT_PARAMETERS["occlusion_size"], AUGMENT_PARAMETERS["occlusion_seed"]), **common)
    rows = []
    for strategy, directory in directories.items():
        checkpoint = torch.load(directory / "best_model.pt", map_location=device, weights_only=True)
        model = build_model(reference["model_name"], len(metadata["a0"]["classes"])).to(device)
        model.load_state_dict(checkpoint["model_state"])
        probe_accuracy = accuracy(model, probe_loader, device)
        occluded_accuracy = accuracy(model, occluded_loader, device)
        test_accuracy = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))["total_accuracy"]
        val_accuracy = float(checkpoint["val_accuracy"])
        rows.append({"strategy": strategy, "best_epoch": int(checkpoint["epoch"]),
                     "first_epoch_val_80": first_epoch_at(histories[strategy], 0.80),
                     "best_val_accuracy": val_accuracy, "clean_train_probe_accuracy": probe_accuracy,
                     "train_val_gap_pp": 100 * (probe_accuracy - val_accuracy),
                     "test_accuracy": test_accuracy, "gain_vs_a0_pp": 0.0,
                     "gain_vs_a1_pp": 0.0, "occluded_accuracy": occluded_accuracy,
                     "occlusion_drop_pp": 100 * (test_accuracy - occluded_accuracy)})
        print(f"{strategy.upper()}: test {test_accuracy:.4f}, occluded {occluded_accuracy:.4f}, gap {rows[-1]['train_val_gap_pp']:.2f} pp", flush=True)
    for row in rows:
        row["gain_vs_a0_pp"] = 100 * (row["test_accuracy"] - rows[0]["test_accuracy"])
        row["gain_vs_a1_pp"] = 100 * (row["test_accuracy"] - rows[1]["test_accuracy"])
    output_dir = args.output_root / "augmentation_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "comparison.json").write_text(json.dumps({"rows": rows, "probe_per_class": 500,
        "probe_seed": 1001, "occlusion_size": AUGMENT_PARAMETERS["occlusion_size"],
        "occlusion_seed": AUGMENT_PARAMETERS["occlusion_seed"]}, indent=2), encoding="utf-8")
    plot_comparison(histories, rows, output_dir)
    print(f"Saved comparison to {output_dir}")


if __name__ == "__main__":
    main()
