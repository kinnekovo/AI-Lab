"""Small synthetic check of the model, training loop, and checkpoint shape."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from tempfile import TemporaryDirectory

from src.engine import run_epoch
from src.evaluate import evaluate
from src.model import build_model
from src.plots import plot_confusion, plot_errors, plot_history


def main():
    torch.manual_seed(42)
    images = torch.rand(8, 3, 32, 32)
    labels = torch.arange(8) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    model = build_model("baseline_cnn")
    assert model(images[:2]).shape == (2, 10)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_metrics = run_epoch(model, loader, criterion, torch.device("cpu"), optimizer)
    val_metrics = run_epoch(model, loader, criterion, torch.device("cpu"))
    assert 0 <= train_metrics["accuracy"] <= 1
    assert 0 <= val_metrics["accuracy"] <= 1
    names = [str(i) for i in range(10)]
    Path("outputs").mkdir(exist_ok=True)
    with TemporaryDirectory(dir="outputs") as directory:
        output = Path(directory)
        checkpoint = output / "model.pt"
        torch.save({"model_state": model.state_dict()}, checkpoint)
        model.load_state_dict(torch.load(checkpoint, weights_only=True)["model_state"])
        results, errors = evaluate(model, loader, torch.device("cpu"), names, output)
        plot_history([{"epoch": 1, "train_loss": train_metrics["loss"],
                       "train_accuracy": train_metrics["accuracy"],
                       "val_loss": val_metrics["loss"],
                       "val_accuracy": val_metrics["accuracy"]}], output)
        plot_confusion(results["confusion_matrix"], names, output)
        plot_errors(errors, names, [0.5] * 3, [0.5] * 3, output)
        for filename in ("test_metrics.json", "confusion_matrix.csv", "misclassified.csv",
                         "training_curves.png", "confusion_matrix.png"):
            assert (output / filename).exists(), filename
    print("Synthetic model, training, evaluation, and plot check passed")


if __name__ == "__main__":
    main()
