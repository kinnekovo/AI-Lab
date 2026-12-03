"""Synthetic M0-M2 training check; does not load CIFAR-10 or train full epochs."""
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.augment import mix_batch
from src.complexity import profile_model
from src.engine import run_epoch
from src.model import build_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = DataLoader(TensorDataset(torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 2, 3])), batch_size=4)
    for name in ("baseline_cnn", "cbam_cnn", "transformer_cnn"):
        model = build_model(name).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)
        train = run_epoch(model, data, nn.CrossEntropyLoss(label_smoothing=0.05), device,
                          optimizer, lambda x, y: mix_batch(x, y, "a3"))
        validation = run_epoch(model, data, nn.CrossEntropyLoss(), device)
        scheduler.step()
        assert train["accuracy"] is None
        assert 0 <= validation["accuracy"] <= 1
        assert torch.isfinite(torch.tensor([train["loss"], validation["loss"]])).all()
        assert all(value > 0 for value in profile_model(build_model(name)))
    checkpoint = Path("outputs/optimization/a3/t3/best_model.pt")
    if checkpoint.exists():
        original = build_model("baseline_cnn")
        original.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"])
    print(f"Attention synthetic smoke check passed on {device}")


if __name__ == "__main__":
    main()
