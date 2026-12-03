"""Synthetic ResNet-18 Mixup/label-smoothing check; no ImageNet download."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.augment import mix_batch
from src.engine import run_epoch
from src.model import build_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(TensorDataset(torch.rand(2, 3, 128, 128), torch.tensor([0, 1])), batch_size=2)
    model = build_model("resnet18", pretrained=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)
    train = run_epoch(model, loader, nn.CrossEntropyLoss(label_smoothing=0.05), device,
                      optimizer, lambda images, targets: mix_batch(images, targets, "a3"))
    validation = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    scheduler.step()
    assert train["accuracy"] is None and validation["accuracy"] is not None
    assert torch.isfinite(torch.tensor([train["loss"], validation["loss"]])).all()
    print(f"ResNet synthetic smoke check passed on {device}; pretrained loading is separately unit-tested")


if __name__ == "__main__":
    main()
