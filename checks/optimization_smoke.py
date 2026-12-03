"""Synthetic T1-T3 check; no CIFAR-10 loading or formal training."""
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.augment import mix_batch
from src.engine import run_epoch
from src.model import build_model
from src.optimization import EXPERIMENTS


def main():
    device = torch.device("cpu")
    images = torch.rand(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    for name in ("t1", "t2", "t3"):
        cosine, smoothing = EXPERIMENTS[name]
        model = build_model("baseline_cnn").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5) if cosine else None
        train_loss = torch.nn.CrossEntropyLoss(label_smoothing=0.05 if smoothing else 0.0)
        validation_loss = torch.nn.CrossEntropyLoss()
        for augmentation in ("a0", "a3", "a4"):
            batch_transform = (lambda x, y, strategy=augmentation: mix_batch(x, y, strategy)) if augmentation in ("a3", "a4") else None
            train_metrics = run_epoch(model, loader, train_loss, device, optimizer, batch_transform)
            val_metrics = run_epoch(model, loader, validation_loss, device)
            assert torch.isfinite(torch.tensor([train_metrics["loss"], val_metrics["loss"]])).all()
            assert val_metrics["accuracy"] is not None
            if batch_transform:
                assert train_metrics["accuracy"] is None
            if scheduler:
                scheduler.step()
    print("Optimization synthetic smoke check passed")


if __name__ == "__main__":
    main()
