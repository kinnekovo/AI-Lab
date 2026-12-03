import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from .augment import train_transform
from .split import load_or_create_split, training_statistics

CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def build_loaders(data_dir: Path, output_dir: Path, seed: int, val_per_class: int,
                  batch_size: int, num_workers: int, download: bool, augmentation: str = "a0"):
    raw_train = datasets.CIFAR10(root=str(data_dir), train=True, download=download)
    train_idx, val_idx = load_or_create_split(raw_train.targets, output_dir / "split.npz", seed, val_per_class)
    mean, std = training_statistics(raw_train.data, train_idx)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    raw_train.transform = train_transform(augmentation, mean, std)
    val_set = datasets.CIFAR10(root=str(data_dir), train=True, download=False, transform=transform)
    test_set = datasets.CIFAR10(root=str(data_dir), train=False, download=download, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(Subset(raw_train, train_idx.tolist()), shuffle=True, generator=generator, **common)
    val_loader = DataLoader(Subset(val_set, val_idx.tolist()), shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    metadata = {"train_count": len(train_idx), "val_count": len(val_idx), "test_count": len(test_set),
                "mean": mean, "std": std, "classes": list(raw_train.classes)}
    (output_dir / "data_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return train_loader, val_loader, test_loader, metadata
