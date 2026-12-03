"""Reusable CIFAR-style stratified split and training-only statistics."""
from pathlib import Path

import numpy as np


def load_or_create_split(labels, path: Path, seed: int, val_per_class: int):
    labels = np.asarray(labels)
    if val_per_class <= 0:
        raise ValueError("val_per_class must be positive")
    if path.exists():
        with np.load(path) as saved:
            if (int(saved["seed"]) != seed or int(saved["val_per_class"]) != val_per_class
                    or int(saved["dataset_size"]) != len(labels)):
                raise ValueError(f"Split settings do not match {path}; use a different output directory")
            train_idx, val_idx = saved["train_idx"], saved["val_idx"]
    else:
        rng = np.random.default_rng(seed)
        train_parts, val_parts = [], []
        for cls in np.unique(labels):
            indices = rng.permutation(np.flatnonzero(labels == cls))
            if val_per_class >= len(indices):
                raise ValueError("Validation split leaves no training samples")
            val_parts.append(indices[:val_per_class])
            train_parts.append(indices[val_per_class:])
        train_idx = np.sort(np.concatenate(train_parts))
        val_idx = np.sort(np.concatenate(val_parts))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, train_idx=train_idx, val_idx=val_idx, seed=seed,
                 val_per_class=val_per_class, dataset_size=len(labels))
    if len(np.intersect1d(train_idx, val_idx)) or len(train_idx) + len(val_idx) != len(labels):
        raise ValueError("Invalid saved train/validation split")
    return train_idx, val_idx


def training_statistics(images: np.ndarray, train_idx: np.ndarray):
    channel_sum = np.zeros(3, dtype=np.float64)
    square_sum = np.zeros(3, dtype=np.float64)
    count = 0
    for indices in np.array_split(train_idx, max(1, (len(train_idx) + 1023) // 1024)):
        pixels = images[indices].astype(np.float64) / 255.0
        channel_sum += pixels.sum(axis=(0, 1, 2))
        square_sum += np.square(pixels).sum(axis=(0, 1, 2))
        count += pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
    mean = channel_sum / count
    std = np.sqrt(np.maximum(square_sum / count - mean**2, 0))
    return mean.tolist(), std.tolist()
