"""Training-only augmentations for the controlled A0-A4 comparison."""
import math

import torch
from torch.nn import functional as F
from torchvision import transforms

STRATEGIES = ("a0", "a1", "a2", "a3", "a4")
AUGMENT_PARAMETERS = {
    "crop": {"size": 32, "padding": 4},
    "flip_probability": 0.5,
    "erasing": {"p": 0.5, "scale": (0.02, 0.20), "ratio": (0.3, 3.3), "value": 0},
    "mixup_alpha": 0.2,
    "cutmix_alpha": 1.0,
    "occlusion_size": 10,
    "occlusion_seed": 2026,
}


def train_transform(strategy: str, mean, std, input_size: int = 32):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown augmentation strategy: {strategy}")
    operations = []
    if strategy != "a0":
        operations += [transforms.RandomCrop(**AUGMENT_PARAMETERS["crop"]),
                       transforms.RandomHorizontalFlip(AUGMENT_PARAMETERS["flip_probability"])]
    if input_size != 32:
        operations.append(transforms.Resize((input_size, input_size)))
    operations += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if strategy == "a2":
        operations.append(transforms.RandomErasing(**AUGMENT_PARAMETERS["erasing"]))
    return transforms.Compose(operations)


def mix_batch(images: torch.Tensor, targets: torch.Tensor, strategy: str):
    """Return mixed images, soft targets, and the effective original-image weight."""
    if strategy not in ("a3", "a4"):
        return images, targets, None
    alpha = AUGMENT_PARAMETERS["mixup_alpha" if strategy == "a3" else "cutmix_alpha"]
    sampled = torch.distributions.Beta(alpha, alpha).sample().item()
    permutation = torch.randperm(images.size(0), device=images.device)
    other_images, other_targets = images[permutation], targets[permutation]
    if strategy == "a3":
        mixed_images = sampled * images + (1 - sampled) * other_images
        original_weight = sampled
    else:
        height, width = images.shape[-2:]
        box_width = int(width * math.sqrt(1 - sampled))
        box_height = int(height * math.sqrt(1 - sampled))
        center_x = int(torch.randint(width, (1,)).item())
        center_y = int(torch.randint(height, (1,)).item())
        x1, x2 = max(center_x - box_width // 2, 0), min(center_x + (box_width + 1) // 2, width)
        y1, y2 = max(center_y - box_height // 2, 0), min(center_y + (box_height + 1) // 2, height)
        mixed_images = images.clone()
        mixed_images[:, :, y1:y2, x1:x2] = other_images[:, :, y1:y2, x1:x2]
        original_weight = 1 - ((x2 - x1) * (y2 - y1)) / (height * width)
    classes = 10
    soft_targets = (original_weight * F.one_hot(targets, classes).float()
                    + (1 - original_weight) * F.one_hot(other_targets, classes).float())
    return mixed_images, soft_targets, original_weight
