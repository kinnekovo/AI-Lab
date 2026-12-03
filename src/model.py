import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    layers = []
    for source in (in_channels, out_channels):
        layers.extend((
            nn.Conv2d(source, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ))
    layers.append(nn.MaxPool2d(kernel_size=2))
    return nn.Sequential(*layers)


class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


MODEL_REGISTRY = {"baseline_cnn": BaselineCNN}


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    try:
        return MODEL_REGISTRY[name](num_classes=num_classes)
    except KeyError as exc:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY)}") from exc
