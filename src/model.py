import torch
from torch import nn
from torchvision import models


def conv_block(in_channels: int, out_channels: int, attention: nn.Module | None = None) -> nn.Sequential:
    layers = []
    for source in (in_channels, out_channels):
        layers.extend((
            nn.Conv2d(source, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ))
    if attention is not None:
        layers.append(attention)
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

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Last convolution, shared by all three architectures for later Grad-CAM."""
        return self.features[2][3]


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = self.mlp(torch.nn.functional.adaptive_avg_pool2d(x, 1))
        maximum = self.mlp(torch.nn.functional.adaptive_max_pool2d(x, 1))
        return x * self.gate(average + maximum)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("Spatial attention kernel size must be odd")
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        weights = self.gate(self.conv(torch.cat((average, maximum), dim=1)))
        return x * weights


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class CBAMCNN(BaselineCNN):
    def __init__(self, num_classes: int = 10):
        nn.Module.__init__(self)
        self.features = nn.Sequential(
            conv_block(3, 64, CBAM(64)),
            conv_block(64, 128, CBAM(128)),
            conv_block(128, 256, CBAM(256)),
        )
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, num_classes))


class TransformerCNN(BaselineCNN):
    def __init__(self, num_classes: int = 10):
        nn.Module.__init__(self)
        self.features = nn.Sequential(
            conv_block(3, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, 16, 256))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=4, dim_feedforward=512, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature_map = self.features(x)
        if feature_map.shape[1:] != (256, 4, 4):
            raise ValueError("TransformerCNN expects CIFAR-10 sized 32x32 inputs")
        tokens = feature_map.flatten(2).transpose(1, 2)
        encoded = self.encoder(tokens + self.position_embedding)
        return self.classifier(encoded.mean(dim=1))


class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        # Download/load errors propagate. There is deliberately no random-init fallback.
        self.backbone = models.resnet18(weights=weights)
        if pretrained:
            expected = weights.get_state_dict(progress=False, check_hash=True)["conv1.weight"]
            if not torch.equal(self.backbone.conv1.weight.detach().cpu(), expected):
                raise RuntimeError("ImageNet pretrained ResNet-18 weights did not load correctly")
        self.backbone.fc = nn.Linear(512, num_classes)
        self.pretrained_weights_name = weights.name if weights is not None else None
        self.pretrained_verified = bool(pretrained)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @property
    def gradcam_target_layer(self) -> nn.Module:
        return self.backbone.layer4[-1].conv2


MODEL_REGISTRY = {
    "baseline_cnn": BaselineCNN,
    "cbam_cnn": CBAMCNN,
    "transformer_cnn": TransformerCNN,
    "resnet18": ResNet18Classifier,
}


def build_model(name: str, num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    try:
        if pretrained and name != "resnet18":
            raise ValueError("Pretrained weights are supported only for resnet18")
        if name == "resnet18":
            return MODEL_REGISTRY[name](num_classes=num_classes, pretrained=pretrained)
        return MODEL_REGISTRY[name](num_classes=num_classes)
    except KeyError as exc:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY)}") from exc
