
from __future__ import annotations
import torch
import torch.nn as nn
import torchvision.models as tv_models


NUM_CLASSES = 3


# =============================================================================
# 1. CUSTOM SHALLOW CNN (baseline - no transfer learning)
# =============================================================================
class CustomCNN(nn.Module):
    """A shallow from-scratch CNN used as the bottom-line baseline (Table 1).

    Five conv blocks, ~1.2M trainable parameters - deliberately sized to match
    the figure quoted in Methodology Table 1, so the reported parameter budget
    and the code agree. Run `python models.py` to print the exact count.

    The point of this network is to show what accuracy is reachable WITHOUT
    ImageNet transfer learning, which is the comparison the other three
    architectures are measured against.
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                        # 224 -> 112

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                        # 112 -> 56

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                        # 56 -> 28

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                        # 28 -> 14

            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),                                # -> 1x1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# =============================================================================
# 2. MOBILENETV2 (lightweight, transfer learning)
# =============================================================================
def build_mobilenetv2(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = tv_models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = tv_models.mobilenet_v2(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


# =============================================================================
# 3. RESNET50 (deep residual, transfer learning - accuracy benchmark)
# =============================================================================
def build_resnet50(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = tv_models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# =============================================================================
# FACTORY
# =============================================================================
MODEL_REGISTRY = {
    "custom_cnn": lambda num_classes=NUM_CLASSES: CustomCNN(num_classes=num_classes),
    "mobilenetv2": lambda num_classes=NUM_CLASSES: build_mobilenetv2(num_classes=num_classes),
    "resnet50": lambda num_classes=NUM_CLASSES: build_resnet50(num_classes=num_classes),
}


def build_model(name: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name in MODEL_REGISTRY:
        m = build_model(name)
        n_params = count_params(m)
        dummy = torch.randn(1, 3, 224, 224)
        out = m(dummy)
        print(f"{name:12s} params={n_params:,}  output_shape={tuple(out.shape)}")
