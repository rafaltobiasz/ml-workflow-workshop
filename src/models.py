from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, hidden_sizes: List[int], num_classes: int = 10):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        in_features = 28 * 28
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(in_features, hidden), nn.ReLU()])
            in_features = hidden
        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self, channels: List[int] | None = None, num_classes: int = 10):
        super().__init__()
        c1, c2 = channels or [16, 32]
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(model_cfg: Dict, num_classes: int = 10) -> nn.Module:
    model_type = model_cfg.get("type", "mlp")
    if model_type == "mlp":
        return MLP(hidden_sizes=model_cfg.get("hidden_sizes", [128, 64]), num_classes=num_classes)
    if model_type == "cnn":
        return SmallCNN(channels=model_cfg.get("channels", [16, 32]), num_classes=num_classes)
    raise ValueError(f"Unknown model type: {model_type}")
