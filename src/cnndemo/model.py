"""ResNet-18 with two heads: the new land-use head, and ImageNet's original.

One pass through the shared backbone gives both outputs (PLAN 5.4):

    landuse   (N, 21)    trained here
    imagenet  (N, 1000)  torchvision's fc layer, frozen, never trained

Full fine-tuning changes every backbone weight and batch-norm statistic, so
the frozen ImageNet head ends up reading features it was never trained on:
that is the forgetting the browser demo shows (PLAN 5.6).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from cnndemo.data import CLASSES

TORCHVISION_PARAMS = 11_689_512           # resnet18, 1000 classes
LANDUSE_HEAD = 512 * len(CLASSES) + len(CLASSES)   # 10,773


class TwoHead(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        r = models.resnet18(weights="DEFAULT" if pretrained else None)
        self.imagenet = r.fc
        r.fc = nn.Identity()
        self.backbone = r
        self.landuse = nn.Linear(512, len(CLASSES))
        for p in self.imagenet.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.backbone(x)
        return self.landuse(f), self.imagenet(f)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def trainable(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]
