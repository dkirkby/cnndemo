"""ResNet-18 with two heads: the new land-use head, and ImageNet's original.

One pass through the shared backbone gives both outputs (PLAN 5.4):

    landuse   (N, 21)    trained here
    imagenet  (N, 1000)  torchvision's fc layer, frozen, never trained

Full fine-tuning changes every backbone weight and batch-norm statistic, so
the frozen ImageNet head ends up reading features it was never trained on:
that is the forgetting the browser demo shows (PLAN 5.6).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from cnndemo.data import CLASSES

TORCHVISION_PARAMS = 11_689_512           # resnet18, 1000 classes
WEIGHTS = models.ResNet18_Weights.DEFAULT
WEIGHTS_BYTES = 46_830_571
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
LANDUSE_HEAD = 512 * len(CLASSES) + len(CLASSES)   # 10,773


def weights_path() -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[-1]


def fetch_weights(assume_yes: bool = False) -> Path:
    """torchvision's ImageNet weights for ResNet-18, into torch's cache. Asks before downloading.

    torchvision would otherwise download them silently on first use.
    """
    path = weights_path()
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_SHA256:
        print(f"ResNet-18 weights: present, SHA-256 matches ({path})")
        return path
    print(f"Download the ResNet-18 ImageNet weights, {WEIGHTS_BYTES:,} bytes "
          f"({WEIGHTS_BYTES / 2**20:.1f} MiB), from\n  {WEIGHTS.url}\ninto {path.parent}")
    if not assume_yes and input("Proceed? [y/N] ").strip().lower() != "y":
        raise SystemExit("not downloaded")
    path.unlink(missing_ok=True)
    torch.hub.load_state_dict_from_url(WEIGHTS.url, progress=True, check_hash=True)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != WEIGHTS_SHA256:
        path.unlink()
        raise SystemExit(f"SHA-256 mismatch: got {got}")
    print("ResNet-18 weights: SHA-256 matches")
    return path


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
