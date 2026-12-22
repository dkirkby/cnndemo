"""The training core: data in memory, preprocessing, the three set-ups.

Stage 0 uses it to measure; Stage 1 grows it into `cnndemo train`.

Preprocessing follows PLAN 5.1: the whole 256 x 256 square is resized to
S x S (no crop: an aerial scene's border is part of the scene), then
normalized with ImageNet's mean and standard deviation. Training adds a
random crop of 80-100% of the side and one of the 8 symmetries of the square
(PLAN 5.8), unless `rotations=False`, which keeps only the horizontal flip.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from cnndemo import data

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class Split:
    x: torch.Tensor   # uint8, (N, 3, 256, 256)
    y: torch.Tensor   # int64, (N,)
    paths: list[str]


def load_split(name: str) -> Split:
    paths = data.read_split(name)
    x = np.stack([data.load(data.IMAGES / p) for p in paths]).transpose(0, 3, 1, 2)
    y = [data.CLASSES.index(p.split("/")[0]) for p in paths]
    return Split(torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(y), paths)


def preprocess(x: torch.Tensor, size: int) -> torch.Tensor:
    """uint8 (N, 3, H, W) -> normalized float (N, 3, size, size)."""
    x = x.float() / 255
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True,
                          align_corners=False)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x: torch.Tensor, gen: torch.Generator, rotations: bool = True) -> torch.Tensor:
    """A random crop of 80-100% of the side, then a symmetry of the square."""
    n, _, h, w = x.shape
    out = torch.empty_like(x)
    for i in range(n):
        side = int(torch.randint(int(0.8 * h), h + 1, (1,), generator=gen))
        top = int(torch.randint(0, h - side + 1, (1,), generator=gen))
        left = int(torch.randint(0, w - side + 1, (1,), generator=gen))
        crop = x[i:i + 1, :, top:top + side, left:left + side]
        crop = F.interpolate(crop.float(), size=(h, w), mode="bilinear", antialias=True,
                             align_corners=False).round().clamp(0, 255).to(x.dtype)
        k = int(torch.randint(0, 8 if rotations else 2, (1,), generator=gen))
        if k % 2:
            crop = crop.flip(-1)
        out[i] = torch.rot90(crop, k // 2, (-2, -1))[0]
    return out


def resnet18(pretrained: bool, num_classes: int = len(data.CLASSES)) -> nn.Module:
    m = models.resnet18(weights="DEFAULT" if pretrained else None)
    m.fc = nn.Linear(512, num_classes)
    return m


@torch.no_grad()
def features(x: torch.Tensor, size: int, device: str = "cpu", batch: int = 64) -> torch.Tensor:
    """The frozen ImageNet backbone's 512 features per image (the linear probe's input)."""
    m = models.resnet18(weights="DEFAULT").eval().to(device)
    m.fc = nn.Identity()
    return torch.cat([m(preprocess(x[i:i + batch], size).to(device)).cpu()
                      for i in range(0, len(x), batch)])


@torch.no_grad()
def predict(m: nn.Module, x: torch.Tensor, size: int, device: str, batch: int = 64) -> torch.Tensor:
    m.eval()
    return torch.cat([m(preprocess(x[i:i + batch], size).to(device)).cpu()
                      for i in range(0, len(x), batch)])


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Top-1 accuracy and its binomial standard error."""
    a = float((logits.argmax(1) == y).float().mean())
    return a, (a * (1 - a) / len(y)) ** 0.5


def fit(train: Split, val: Split, *, size: int, epochs: int, pretrained: bool = True,
        lr: float = 1e-3, batch: int = 32, device: str = "cpu", seed: int = 0,
        rotations: bool = True, log=print) -> tuple[nn.Module, list[dict]]:
    """Train every weight (full fine-tune, or from scratch), AdamW, cosine schedule."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = resnet18(pretrained).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(train.y) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    history = []
    for epoch in range(1, epochs + 1):
        m.train()
        t0 = time.perf_counter()
        order = torch.randperm(len(train.y), generator=gen)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            xb = preprocess(augment(train.x[idx], gen, rotations), size).to(device)
            loss = F.cross_entropy(m(xb), train.y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if device == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        acc, se = accuracy(predict(m, val.x, size, device), val.y)
        history.append({"epoch": epoch, "seconds": dt, "val": acc, "val_se": se,
                        "loss": loss.item()})
        log(f"  epoch {epoch:2d}  {dt:5.1f} s  val {acc:.3f} +- {se:.3f}")
    return m, history
