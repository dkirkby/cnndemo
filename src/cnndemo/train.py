"""The training core: data in memory, preprocessing, and the three set-ups.

    scratch    every weight trained, from random initialization
    probe      ImageNet backbone frozen; logistic regression on its 512
               features, copied into the land-use head
    finetune   every weight trained (except the frozen ImageNet head),
               starting from ImageNet's

Preprocessing follows PLAN 5.1: the whole 256 x 256 square is resized to
S x S (no crop: an aerial scene's border is part of the scene), then
normalized with ImageNet's mean and standard deviation. Training adds a
random crop of 80-100% of the side and one of the 8 symmetries of the square
(PLAN 5.8); with `rotations=False`, only the horizontal flip.

Training set-up, from Stage 0 (notes/stage0.md section 5): AdamW, one-cycle
schedule, peak learning rate 3e-4, batch 32.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torchvision import models

from cnndemo import data
from cnndemo.model import TwoHead

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LR, BATCH = 3e-4, 32
REFERENCE_STEPS = 15 * math.ceil(1260 / BATCH)   # 15 epochs of the full training split


@dataclass
class Split:
    x: torch.Tensor   # uint8, (N, 3, 256, 256)
    y: torch.Tensor   # int64, (N,)
    paths: list[str]

    def take(self, idx) -> "Split":
        idx = torch.as_tensor(idx)
        return Split(self.x[idx], self.y[idx], [self.paths[i] for i in idx.tolist()])


def load_split(name: str) -> Split:
    paths = data.read_split(name)
    x = np.stack([data.load(data.IMAGES / p) for p in paths]).transpose(0, 3, 1, 2)
    y = [data.CLASSES.index(p.split("/")[0]) for p in paths]
    return Split(torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(y), paths)


def per_class(split: Split, n: int, seed: int) -> Split:
    """n training images of each class, chosen by a seeded shuffle within each class."""
    if n >= 60:
        return split
    gen = torch.Generator().manual_seed(1000 + seed)
    idx = []
    for c in range(len(data.CLASSES)):
        members = torch.nonzero(split.y == c).flatten()
        idx += members[torch.randperm(len(members), generator=gen)[:n]].tolist()
    return split.take(sorted(idx))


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


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------

@torch.no_grad()
def predict_both(m: nn.Module, x: torch.Tensor, size: int, device: str,
                 batch: int = 64) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(landuse logits, imagenet logits); a one-output model gives (logits, None).

    The model is moved to `device` and left there.
    """
    m.to(device).eval()
    a, b = [], []
    for i in range(0, len(x), batch):
        out = m(preprocess(x[i:i + batch], size).to(device))
        if isinstance(out, tuple):
            a.append(out[0].cpu())
            b.append(out[1].cpu())
        else:
            a.append(out.cpu())
    return torch.cat(a), (torch.cat(b) if b else None)


def predict(m: nn.Module, x: torch.Tensor, size: int, device: str, batch: int = 64) -> torch.Tensor:
    return predict_both(m, x, size, device, batch)[0]


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Top-1 accuracy and its binomial standard error."""
    a = float((logits.argmax(1) == y).float().mean())
    return a, (a * (1 - a) / len(y)) ** 0.5


def confusion(logits: torch.Tensor, y: torch.Tensor) -> list[list[int]]:
    """counts[true][predicted]."""
    k = len(data.CLASSES)
    m = torch.zeros(k, k, dtype=torch.int64)
    for t, p in zip(y.tolist(), logits.argmax(1).tolist()):
        m[t, p] += 1
    return m.tolist()


# --------------------------------------------------------------------------
# The three set-ups
# --------------------------------------------------------------------------

@torch.no_grad()
def features(x: torch.Tensor, size: int, device: str = "cpu", batch: int = 64,
             model: TwoHead | None = None) -> torch.Tensor:
    """The frozen ImageNet backbone's 512 features per image (the probe's input)."""
    backbone = (model or TwoHead(pretrained=True)).backbone.eval().to(device)
    return torch.cat([backbone(preprocess(x[i:i + batch], size).to(device)).cpu()
                      for i in range(0, len(x), batch)])


def probe(train: Split, val: Split, *, size: int, device: str = "cpu", seed: int = 0,
          log=print) -> tuple[TwoHead, list[dict]]:
    """Logistic regression on frozen features, C chosen on validation, copied into the head."""
    torch.manual_seed(seed)
    m = TwoHead(pretrained=True)
    m.freeze_backbone()
    t0 = time.perf_counter()
    ftr, fval = features(train.x, size, device, model=m), features(val.x, size, device, model=m)
    t_feat = time.perf_counter() - t0
    best = None
    for C in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        # sklearn 1.10 renamed C to alpha = 1/C, with identical results
        clf = LogisticRegression(alpha=1 / C, max_iter=5000).fit(ftr.numpy(), train.y.numpy())
        v = clf.score(fval.numpy(), val.y.numpy())
        if best is None or v > best[1]:
            best = (C, v, clf)
    C, v, clf = best
    with torch.no_grad():
        m.landuse.weight.copy_(torch.from_numpy(clf.coef_).float())
        m.landuse.bias.copy_(torch.from_numpy(clf.intercept_).float())
    m.to("cpu")
    elapsed = time.perf_counter() - t0
    log(f"  probe: C={C}, val {v:.3f}, features {t_feat:.1f} s, in all {elapsed:.1f} s")
    return m, [{"C": C, "val": v, "feature_seconds": t_feat, "elapsed": elapsed}]


def fit(train: Split, val: Split, *, size: int, epochs: int | None = None,
        mode: str = "finetune", pretrained: bool | None = None, lr: float = LR,
        batch: int = BATCH, device: str = "cpu", seed: int = 0, rotations: bool = True,
        evals: int = 15, log=print) -> tuple[nn.Module, list[dict]]:
    """Train every weight (finetune or scratch) with AdamW and a one-cycle schedule.

    epochs=None matches the optimizer steps of 15 epochs on the full training
    split, so a smaller training set (E-B) gets the same number of updates.
    Validation is evaluated `evals` times, spread evenly.
    `pretrained` is the Stage 0 spelling of mode, kept so notes/stage0.py runs.
    """
    if pretrained is not None:
        mode = "finetune" if pretrained else "scratch"
    per_epoch = math.ceil(len(train.y) / batch)
    if epochs is None:
        epochs = max(1, round(REFERENCE_STEPS / per_epoch))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = TwoHead(pretrained=(mode == "finetune")).to(device)
    opt = torch.optim.AdamW(m.trainable(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * per_epoch,
                                                pct_start=0.15)
    every = max(1, epochs // evals)
    history = []
    elapsed = 0.0   # training time only: validation passes are left out
    for epoch in range(1, epochs + 1):
        m.train()
        t0 = time.perf_counter()
        order = torch.randperm(len(train.y), generator=gen)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            xb = preprocess(augment(train.x[idx], gen, rotations), size).to(device)
            loss = F.cross_entropy(m(xb)[0], train.y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if device == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        elapsed += dt
        if epoch % every == 0 or epoch == epochs:
            acc, se = accuracy(predict(m, val.x, size, device), val.y)
            history.append({"epoch": epoch, "seconds": dt, "elapsed": elapsed, "val": acc,
                            "val_se": se, "loss": loss.item()})
            log(f"  epoch {epoch:3d}  {dt:5.1f} s  val {acc:.3f} +- {se:.3f}")
    return m.to("cpu"), history
