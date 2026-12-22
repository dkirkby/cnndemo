"""The model and the training core, on synthetic data: no dataset needed.

Tests marked `weights` need torchvision's ResNet-18 ImageNet weights in the
local torch cache (`uv run cnndemo data` does not fetch them; the first
pretrained run does). They are skipped when the file is absent, so the suite
never downloads anything.
"""

from pathlib import Path

import pytest
import torch
from torchvision import models

from cnndemo import data, train as T
from cnndemo.model import LANDUSE_HEAD, TORCHVISION_PARAMS, TwoHead

W = models.ResNet18_Weights.DEFAULT
CACHED = (Path(torch.hub.get_dir()) / "checkpoints" / W.url.split("/")[-1]).exists()
weights = pytest.mark.skipif(not CACHED, reason="ResNet-18 weights not in the torch cache")
K = len(data.CLASSES)


def colours(n_per_class: int, size: int = 32, seed: int = 0) -> T.Split:
    """Each class a distinct flat colour, plus noise: trivially separable."""
    base = torch.randint(0, 256, (K, 3, 1, 1), generator=torch.Generator().manual_seed(99))
    g = torch.Generator().manual_seed(seed)   # the seed changes the noise, not the classes
    y = torch.arange(K).repeat_interleave(n_per_class)
    noise = torch.randint(-20, 21, (len(y), 3, size, size), generator=g)
    x = (base[y] + noise).clamp(0, 255).to(torch.uint8)
    return T.Split(x, y, [f"{data.CLASSES[i]}/{j}" for j, i in enumerate(y.tolist())])


def test_parameter_counts():
    m = TwoHead(pretrained=False)
    assert LANDUSE_HEAD == 10_773
    assert sum(p.numel() for p in m.parameters()) == TORCHVISION_PARAMS + LANDUSE_HEAD == 11_700_285
    assert sum(p.numel() for p in m.landuse.parameters()) == LANDUSE_HEAD
    assert not any(p.requires_grad for p in m.imagenet.parameters())


def test_both_outputs():
    a, b = TwoHead(pretrained=False)(torch.zeros(2, 3, 64, 64))
    assert a.shape == (2, K) and b.shape == (2, 1000)


def test_per_class_subset():
    s = colours(6)
    sub = T.per_class(s, 2, seed=0)
    assert len(sub.y) == 2 * K
    assert torch.bincount(sub.y, minlength=K).tolist() == [2] * K
    assert T.per_class(s, 60, seed=0) is s


def test_tiny_training_run_learns():
    tr, va = colours(2, seed=0), colours(2, seed=1)
    m, hist = T.fit(tr, va, size=32, epochs=8, mode="scratch", batch=16, evals=8,
                    log=lambda *_: None)
    assert hist[-1]["val"] > 3 / K           # well above chance (1/21)
    assert hist[-1]["loss"] < hist[0]["loss"]


def test_elapsed_counts_unlogged_epochs():
    tr = colours(1)
    _, hist = T.fit(tr, tr, size=32, epochs=4, mode="scratch", batch=21, evals=2,
                    log=lambda *_: None)
    assert [h["epoch"] for h in hist] == [2, 4]
    assert hist[-1]["elapsed"] > sum(h["seconds"] for h in hist)


@weights
def test_imagenet_head_untouched_by_finetuning():
    ref = models.resnet18(weights=W).fc.state_dict()
    tr = colours(1)
    m, _ = T.fit(tr, tr, size=32, epochs=1, mode="finetune", batch=21, evals=1,
                 log=lambda *_: None)
    for k, v in m.imagenet.state_dict().items():
        assert torch.equal(v, ref[k]), k


@weights
def test_probe_leaves_backbone_frozen():
    ref = models.resnet18(weights=W).state_dict()
    tr = colours(3)
    m, _ = T.probe(tr, tr, size=32, log=lambda *_: None)
    for k, v in m.backbone.state_dict().items():
        assert torch.equal(v, ref[k]), k
    assert not any(p.requires_grad for p in m.backbone.parameters())
    # the copied head reproduces the classifier: perfect on separable colours
    assert T.accuracy(T.predict(m, tr.x, 32, "cpu"), tr.y)[0] == 1.0
