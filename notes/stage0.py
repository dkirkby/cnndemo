"""Stage 0's measurements. Each subcommand records into notes/stage0.json.

    uv run python notes/stage0.py load        # decode cost
    uv run python notes/stage0.py original    # the unmodified ResNet-18 on aerial scenes
    uv run python notes/stage0.py probe       # linear probe at 128 and 224, CPU
    uv run python notes/stage0.py lr          # learning-rate check, full fine-tune
    uv run python notes/stage0.py curve       # epochs needed, 128 and 224 (mps)
    uv run python notes/stage0.py scratch     # from scratch, for scale (mps)
    uv run python notes/stage0.py recipe      # the in-class recipe, on CPU
    uv run python notes/stage0.py slow        # CPU-thread throttling as a slow laptop

The numbers in notes/stage0.md come from this file's JSON, not from memory.
"""

from __future__ import annotations

import collections
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torchvision import models

from cnndemo import data, train as T

OUT = Path(__file__).with_name("stage0.json")


def record(key: str, value) -> None:
    store = json.loads(OUT.read_text()) if OUT.exists() else {}
    store[key] = value
    store["_env"] = {"torch": torch.__version__, "python": platform.python_version(),
                     "machine": platform.machine(), "threads": torch.get_num_threads()}
    OUT.write_text(json.dumps(store, indent=1) + "\n")


def splits():
    t0 = time.perf_counter()
    s = {k: T.load_split(k) for k in ("train", "val", "test")}
    return s, time.perf_counter() - t0


def cmd_load():
    s, dt = splits()
    record("load", {"seconds_all_2100": round(dt, 2), "ms_per_image": round(1000 * dt / 2100, 2)})
    print(f"decoded 2,100 TIFFs in {dt:.1f} s")


def cmd_original():
    s, _ = splits()
    w = models.ResNet18_Weights.DEFAULT
    cats = w.meta["categories"]
    m = models.resnet18(weights=w)
    logits = T.predict(m, s["test"].x, 224, "cpu")
    top = logits.argmax(1)
    out = {}
    for c, name in enumerate(data.CLASSES):
        picks = collections.Counter(cats[int(i)] for i in top[s["test"].y == c])
        out[name] = picks.most_common(3)
        print(f"{name:18s} " + ", ".join(f"{k} ({v})" for k, v in picks.most_common(3)))
    record("original_imagenet_top1_on_test", out)


def probe(s, size):
    t0 = time.perf_counter()
    f = {k: T.features(v.x, size) for k, v in s.items()}
    t_feat = time.perf_counter() - t0
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        t1 = time.perf_counter()
        clf = LogisticRegression(C=C, max_iter=3000).fit(f["train"], s["train"].y)
        t_fit = time.perf_counter() - t1
        val = clf.score(f["val"], s["val"].y)
        if best is None or val > best[1]:
            best = (C, val, clf, t_fit)
    C, val, clf, t_fit = best
    a = clf.score(f["test"], s["test"].y)
    return {"size": size, "feature_seconds": round(t_feat, 1), "fit_seconds": round(t_fit, 1),
            "C": C, "val": round(val, 4), "test": round(a, 4),
            "test_se": round((a * (1 - a) / len(s["test"].y)) ** 0.5, 4)}


def cmd_probe():
    s, _ = splits()
    res = [probe(s, size) for size in (128, 224)]
    for r in res:
        print(r)
    record("probe_cpu", res)


def cmd_lr():
    s, _ = splits()
    res = {}
    for lr in (1e-4, 3e-4, 1e-3):
        print(f"lr {lr}")
        _, h = T.fit(s["train"], s["val"], size=128, epochs=5, lr=lr, device="mps")
        res[str(lr)] = h[-1]["val"]
    record("lr_check_128_5ep_mps", res)


def cmd_curve(lr: float):
    s, _ = splits()
    res = {}
    for size in (128, 224):
        print(f"size {size}")
        m, h = T.fit(s["train"], s["val"], size=size, epochs=15, lr=lr, device="mps")
        a, se = T.accuracy(T.predict(m, s["test"].x, size, "mps"), s["test"].y)
        res[str(size)] = {"lr": lr, "history": h, "test": round(a, 4), "test_se": round(se, 4)}
        print(f"  test {a:.3f} +- {se:.3f}")
    record("finetune_curve_mps", res)


def cmd_scratch():
    s, _ = splits()
    m, h = T.fit(s["train"], s["val"], size=128, epochs=30, lr=1e-3, pretrained=False,
                 device="mps")
    a, se = T.accuracy(T.predict(m, s["test"].x, 128, "mps"), s["test"].y)
    print(f"  test {a:.3f} +- {se:.3f}")
    record("scratch_128_30ep_mps", {"history": h, "test": round(a, 4), "test_se": round(se, 4)})


def cmd_recipe(lr: float):
    """What a student runs: the probe at 224, then 5 epochs of full fine-tuning at 128, CPU."""
    s, _ = splits()
    p = probe(s, 224)
    print("probe", p)
    t0 = time.perf_counter()
    m, h = T.fit(s["train"], s["val"], size=128, epochs=5, lr=lr, device="cpu")
    t_ft = time.perf_counter() - t0
    a, se = T.accuracy(T.predict(m, s["test"].x, 128, "cpu"), s["test"].y)
    print(f"fine-tune: {t_ft / 60:.1f} min, test {a:.3f} +- {se:.3f}")
    record("recipe_cpu", {"probe_224": p, "finetune_128_5ep": {
        "lr": lr, "minutes": round(t_ft / 60, 2), "history": h,
        "test": round(a, 4), "test_se": round(se, 4)}})


def cmd_slow():
    """One epoch of full fine-tuning at 128, and the probe's feature pass at 224,
    with PyTorch limited to 4 and then 2 CPU threads: a stand-in for a slower laptop."""
    s, _ = splits()
    res = {}
    for n in (8, 4, 2):
        torch.set_num_threads(n)
        _, h = T.fit(s["train"], s["val"], size=128, epochs=1, lr=3e-4, device="cpu",
                     log=lambda *_: None)
        t0 = time.perf_counter()
        for v in s.values():
            T.features(v.x, 224)
        feat = time.perf_counter() - t0
        res[str(n)] = {"epoch_128_seconds": round(h[0]["seconds"], 1),
                       "feature_pass_224_seconds": round(feat, 1)}
        print(n, res[str(n)])
    record("slow_threads", res)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    lr = float(rest[0]) if rest else 3e-4
    fn = globals()[f"cmd_{cmd}"]
    fn(lr) if cmd in ("curve", "recipe") else fn()
