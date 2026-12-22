"""Experiments E-A to E-E (PLAN 3), the published model, and metrics.json.

Every training run is cached in runs/<name>.json, so an interrupted
`cnndemo experiments` resumes where it stopped. `evaluate` assembles the
cached runs into published/metrics.json and one CSV per experiment; nothing
in published/ is typed by hand.

    E-A  How much does pretraining give?    scratch / probe / finetune, 3 seeds
    E-B  When does it matter most?           5, 15, 60 images per class
    E-C  Does input size matter?             S = 128 against 224
    E-D  Which classes get confused?         the published model's confusion matrix
    E-E  Does rotation augmentation help?    8 symmetries against flips only

Experiments run at S = 128 except E-C, on the Apple GPU when there is one;
`mps` training is not bit-reproducible, so each is quoted as a mean and a
spread over 3 seeds. The published model is trained on CPU (PLAN 5.3).
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import sklearn
import torch
import torchvision
from torchvision import models

from cnndemo import data, train as T
from cnndemo.model import TwoHead

ROOT = data.ROOT
RUNS = ROOT / "runs"
PUBLISHED = ROOT / "published"
SEEDS = (0, 1, 2)
SIZE = 128
PUBLISHED_SIZE = 224   # chosen from E-C: notes/stage1.md, section 4
PUBLISHED_SEED = 0


@dataclass(frozen=True)
class Run:
    mode: str                 # scratch | probe | finetune
    size: int = SIZE
    per_class: int = 60
    rotations: bool = True
    seed: int = 0

    @property
    def name(self) -> str:
        return (f"{self.mode}-s{self.size}-n{self.per_class}-"
                f"{'rot' if self.rotations else 'flip'}-seed{self.seed}")


def experiment_runs() -> dict[str, list[Run]]:
    modes = ("scratch", "probe", "finetune")
    ea = [Run(m, seed=s) for m in modes for s in SEEDS]
    eb = [Run(m, per_class=n, seed=s) for n in (5, 15) for m in modes for s in SEEDS]
    ec = [Run(m, size=224, seed=s) for m in ("probe", "finetune") for s in SEEDS]
    ee = [Run(m, rotations=False, seed=s) for m in ("scratch", "finetune") for s in SEEDS]
    return {"E-A": ea, "E-B": eb + ea, "E-C": ec + [r for r in ea if r.mode != "scratch"],
            "E-E": ee + [r for r in ea if r.mode != "probe"]}


def device_default() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


_splits: dict[str, T.Split] = {}


def splits() -> dict[str, T.Split]:
    if not _splits:
        _splits.update({k: T.load_split(k) for k in ("train", "val", "test")})
    return _splits


def train_run(run: Run, device: str, log=print) -> tuple[TwoHead, dict]:
    s = splits()
    tr = T.per_class(s["train"], run.per_class, run.seed)
    if run.mode == "probe":
        m, hist = T.probe(tr, s["val"], size=run.size, device=device, seed=run.seed, log=log)
    else:
        m, hist = T.fit(tr, s["val"], size=run.size, mode=run.mode, device=device,
                        seed=run.seed, rotations=run.rotations, log=log)
    landuse, imagenet = T.predict_both(m, s["test"].x, run.size, device)
    m.to("cpu")
    acc, se = T.accuracy(landuse, s["test"].y)
    result = asdict(run) | {
        "name": run.name, "device": device, "train_images": len(tr.y),
        "test": acc, "test_se": se, "history": hist,
        "train_seconds": hist[-1]["elapsed"],   # every epoch, not only the logged ones
        "pred": landuse.argmax(1).tolist(), "imagenet_top1": imagenet.argmax(1).tolist(),
    }
    return m, result


def run_cached(run: Run, device: str, log=print) -> dict:
    path = RUNS / f"{run.name}.json"
    if path.exists():
        return json.loads(path.read_text())
    log(f"{run.name} on {device}")
    _, result = train_run(run, device, log)
    RUNS.mkdir(exist_ok=True)
    path.write_text(json.dumps(result) + "\n")
    log(f"  test {result['test']:.3f} +- {result['test_se']:.3f}")
    return result


def run_experiments(only: list[str] | None, device: str) -> None:
    todo = []
    for name, runs in experiment_runs().items():
        if not only or name in only:
            todo += [r for r in runs if r not in todo]
    cached = [r for r in todo if (RUNS / f"{r.name}.json").exists()]
    if cached:
        print(f"{len(cached)} of {len(todo)} runs cached in runs/")
    todo = [r for r in todo if r not in cached]
    for i, r in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] ", end="")
        run_cached(r, device)


# --------------------------------------------------------------------------
# The published model
# --------------------------------------------------------------------------

def published_run() -> Run:
    return Run("finetune", size=PUBLISHED_SIZE, seed=PUBLISHED_SEED)


def train_published() -> None:
    """The published model: full fine-tune on CPU, so the run is the record."""
    run = published_run()
    if (RUNS / "published.pt").exists() and (RUNS / "published.json").exists():
        print("published: cached in runs/ (delete published.pt to retrain)")
        return
    torch.use_deterministic_algorithms(True)
    m, result = train_run(run, "cpu")
    RUNS.mkdir(exist_ok=True)
    torch.save(m.state_dict(), RUNS / "published.pt")
    (RUNS / "published.json").write_text(json.dumps(result) + "\n")
    print(f"published: test {result['test']:.3f} +- {result['test_se']:.3f}")


# --------------------------------------------------------------------------
# metrics.json and the CSVs
# --------------------------------------------------------------------------

def summary(results: list[dict]) -> dict:
    accs = [r["test"] for r in results]
    n = len(splits()["test"].y)
    mean = statistics.fmean(accs)
    return {"seeds": [r["seed"] for r in results], "test": accs, "mean": mean,
            "sd": statistics.stdev(accs) if len(accs) > 1 else 0.0,
            "se_binomial": (mean * (1 - mean) / n) ** 0.5,
            "train_images": results[0]["train_images"]}


def paired(a: list[dict], b: list[dict]) -> dict:
    """A minus B on the same test images, seed by seed.

    The seeds share one test set, so their spread misses the test set's own
    sampling error. `se` is that error for the 3-seed mean difference: the
    standard error of the per-image difference in correctness, averaged over
    seeds.
    """
    y = splits()["test"].y.tolist()
    ok = lambda r: [float(p == t) for p, t in zip(r["pred"], y)]
    a, b = sorted(a, key=lambda r: r["seed"]), sorted(b, key=lambda r: r["seed"])
    assert [r["seed"] for r in a] == [r["seed"] for r in b]
    oa, ob = [ok(r) for r in a], [ok(r) for r in b]
    d = [statistics.fmean(x[i] for x in oa) - statistics.fmean(x[i] for x in ob)
         for i in range(len(y))]
    return {"per_seed": [statistics.fmean(x) - statistics.fmean(z) for x, z in zip(oa, ob)],
            "mean": statistics.fmean(d), "se": statistics.stdev(d) / len(d) ** 0.5}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_answers() -> tuple[list[int], dict]:
    """The unmodified ResNet-18 on the test images: its ImageNet top-1, per image and per class."""
    w = models.ResNet18_Weights.DEFAULT
    m = models.resnet18(weights=w)
    test = splits()["test"]
    top = T.predict(m, test.x, PUBLISHED_SIZE, "cpu").argmax(1)
    cats = w.meta["categories"]
    per_class = {}
    for c, name in enumerate(data.CLASSES):
        counts: dict[str, int] = {}
        for i in top[test.y == c].tolist():
            counts[cats[i]] = counts.get(cats[i], 0) + 1
        per_class[name] = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
    return top.tolist(), per_class


def evaluate() -> dict:
    load = lambda r: json.loads((RUNS / f"{r.name}.json").read_text())
    exps = experiment_runs()
    missing = [r.name for rs in exps.values() for r in rs if not (RUNS / f"{r.name}.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} runs missing, e.g. {missing[0]}: run `cnndemo experiments`")
    group = lambda runs, **kw: [load(r) for r in runs
                                if all(getattr(r, k) == v for k, v in kw.items())]
    metrics: dict = {
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "sklearn": sklearn.__version__, "python": platform.python_version(),
                     "machine": platform.machine()},
        "split_sha256": {k: file_sha(data.SPLITS / f"{k}.txt") for k in ("train", "val", "test")},
        "settings": {"lr": T.LR, "batch": T.BATCH, "reference_steps": T.REFERENCE_STEPS,
                     "experiment_size": SIZE, "seeds": list(SEEDS)},
        "classes": data.CLASSES,
    }
    PUBLISHED.mkdir(exist_ok=True)
    rows = {}
    ea = exps["E-A"]
    metrics["E-A"] = {m: summary(group(ea, mode=m)) for m in ("scratch", "probe", "finetune")}
    metrics["E-B"] = {m: {str(n): summary(group(exps["E-B"], mode=m, per_class=n))
                          for n in (5, 15, 60)} for m in ("scratch", "probe", "finetune")}
    metrics["E-C"] = {m: {str(s): summary(group(exps["E-C"], mode=m, size=s)) for s in (128, 224)}
                      for m in ("probe", "finetune")}
    metrics["E-E"] = {m: {k: summary(group(exps["E-E"], mode=m, rotations=v))
                          for k, v in (("rotations", True), ("flips_only", False))}
                      for m in ("scratch", "finetune")}
    metrics["paired"] = {
        "E-A finetune - probe": paired(group(ea, mode="finetune"), group(ea, mode="probe")),
        "E-A probe - scratch": paired(group(ea, mode="probe"), group(ea, mode="scratch")),
        **{f"E-C {m} 224 - 128": paired(group(exps["E-C"], mode=m, size=224),
                                        group(exps["E-C"], mode=m, size=128))
           for m in ("probe", "finetune")},
        **{f"E-E {m} rotations - flips": paired(group(exps["E-E"], mode=m, rotations=True),
                                                group(exps["E-E"], mode=m, rotations=False))
           for m in ("scratch", "finetune")},
    }
    for name, runs in exps.items():
        rows[name] = [{k: load(r)[k] for k in ("mode", "size", "per_class", "rotations", "seed",
                                               "train_images", "test", "test_se", "device",
                                               "train_seconds")} for r in runs]

    pub = RUNS / "published.json"
    if pub.exists():
        p = json.loads(pub.read_text())
        test = splits()["test"]
        pred = torch.tensor(p["pred"])
        conf = T.confusion(torch.nn.functional.one_hot(pred, len(data.CLASSES)).float(), test.y)
        orig_top, orig_per_class = original_answers()
        agree = sum(a == b for a, b in zip(orig_top, p["imagenet_top1"])) / len(orig_top)
        metrics["published"] = {
            "run": p["name"], "device": p["device"], "test": p["test"], "test_se": p["test_se"],
            "per_class": {c: conf[i][i] / sum(conf[i]) for i, c in enumerate(data.CLASSES)},
            "imagenet_agreement_on_test": agree,
            "checkpoint_sha256": file_sha(RUNS / "published.pt"),
        }
        metrics["E-D"] = {"confusion": conf}
        metrics["original_imagenet_on_test"] = orig_per_class
        rows["E-D"] = [{"true": data.CLASSES[i], **{data.CLASSES[j]: conf[i][j]
                        for j in range(len(data.CLASSES))}} for i in range(len(data.CLASSES))]

    (PUBLISHED / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    for name, rs in rows.items():
        with (PUBLISHED / f"{name.lower().replace('-', '_')}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    return metrics
