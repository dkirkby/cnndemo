"""The cnndemo command line.

    uv run cnndemo data                  # fetch UC Merced (asks first), hash it, write splits/
    uv run cnndemo train --mode finetune # one run, cached in runs/
    uv run cnndemo experiments           # E-A, E-B, E-C, E-E: every run not yet cached
    uv run cnndemo published             # the published model, trained on CPU, cached in runs/
    uv run cnndemo evaluate              # runs/ -> published/metrics.json and CSVs
    uv run cnndemo all                   # all of the above, in order
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="cnndemo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="fetch UC Merced (asks first), hash it, write splits/")
    d.add_argument("--source", choices=["homepage", "huggingface"], default="huggingface")
    d.add_argument("--yes", action="store_true", help="do not ask before downloading")
    t = sub.add_parser("train", help="one training run, cached in runs/")
    t.add_argument("--mode", choices=["scratch", "probe", "finetune"], default="finetune")
    t.add_argument("--size", type=int, default=128)
    t.add_argument("--per-class", type=int, default=60)
    t.add_argument("--no-rotations", action="store_true")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    e = sub.add_parser("experiments", help="run every experiment run not yet cached")
    e.add_argument("--only", default=None, help="comma-separated, e.g. E-A,E-C")
    e.add_argument("--device", default=None)
    sub.add_parser("published", help="train the published model on CPU (cached in runs/)")
    sub.add_parser("evaluate", help="assemble published/metrics.json and the CSVs")
    a = sub.add_parser("all", help="data, experiments, published, evaluate")
    a.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    from cnndemo import data
    if args.cmd in ("data", "all"):
        data.fetch(getattr(args, "source", "huggingface"), args.yes)
        parts = data.make_split()
        print("split:", {k: len(v) for k, v in parts.items()}, "-> splits/")
    if args.cmd in ("train", "experiments", "published", "evaluate", "all"):
        from cnndemo import experiments as X
    if args.cmd == "train":
        r = X.Run(args.mode, args.size, args.per_class, not args.no_rotations, args.seed)
        X.run_cached(r, args.device or X.device_default())
    if args.cmd in ("experiments", "all"):
        only = args.only.split(",") if getattr(args, "only", None) else None
        X.run_experiments(only, getattr(args, "device", None) or X.device_default())
    if args.cmd in ("published", "all"):
        X.train_published()
    if args.cmd in ("evaluate", "all"):
        m = X.evaluate()
        for k in ("scratch", "probe", "finetune"):
            s = m["E-A"][k]
            print(f"E-A {k:9s} {s['mean']:.3f}  sd {s['sd']:.3f}  ({len(s['test'])} seeds)")
        print("-> published/metrics.json")
