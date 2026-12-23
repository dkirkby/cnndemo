"""The cnndemo command line.

    uv run cnndemo data                  # fetch UC Merced and the ResNet-18 weights (asks first)
    uv run cnndemo train --mode finetune # one run, cached in runs/
    uv run cnndemo experiments           # E-A, E-B, E-C, E-E: every run not yet cached
    uv run cnndemo published             # the published model, trained on CPU, cached in runs/
    uv run cnndemo evaluate              # runs/ -> published/metrics.json and CSVs
    uv run cnndemo export                # -> published/model.onnx, golden.json, manifest.json
    uv run cnndemo verify                # hashes; ONNX against PyTorch and metrics.json
    uv run cnndemo all                   # all of the above, in order
    uv run cnndemo bench                 # how long the in-class recipe takes on this computer
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="cnndemo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="fetch UC Merced and the ResNet-18 weights (asks first)")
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
    sub.add_parser("export", help="the ONNX model, golden probes, class lists, manifest")
    sub.add_parser("samples", help="the demo's bundled images and the original model's answers")
    sub.add_parser("verify", help="check published/ against PyTorch and metrics.json")
    b = sub.add_parser("bench", help="time the in-class recipe on this computer")
    b.add_argument("--yes", action="store_true", help="do not ask before downloading")
    a = sub.add_parser("all", help="data, experiments, published, evaluate, export, samples, verify")
    a.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    from cnndemo import data
    if args.cmd in ("data", "all"):
        data.fetch(getattr(args, "source", "huggingface"), args.yes)
        from cnndemo.model import fetch_weights
        fetch_weights(args.yes)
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
    if args.cmd in ("export", "samples", "verify", "all"):
        from cnndemo import export as E
    if args.cmd in ("export", "all"):
        E.export()
    if args.cmd in ("samples", "all"):
        from cnndemo.samples import write_samples
        write_samples()
    if args.cmd in ("verify", "all"):
        E.verify()
    if args.cmd == "bench":
        from cnndemo.bench import bench
        bench(args.yes)
