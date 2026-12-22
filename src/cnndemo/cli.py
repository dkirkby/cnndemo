"""The cnndemo command line. Stage 0 provides `data`; later stages add the rest."""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="cnndemo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="fetch UC Merced (asks first), hash it, write splits/")
    d.add_argument("--source", choices=["homepage", "huggingface"], default="homepage")
    d.add_argument("--yes", action="store_true", help="do not ask before downloading")
    args = ap.parse_args()

    if args.cmd == "data":
        from cnndemo import data
        data.fetch(args.source, args.yes)
        print(f"{len(data.image_paths())} images in {len(data.CLASSES)} classes")
        parts = data.make_split()
        print("split:", {k: len(v) for k, v in parts.items()}, "-> splits/")
