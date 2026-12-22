"""Stage 2's measurements, recorded into notes/stage2.json.

    uv run python notes/stage2.py latency     # onnxruntime CPU time per image, S = 224 and 128
    uv run python notes/stage2.py precision   # ONNX against PyTorch, the whole test split

Needs `cnndemo export` first. The numbers in notes/stage2.md come from this
file's JSON, not from memory.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from cnndemo import export as E
from cnndemo.experiments import splits

OUT = Path(__file__).with_name("stage2.json")


def record(key: str, value) -> None:
    store = json.loads(OUT.read_text()) if OUT.exists() else {}
    store[key] = value
    store["_env"] = {"onnxruntime": ort.__version__, "torch": torch.__version__,
                     "python": platform.python_version(), "machine": platform.machine(),
                     "cpus": os.cpu_count()}
    OUT.write_text(json.dumps(store, indent=1) + "\n")


def time_session(path: Path, threads: int, x: np.ndarray, reps: int = 30) -> dict:
    t0 = time.perf_counter()
    s = E.session(path, threads)
    load = time.perf_counter() - t0
    for _ in range(3):
        s.run(None, {"pixels": x})
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        s.run(None, {"pixels": x})
        ts.append(time.perf_counter() - t0)
    return {"load_s": round(load, 3), "median_ms": round(1000 * statistics.median(ts), 1),
            "min_ms": round(1000 * min(ts), 1)}


def cmd_latency() -> None:
    """One 256 x 256 image at a time, as the page sends it. Threads 0 = onnxruntime's default."""
    x = splits()["test"].x[:1].numpy()
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        m128 = Path(tmp) / "model128.onnx"
        model = E.published_model()
        model.size = 128   # the same weights, resized to 128 in the graph: timing only
        torch.onnx.export(model, (torch.zeros(1, 3, 256, 256, dtype=torch.uint8),), m128,
                          dynamo=True, external_data=False, opset_version=E.OPSET,
                          input_names=["pixels"], output_names=["landuse", "imagenet"],
                          verbose=False)
        for size, path in ((224, E.MODEL), (128, m128)):
            for threads in (1, 2, 4, 0):
                r = time_session(path, threads, x)
                res[f"S{size}_threads{threads}"] = r
                print(size, threads, r)
    record("latency_cpu", res)


def cmd_precision() -> None:
    test = splits()["test"]
    s = E.session()
    model = E.published_model()
    dl = di = 0.0
    for i in range(0, len(test.y), 32):
        x = test.x[i:i + 32]
        a, b = s.run(None, {"pixels": x.numpy()})
        with torch.no_grad():
            la, ib = (o.numpy() for o in model(x))
        dl, di = max(dl, float(np.abs(a - la).max())), max(di, float(np.abs(b - ib).max()))
    res = {"test_images": len(test.y), "max_abs_diff_landuse": dl, "max_abs_diff_imagenet": di,
           "tolerance": E.TOLERANCE, "model_bytes": E.MODEL.stat().st_size}
    print(res)
    record("precision", res)


if __name__ == "__main__":
    globals()[f"cmd_{sys.argv[1]}"]()
