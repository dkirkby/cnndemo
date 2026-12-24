"""`cnndemo bench`: how long the in-class recipe takes on this computer.

    1. the recipe as a student would run it, on the GPU if there is one
       (Apple `mps` or NVIDIA `cuda`): the linear probe at 224, then five
       epochs of full fine-tuning at 128, with the test accuracy of each;
    2. the same on the CPU alone, for laptops without a usable GPU: the probe,
       and one epoch of fine-tuning (five take five times as long);
    3. onnxruntime's time per image at 224, on one thread and on all, which
       bounds the browser demo's speed from below.

Writes notes/bench/<computer model>-<date>.json; the computer's name is not
recorded. Needs `cnndemo data` first. About 2 minutes on an M1 Max.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch

from cnndemo import data, train as T
from cnndemo.model import TwoHead, fetch_weights, weights_path

OUT = data.ROOT / "notes" / "bench"
RECIPE_EPOCHS = 5


def sysctl(key: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def machine() -> dict:
    m = {"system": platform.system(), "release": platform.release(),
         "machine": platform.machine(), "python": platform.python_version(),
         "torch": torch.__version__, "cpus": os.cpu_count(),
         "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
    if platform.system() == "Darwin":
        mem = sysctl("hw.memsize")
        m |= {"macos": platform.mac_ver()[0], "model": sysctl("hw.model"),
              "chip": sysctl("machdep.cpu.brand_string"),
              "memory_gb": round(int(mem) / 2**30) if mem else None,
              "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
              "efficiency_cores": sysctl("hw.perflevel1.physicalcpu")}
    if m["cuda"]:
        m["gpu"] = torch.cuda.get_device_name(0)
    return m


def accelerator() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


def timed_probe(s: dict, device: str, log) -> dict:
    t0 = time.perf_counter()
    m, hist = T.probe(s["train"], s["val"], size=224, device=device, log=log)
    acc, se = T.accuracy(T.predict(m, s["test"].x, 224, device), s["test"].y)
    return {"device": device, "size": 224, "seconds": round(time.perf_counter() - t0, 1),
            "feature_seconds_train_val": round(hist[0]["feature_seconds"], 1),
            "C": hist[0]["C"], "test": round(acc, 4), "test_se": round(se, 4)}


def timed_finetune(s: dict, device: str, epochs: int, log) -> dict:
    t0 = time.perf_counter()
    m, hist = T.fit(s["train"], s["val"], size=128, epochs=epochs, mode="finetune",
                    device=device, evals=epochs, log=log)
    acc, se = T.accuracy(T.predict(m, s["test"].x, 128, device), s["test"].y)
    secs = [h["seconds"] for h in hist]
    return {"device": device, "size": 128, "epochs": epochs,
            "seconds": round(time.perf_counter() - t0, 1),
            "training_seconds": round(hist[-1]["elapsed"], 1),
            "epoch_seconds": [round(x, 1) for x in secs],
            "test": round(acc, 4), "test_se": round(se, 4)}


def timed_onnx(log) -> dict:
    from cnndemo import export as E
    x = torch.zeros(1, 3, 256, 256, dtype=torch.uint8)
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.onnx"
        model = E.Exported(TwoHead(pretrained=False), 224).eval()   # speed does not depend on weights
        torch.onnx.export(model, (x,), path, dynamo=True, external_data=False,
                          opset_version=E.OPSET, input_names=["pixels"],
                          output_names=["landuse", "imagenet"], verbose=False)
        for threads in (1, 0):
            sess = E.session(path, threads)
            for _ in range(3):
                sess.run(None, {"pixels": x.numpy()})
            ts = []
            for _ in range(20):
                t0 = time.perf_counter()
                sess.run(None, {"pixels": x.numpy()})
                ts.append(time.perf_counter() - t0)
            key = "one_thread_ms" if threads == 1 else "all_threads_ms"
            res[key] = round(1000 * statistics.median(ts), 1)
            log(f"  onnxruntime, {'one thread' if threads == 1 else 'all threads'}: "
                f"{res[key]} ms per image")
    return res


def bench(assume_yes: bool = False) -> Path:
    if not data.IMAGES.exists():
        raise SystemExit("the data is missing: run `uv run cnndemo data` first")
    if not weights_path().exists():
        fetch_weights(assume_yes)
    log = print
    m = machine()
    print("computer:", ", ".join(f"{k} {v}" for k, v in m.items() if v not in (None, False)))
    started = time.perf_counter()
    result: dict = {"machine": m, "date": datetime.now().isoformat(timespec="minutes")}

    t0 = time.perf_counter()
    s = {k: T.load_split(k) for k in ("train", "val", "test")}
    result["load_seconds"] = round(time.perf_counter() - t0, 1)
    print(f"loaded 2,100 images in {result['load_seconds']} s")

    acc = accelerator()
    if acc:
        print(f"\n1. the recipe on the GPU ({acc}): linear probe at 224 ...")
        result["gpu_probe"] = timed_probe(s, acc, log)
        print(f"   ... then {RECIPE_EPOCHS} epochs of full fine-tuning at 128")
        result["gpu_finetune"] = timed_finetune(s, acc, RECIPE_EPOCHS, log)
    else:
        print("\n1. no usable GPU: skipped")
    print("\n2. on the CPU alone: linear probe at 224 ...")
    result["cpu_probe"] = timed_probe(s, "cpu", log)
    print("   ... and one epoch of full fine-tuning at 128")
    result["cpu_finetune_one_epoch"] = timed_finetune(s, "cpu", 1, log)
    print("\n3. onnxruntime at 224, one image at a time")
    result["onnx"] = timed_onnx(log)
    result["total_seconds"] = round(time.perf_counter() - started, 1)

    OUT.mkdir(parents=True, exist_ok=True)
    name = (m.get("model") or m["machine"]).replace(",", "_").replace(" ", "_")
    path = OUT / f"{name}-{datetime.now():%Y%m%d-%H%M}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")

    print("\nsummary")
    if acc:
        g, f = result["gpu_probe"], result["gpu_finetune"]
        print(f"  on the GPU: probe {g['seconds']:.0f} s (test {g['test']:.1%}), "
              f"{RECIPE_EPOCHS} epochs {f['seconds'] / 60:.1f} min (test {f['test']:.1%}); "
              f"epochs took {', '.join(f'{x:.0f}' for x in f['epoch_seconds'])} s")
    c, e = result["cpu_probe"], result["cpu_finetune_one_epoch"]
    print(f"  on the CPU: probe {c['seconds']:.0f} s, one epoch {e['training_seconds']:.0f} s, "
          f"so {RECIPE_EPOCHS} epochs about {RECIPE_EPOCHS * e['training_seconds'] / 60:.1f} min")
    print(f"  onnxruntime: {result['onnx']['one_thread_ms']} ms per image on one thread")
    print(f"  in all {result['total_seconds'] / 60:.1f} min -> {path.relative_to(data.ROOT)}")
    return path
