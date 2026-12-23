"""Stage 2: the ONNX model, its golden probes, and the checks (PLAN 5.1, 5.4, 5.5).

    export   runs/published.pt -> published/model.onnx, golden.json, the class
             lists, and manifest.json (bytes and SHA-256 of every published file)
    verify   the manifest's hashes; ONNX against the golden probes and against
             PyTorch; ONNX's confusion matrix on the whole test split against
             metrics.json's

The graph takes uint8 RGB pixels, (N, 3, H, W) with N, H and W dynamic, and
does the preprocessing itself: float, resize to S x S (bilinear, antialiased,
the whole square, no crop), ImageNet normalization. The page hands over
pixels; agreement with PyTorch is then a property of this file alone.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from cnndemo import data, train as T
from cnndemo.experiments import PUBLISHED, PUBLISHED_SIZE, RUNS, splits
from cnndemo.model import TwoHead

MODEL = PUBLISHED / "model.onnx"
GOLDEN = PUBLISHED / "golden.json"
MANIFEST = PUBLISHED / "manifest.json"
LANDUSE_CLASSES = PUBLISHED / "landuse_classes.json"
IMAGENET_CLASSES = PUBLISHED / "imagenet_classes.json"
OPSET = 18
TOLERANCE = 1e-4          # PLAN 5.5: largest absolute difference in any logit
MAX_SIDE = 1024           # the dynamic H and W are bounded at export: 16 to 1024


class Exported(nn.Module):
    """uint8 pixels -> (landuse logits, imagenet logits): the preprocessing in the graph."""

    def __init__(self, model: TwoHead, size: int):
        super().__init__()
        self.model, self.size = model, size
        self.register_buffer("mean", T.MEAN.clone())
        self.register_buffer("std", T.STD.clone())

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = pixels.float() / 255
        # Always resized, even at S x S, where this is the identity: no shape branch in the graph.
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True,
                          align_corners=False)
        return self.model((x - self.mean) / self.std)


def published_model() -> Exported:
    ckpt = RUNS / "published.pt"
    if not ckpt.exists():
        raise SystemExit(f"{ckpt.relative_to(data.ROOT)} missing: run `cnndemo published`")
    m = TwoHead(pretrained=False)
    m.load_state_dict(torch.load(ckpt, weights_only=True))
    return Exported(m, PUBLISHED_SIZE).eval()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel_sha(x: torch.Tensor) -> str:
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


# --------------------------------------------------------------------------
# Golden probes
# --------------------------------------------------------------------------

def probe_inputs() -> list[dict]:
    """One test image per class, the first of each in the split's order, plus two
    shape probes cut from the first, so the dynamic H and W are exercised.

    Each input is defined by a source image and a recipe that needs only array
    slicing, so any language can rebuild it exactly; `pixel_sha256` checks that.
    """
    test = splits()["test"]
    probes = []
    for c, name in enumerate(data.CLASSES):
        i = int(torch.nonzero(test.y == c)[0])
        probes.append({"name": name, "source": test.paths[i], "recipe": "whole",
                       "x": test.x[i:i + 1]})
    first = probes[0]
    probes.append({"name": f"{first['name']}-crop", "source": first["source"],
                   "recipe": "rows 0:256, columns 0:200", "x": first["x"][:, :, :, :200]})
    probes.append({"name": f"{first['name']}-half", "source": first["source"],
                   "recipe": "every second row and column, from 0", "x": first["x"][:, :, ::2, ::2]})
    for p in probes:
        p["x"] = p["x"].contiguous()
    return probes


def rounded(v: torch.Tensor) -> list[float]:
    return [float(f"{a:.7g}") for a in v.tolist()]


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------

def to_onnx(model: Exported, path: Path) -> None:
    """One ONNX file with the published interface: uint8 pixels (N, 3, H, W) ->
    landuse, imagenet. Used for the published model, and by the notebook for a
    student's own (Stage 4), which the demo page then loads. Exported on the
    CPU, wherever the model was trained."""
    model = model.cpu().eval()
    example = torch.zeros(2, 3, 256, 256, dtype=torch.uint8)
    dims = {0: torch.export.Dim("N", min=1, max=1024),
            2: torch.export.Dim("H", min=16, max=MAX_SIDE),
            3: torch.export.Dim("W", min=16, max=MAX_SIDE)}
    torch.onnx.export(model, (example,), path, dynamo=True, external_data=False,
                      opset_version=OPSET, input_names=["pixels"],
                      output_names=["landuse", "imagenet"], dynamic_shapes={"pixels": dims},
                      verbose=False)
    strip_metadata(path)


def export() -> None:
    model = published_model()
    PUBLISHED.mkdir(exist_ok=True)
    to_onnx(model, MODEL)
    print(f"{MODEL.relative_to(data.ROOT)}: {MODEL.stat().st_size:,} bytes")

    cats = models.ResNet18_Weights.DEFAULT.meta["categories"]
    LANDUSE_CLASSES.write_text(json.dumps(data.CLASSES, indent=1) + "\n")
    IMAGENET_CLASSES.write_text(json.dumps(cats, indent=1) + "\n")

    probes = []
    with torch.no_grad():
        for p in probe_inputs():
            land, inet = (o[0] for o in model(p["x"]))
            probes.append({
                "name": p["name"], "source": p["source"], "recipe": p["recipe"],
                "shape": list(p["x"].shape), "pixel_sha256": pixel_sha(p["x"]),
                "landuse_top1": data.CLASSES[int(land.argmax())],
                "imagenet_top1": cats[int(inet.argmax())],
                "landuse": rounded(land), "imagenet": rounded(inet),
            })
    GOLDEN.write_text(json.dumps({
        "about": "PyTorch logits of the published model for fixed inputs (PLAN 5.5). "
                 "Pixels are uint8 RGB, (N, 3, H, W); sources are in the UC Merced test split, "
                 "decoded as cnndemo.data.load does.",
        "tolerance": TOLERANCE, "probes": probes}, indent=1) + "\n")
    print(f"{GOLDEN.relative_to(data.ROOT)}: {len(probes)} probes")
    record_onnx_hash()
    write_manifest()


def record_onnx_hash() -> None:
    """PLAN Stage 5: the committed model's SHA-256, in metrics.json beside its checkpoint's."""
    path = PUBLISHED / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["published"]["onnx_sha256"] = sha(MODEL)
    path.write_text(json.dumps(metrics, indent=1) + "\n")
    print(f"{path.relative_to(data.ROOT)}: onnx_sha256 recorded")


def strip_metadata(path: Path) -> None:
    """Remove the exporter's debugging metadata: stack traces with absolute paths,
    FX node names and the like. Inference never reads it, and it would make the
    file depend on where the repo is checked out (and publish that path)."""
    import onnx
    g = onnx.load(str(path))
    graphs = [g.graph] + [f for f in g.functions]
    for gr in graphs:
        del gr.metadata_props[:]
        for n in gr.node:
            del n.metadata_props[:]
            n.doc_string = ""
    del g.metadata_props[:]
    g.doc_string = ""
    onnx.save(g, str(path))


# Long enough not to turn up by chance in 47 MB of weights; a 3-byte C:\ marker does, about 3 times.
PATH_MARKERS = (b"/Users/", b"/home/", b"/private/", b"\\Users\\", b'.py", line')


def published_files() -> list[Path]:
    """Every published file but the manifest, samples/ included."""
    return sorted(p for p in PUBLISHED.rglob("*") if p.is_file() and p != MANIFEST
                  and not p.name.startswith("."))


def rel(p: Path) -> str:
    return p.relative_to(PUBLISHED).as_posix()


def write_manifest() -> None:
    files = published_files()
    MANIFEST.write_text(json.dumps({
        "model": {"input": "pixels: uint8 (N, 3, H, W), RGB, H and W from 16 to "
                           f"{MAX_SIDE}", "outputs": {"landuse": "(N, 21) logits",
                                                     "imagenet": "(N, 1000) logits"},
                  "size": PUBLISHED_SIZE, "opset": OPSET, "torch": torch.__version__,
                  "checkpoint_sha256": sha(RUNS / "published.pt")},
        "files": {rel(p): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in files},
    }, indent=1) + "\n")
    print(f"{MANIFEST.relative_to(data.ROOT)}: {len(files)} files")


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------

def session(path: Path = MODEL, threads: int = 0):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def check_probes(run, golden: dict) -> list[str]:
    """`run(pixels) -> (landuse, imagenet)` against golden.json; returns the failures."""
    bad = []
    tol = golden["tolerance"]
    by_name = {p["name"]: p for p in probe_inputs()}
    for g in golden["probes"]:
        x = by_name[g["name"]]["x"]
        if pixel_sha(x) != g["pixel_sha256"]:
            bad.append(f"{g['name']}: input pixels differ from golden.json's")
            continue
        land, inet = (np.asarray(o)[0] for o in run(x))
        d = max(np.abs(land - g["landuse"]).max(), np.abs(inet - g["imagenet"]).max())
        if d > tol:
            bad.append(f"{g['name']}: max |difference| {d:.2e} > {tol:g}")
        if (land.argmax() != np.argmax(g["landuse"]) or inet.argmax() != np.argmax(g["imagenet"])):
            bad.append(f"{g['name']}: top-1 differs")
    return bad


def verify() -> None:
    failures: list[str] = []
    ok = lambda msg: print(f"  ok    {msg}")

    def fail(msg: str) -> None:
        failures.append(msg)
        print(f"  FAIL  {msg}")

    print("manifest")
    man = json.loads(MANIFEST.read_text())
    listed = set(man["files"])
    present = {rel(p) for p in published_files()}
    for name in sorted(listed | present):
        f = man["files"].get(name)
        if name not in present:
            fail(f"{name}: listed, missing")
        elif f is None:
            fail(f"{name}: present, not listed")
        elif sha(PUBLISHED / name) != f["sha256"]:
            fail(f"{name}: SHA-256 differs from the manifest")
        else:
            ok(f"{name}: SHA-256 matches")
    metrics = json.loads((PUBLISHED / "metrics.json").read_text())
    if metrics["published"]["checkpoint_sha256"] != man["model"]["checkpoint_sha256"]:
        fail("metrics.json and manifest.json name different checkpoints")
    else:
        ok("metrics.json and the ONNX model come from the same checkpoint")
    if metrics["published"].get("onnx_sha256") != sha(MODEL):
        fail("metrics.json's onnx_sha256 is missing or differs from model.onnx's")
    else:
        ok("metrics.json records model.onnx's SHA-256")

    print("the demo's bundled images")
    from cnndemo.samples import SAMPLES, png_pixels
    golden = {g["name"]: g for g in json.loads(GOLDEN.read_text())["probes"]}
    pngs = sorted(SAMPLES.glob("*.png"))
    bad = [p.name for p in pngs if pixel_sha(png_pixels(p)) != golden[p.stem]["pixel_sha256"]]
    if len(pngs) != len(data.CLASSES) or bad:
        fail(f"samples/: {len(pngs)} PNGs; decoded pixels differ from golden.json's for {bad}")
    else:
        ok(f"samples/: {len(pngs)} PNGs, each decoding to its golden probe's pixels")

    print("the ONNX graph")
    import onnx
    g = onnx.load(str(MODEL))
    onnx.checker.check_model(g)
    inp = g.graph.input[0].type.tensor_type
    dims = [d.dim_param or d.dim_value for d in inp.shape.dim]
    outs = [o.name for o in g.graph.output]
    if (g.graph.input[0].name, inp.elem_type, dims, outs) != (
            "pixels", onnx.TensorProto.UINT8, ["N", 3, "H", "W"], ["landuse", "imagenet"]):
        fail(f"interface: {g.graph.input[0].name} {inp.elem_type} {dims} -> {outs}")
    else:
        ok("passes onnx.checker; pixels uint8 (N, 3, H, W) -> landuse, imagenet")
    leftover = sum(len(n.metadata_props) for n in g.graph.node) + len(g.graph.metadata_props)
    raw = MODEL.read_bytes()
    found = [m.decode() for m in PATH_MARKERS if m in raw]
    if leftover or found:
        fail(f"debugging metadata left in the file: {leftover} entries, path markers {found}")
    else:
        ok("no debugging metadata, and no file paths, in the file")

    print("golden probes")
    golden = json.loads(GOLDEN.read_text())
    s = session()
    onnx_run = lambda x: s.run(None, {"pixels": x.numpy()})
    bad = check_probes(onnx_run, golden)
    for b in bad:
        fail(f"ONNX: {b}")
    if not bad:
        ok(f"ONNX matches all {len(golden['probes'])} probes within {golden['tolerance']:g}, "
           "same top-1, both outputs")
    if (RUNS / "published.pt").exists():
        model = published_model()
        with torch.no_grad():
            bad = check_probes(lambda x: [o.numpy() for o in model(x)], golden)
        for b in bad:
            fail(f"PyTorch: {b}")
        if not bad:
            ok("PyTorch, from runs/published.pt, matches them too")
    else:
        print("  skip  PyTorch: runs/published.pt not present")

    print("the whole test split")
    test = splits()["test"]
    land, inet = [], []
    for i in range(0, len(test.y), 32):
        a, b = onnx_run(test.x[i:i + 32])
        land.append(a)
        inet.append(b)
    land, inet = np.concatenate(land), np.concatenate(inet)
    conf = T.confusion(torch.from_numpy(land), test.y)
    acc = float((land.argmax(1) == test.y.numpy()).mean())
    if conf != metrics["E-D"]["confusion"]:
        fail("ONNX's confusion matrix differs from metrics.json's")
    else:
        ok(f"ONNX's confusion matrix equals metrics.json's: accuracy {acc:.4f} "
           f"= {metrics['published']['test']:.4f}")
    pub = RUNS / "published.json"
    if pub.exists():
        p = json.loads(pub.read_text())
        n_l = int((land.argmax(1) != np.array(p["pred"])).sum())
        n_i = int((inet.argmax(1) != np.array(p["imagenet_top1"])).sum())
        (fail if n_l or n_i else ok)(f"per image, top-1 differs from PyTorch's on {n_l} "
                                     f"(land use) and {n_i} (ImageNet) of {len(test.y)}")

    if failures:
        raise SystemExit(f"verify: {len(failures)} failures")
    print("verify: all checks pass")


if __name__ == "__main__":
    sys.exit(verify())
