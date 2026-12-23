"""Stage 3: the images the browser demo bundles, and the original model's answers.

    samples   published/samples/<class>.png: the 21 UC Merced test images that
              are also golden.json's probes, one per class, losslessly
              converted from TIFF; and published/samples.json: each one's
              source, and the unmodified ResNet-18's ImageNet top 5 for it
              (PLAN 5.6), which the page shows as a fixed caption.

Each PNG is checked to decode to exactly the pixels whose SHA-256 golden.json
records, so the page's self-test and the Node test run the probes themselves.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image
from torchvision import models

from cnndemo import data, train as T
from cnndemo.experiments import PUBLISHED, PUBLISHED_SIZE

SAMPLES = PUBLISHED / "samples"
SAMPLES_JSON = PUBLISHED / "samples.json"
CREDIT = ("UC Merced Land Use dataset (Yang & Newsam, ACM SIGSPATIAL 2010), from USGS "
          "National Map orthoimagery. Map services and data available from U.S. Geological "
          "Survey, National Geospatial Program.")


def png_pixels(path) -> torch.Tensor:
    """(1, 3, H, W) uint8, as the page and the Node test decode it."""
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)[None]


def write_samples() -> None:
    from cnndemo.export import GOLDEN, pixel_sha, probe_inputs, write_manifest
    golden = {g["name"]: g for g in json.loads(GOLDEN.read_text())["probes"]}
    whole = [p for p in probe_inputs() if p["recipe"] == "whole"]
    assert [p["name"] for p in whole] == data.CLASSES

    SAMPLES.mkdir(exist_ok=True)
    for p in whole:
        out = SAMPLES / f"{p['name']}.png"
        # No ancillary chunks (gAMA, iCCP, sRGB): browsers then decode the bytes as stored.
        Image.fromarray(p["x"][0].permute(1, 2, 0).numpy(), "RGB").save(out, optimize=True)
        if pixel_sha(png_pixels(out)) != golden[p["name"]]["pixel_sha256"]:
            raise SystemExit(f"{out.name}: decoded pixels differ from golden.json's")

    w = models.ResNet18_Weights.DEFAULT
    original = models.resnet18(weights=w)
    x = torch.cat([p["x"] for p in whole])
    with torch.no_grad():
        prob = T.predict(original, x, PUBLISHED_SIZE, "cpu").softmax(1)
    cats = w.meta["categories"]
    items = []
    for p, pr in zip(whole, prob):
        v, i = pr.topk(5)
        items.append({"name": p["name"], "file": f"samples/{p['name']}.png",
                      "source": p["source"],
                      "original_top5": [[cats[int(k)], round(float(q), 4)] for k, q in zip(i, v)]})
    SAMPLES_JSON.write_text(json.dumps({
        "about": "UC Merced test images bundled with the browser demo (never trained on), and "
                 "the unmodified torchvision ResNet-18's ImageNet top 5 for each, with the "
                 f"published model's preprocessing (whole square resized to {PUBLISHED_SIZE}).",
        "credit": CREDIT, "samples": items}, indent=1) + "\n")
    print(f"{SAMPLES.relative_to(data.ROOT)}/: {len(items)} PNGs, each decoding to its "
          f"golden probe's pixels; {SAMPLES_JSON.relative_to(data.ROOT)}")
    write_manifest()
