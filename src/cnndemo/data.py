"""UC Merced Land Use: fetch, check, decode, hash, and split.

The dataset is never committed. `cnndemo data` fetches the zip (after asking),
checks its SHA-256, unpacks it under data/, and writes the split under
splits/, which IS committed: three text files of relative paths, so every
later stage, and every student, trains and tests on the same images.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SPLITS = ROOT / "splits"
ZIP = DATA / "UCMerced_LandUse.zip"
IMAGES = DATA / "UCMerced_LandUse" / "Images"

# One file, two places. The homepage is the source; the Hugging Face copy is
# torchgeo's, "redistributed without modification", and carries the SHA-256
# below as its LFS object id. The checksum is what makes the two equivalent.
SOURCES = {
    "homepage": "http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip",
    "huggingface": "https://huggingface.co/datasets/torchgeo/ucmerced/resolve/main/UCMerced_LandUse.zip",
}
ZIP_BYTES = 332_468_434
ZIP_SHA256 = "06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb"

CLASSES = [
    "agricultural", "airplane", "baseballdiamond", "beach", "buildings",
    "chaparral", "denseresidential", "forest", "freeway", "golfcourse",
    "harbor", "intersection", "mediumresidential", "mobilehomepark",
    "overpass", "parkinglot", "river", "runway", "sparseresidential",
    "storagetanks", "tenniscourt",
]
SIZE = 256


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(source: str, assume_yes: bool = False) -> Path:
    """Download the zip once, check it, and unpack it. Asks before downloading."""
    if ZIP.exists() and sha256(ZIP) == ZIP_SHA256:
        print(f"{ZIP.relative_to(ROOT)}: present, SHA-256 matches")
    else:
        url = SOURCES[source]
        print(f"Download UCMerced_LandUse.zip, {ZIP_BYTES:,} bytes "
              f"({ZIP_BYTES / 2**20:.0f} MiB), from\n  {url}")
        if not assume_yes and input("Proceed? [y/N] ").strip().lower() != "y":
            raise SystemExit("not downloaded")
        DATA.mkdir(exist_ok=True)
        part = ZIP.with_suffix(".zip.part")
        with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        got = sha256(part)
        if got != ZIP_SHA256:
            part.unlink()
            raise SystemExit(f"SHA-256 mismatch: got {got}")
        part.rename(ZIP)
        print(f"{ZIP.relative_to(ROOT)}: SHA-256 matches")
    if not IMAGES.exists():
        with zipfile.ZipFile(ZIP) as z:
            for name in z.namelist():  # refuse anything that would land outside data/
                target = (DATA / name).resolve()
                if not target.is_relative_to(DATA.resolve()):
                    raise SystemExit(f"unsafe path in zip: {name}")
            z.extractall(DATA)
    return IMAGES


def image_paths() -> list[Path]:
    paths = sorted(IMAGES.glob("*/*.tif"))
    found = sorted({p.parent.name for p in paths})
    if found != sorted(CLASSES) or len(paths) != 2100:
        raise SystemExit(f"expected 2,100 images in 21 classes, found {len(paths)} in {len(found)}")
    return paths


def load(path: Path) -> np.ndarray:
    """uint8 RGB, (H, W, 3), resized to 256 x 256 if it is not already."""
    img = Image.open(path).convert("RGB")
    if img.size != (SIZE, SIZE):
        img = img.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(img)


# --------------------------------------------------------------------------
# Duplicates
# --------------------------------------------------------------------------

def dhash(rgb: np.ndarray, n: int = 8) -> int:
    """Difference hash: 64 bits from a 9 x 8 grey thumbnail's horizontal steps.

    Robust to small changes of brightness, compression and scale; two images
    that are the same scene give hashes a few bits apart. A short
    implementation rather than a dependency (PLAN 4).
    """
    grey = Image.fromarray(rgb).convert("L").resize((n + 1, n), Image.Resampling.LANCZOS)
    a = np.asarray(grey, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


@dataclass
class Record:
    path: str          # relative to IMAGES, e.g. "airplane/airplane00.tif"
    label: str
    native: tuple[int, int]
    pixels_sha: str
    dhash: int


def survey() -> list[Record]:
    out = []
    for p in image_paths():
        with Image.open(p) as im:
            native = im.size
        rgb = load(p)
        # as_posix: the split files and every lookup use "/", on Windows too.
        out.append(Record(p.relative_to(IMAGES).as_posix(), p.parent.name, native,
                          hashlib.sha256(rgb.tobytes()).hexdigest(), dhash(rgb)))
    return out


def near_pairs(records: list[Record], max_bits: int) -> list[tuple[int, int, int]]:
    """Every pair whose difference hashes differ in at most max_bits of 64."""
    h = np.array([r.dhash for r in records], dtype=np.uint64)
    pairs = []
    for i in range(len(h)):
        x = np.bitwise_xor(h[i + 1:], h[i])
        d = np.array([bin(int(v)).count("1") for v in x])
        for j in np.nonzero(d <= max_bits)[0]:
            pairs.append((i, i + 1 + int(j), int(d[j])))
    return pairs


# Measured in Stage 0 (notes/stage0.md): a difference hash within 10 bits
# finds 228 candidate pairs, but most across classes are low-contrast scenes
# with similar hashes and pixel correlations near 0.3. A pixel correlation of
# at least 0.8, on 64 x 64 grey thumbnails, keeps 45 pairs: one exact copy
# (airplane01 = airplane02) and neighbouring tiles of the same beach and the
# same runways. Those are linked and kept on one side of the split.
MAX_BITS, MIN_CORR = 10, 0.8


def thumb(path: str) -> np.ndarray:
    grey = Image.fromarray(load(IMAGES / path)).convert("L").resize((64, 64))
    return np.asarray(grey, dtype=float).ravel()


def similar_pairs(records: list[Record]) -> list[tuple[int, int, float]]:
    out = []
    for i, j, _ in near_pairs(records, MAX_BITS):
        r = float(np.corrcoef(thumb(records[i].path), thumb(records[j].path))[0, 1])
        if r >= MIN_CORR:
            out.append((i, j, r))
    return out


def groups(n: int, pairs: list[tuple[int, int, int]]) -> list[int]:
    """Union-find: a group id per image, so linked images share a side of the split."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, _ in pairs:
        parent[find(i)] = find(j)
    return [find(i) for i in range(n)]


# --------------------------------------------------------------------------
# The split
# --------------------------------------------------------------------------

def split(records: list[Record], group_of: list[int], seed: int = 0,
          fractions=(0.6, 0.2, 0.2)) -> dict[str, list[str]]:
    """Stratified per class, grouped: 60 / 20 / 20 images of each class.

    Whole groups are dealt to train, then val, then test, in a seeded random
    order, so no group straddles two splits. With no duplicates every group
    is one image and this is a plain stratified split.
    """
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for label in CLASSES:
        idx = [i for i, r in enumerate(records) if r.label == label]
        by_group: dict[int, list[int]] = {}
        for i in idx:
            by_group.setdefault(group_of[i], []).append(i)
        order = list(by_group.values())
        rng.shuffle(order)
        targets = [round(f * len(idx)) for f in fractions]
        filled = {k: [] for k in out}
        for g in order:
            name = next((k for k, t in zip(out, targets) if len(filled[k]) + len(g) <= t),
                        min(filled, key=lambda k: len(filled[k]) - targets[list(out).index(k)]))
            filled[name] += g
        for k in out:
            out[k] += sorted(records[i].path for i in filled[k])
    return out


def write_split(parts: dict[str, list[str]], linked: list[list[str]]) -> None:
    SPLITS.mkdir(exist_ok=True)
    for name, paths in parts.items():
        (SPLITS / f"{name}.txt").write_text("\n".join(paths) + "\n", newline="\n")
    (SPLITS / "linked.txt").write_text(
        "# Groups kept on one side of the split (data.similar_pairs), one per line\n"
        + "".join(" ".join(g) + "\n" for g in linked), newline="\n")


def make_split(seed: int = 0) -> dict[str, list[str]]:
    records = survey()
    pairs = similar_pairs(records)
    group_of = groups(len(records), [(i, j, 0) for i, j, _ in pairs])
    members: dict[int, list[str]] = {}
    for i, g in enumerate(group_of):
        members.setdefault(g, []).append(records[i].path)
    linked = sorted(sorted(m) for m in members.values() if len(m) > 1)
    parts = split(records, group_of, seed)
    where = {p: k for k, ps in parts.items() for p in ps}
    for g in linked:
        assert len({where[p] for p in g}) == 1, g
    for label in CLASSES:
        counts = [sum(p.startswith(label + "/") for p in parts[k]) for k in parts]
        assert counts == [60, 20, 20], (label, counts)
    write_split(parts, linked)
    return parts


def read_split(name: str) -> list[str]:
    return (SPLITS / f"{name}.txt").read_text().split()
