"""The split is the contract every stage relies on: check it without the data."""

from cnndemo import data


def read(name):
    return data.read_split(name)


def test_split_sizes_per_class():
    for label in data.CLASSES:
        counts = [sum(p.split("/")[0] == label for p in read(k)) for k in ("train", "val", "test")]
        assert counts == [60, 20, 20], label


def test_split_disjoint_and_complete():
    parts = [set(read(k)) for k in ("train", "val", "test")]
    assert sum(map(len, parts)) == 2100
    assert len(set.union(*parts)) == 2100


def test_linked_groups_stay_together():
    where = {p: k for k in ("train", "val", "test") for p in read(k)}
    lines = (data.SPLITS / "linked.txt").read_text().splitlines()
    groups = [l.split() for l in lines if l and not l.startswith("#")]
    assert groups
    for g in groups:
        assert len({where[p] for p in g}) == 1, g


def test_dhash_is_64_bits_and_stable():
    import numpy as np
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    h = data.dhash(img)
    assert 0 <= h < 2**64
    assert data.dhash(img) == h
    brighter = np.clip(img.astype(int) + 10, 0, 255).astype(np.uint8)
    assert bin(h ^ data.dhash(brighter)).count("1") <= 6
