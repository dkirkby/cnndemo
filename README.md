# cnndemo

Fine-tuning a pretrained convolutional network (ResNet-18) on aerial images
from the **UC Merced Land Use** dataset, and running the result in a browser,
offline. A case study for lecture 4 of *Neural Networks and Deep Learning*
(UCI, MS Applied AI for Science).

**Status: Stage 1 done** — the pipeline and experiments E-A to E-E. See
[`PLAN.md`](PLAN.md) for the design, and [`notes/stage0.md`](notes/stage0.md)
and [`notes/stage1.md`](notes/stage1.md) for what each stage measured.

## Quick start

```
uv sync
uv run cnndemo data          # fetch UC Merced (asks first, ~317 MiB), check it, unpack it
uv run cnndemo experiments   # E-A to E-E, about 2 hours on an Apple GPU; cached in runs/
uv run cnndemo published     # the published model, on CPU, about 16 minutes; cached in runs/
uv run cnndemo evaluate      # -> published/metrics.json and one CSV per experiment
```

Or all four in one: `uv run cnndemo all`. From a clean clone it reproduces
`published/metrics.json` exactly (checked; `notes/stage1.md` §8).

The split under `splits/` is committed: every stage, and every student, uses
the same 1,260 training, 420 validation and 420 test images.

## Data and weights

- **UC Merced Land Use**: Yang & Newsam, *Bag-of-visual-words and spatial
  extensions for land-use classification*, ACM SIGSPATIAL 2010. Imagery from
  the USGS National Map. Licence: see `notes/stage0.md`.
- **ResNet-18 ImageNet weights** from torchvision (BSD-3 code; the weights
  were trained on ImageNet, whose terms limit it to non-commercial research
  and education). Anything derived from them here is for education.

## Licence

Code: MIT, see [`LICENSE`](LICENSE).
