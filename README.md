# cnndemo

Fine-tuning a pretrained convolutional network (ResNet-18) on aerial images
from the **UC Merced Land Use** dataset, and running the result in a browser,
offline. A case study for lecture 4 of *Neural Networks and Deep Learning*
(UCI, MS Applied AI for Science).

**Status: published** — the pipeline, experiments E-A to E-E, the ONNX model
(committed in `published/`), the browser demo in `frontend/`, and the student
notebook, `notebooks/finetune.ipynb`. The demo is online at
**https://dkirkby.github.io/cnndemo/**.

**Try the demo** there, or locally (see "The browser demo" below): nothing you
show it leaves the page. See [`PLAN.md`](PLAN.md) for the design, and
[`notes/`](notes/) for what each stage measured.

## On your own laptop

**Students: start at [`notebooks/README.md`](notebooks/README.md)**, the
step-by-step setup for a Mac, Windows or Linux. This section is the
instructor's version, Mac only, with the benchmark.

**What you need:**

- **A Mac with Apple silicon** (M1 or later) **and macOS 14 or later.**
  PyTorch 2.15 publishes no build for Intel Macs, or for older macOS.
  Windows and Linux: see `notebooks/README.md`; neither is tested yet.
- **About 2 GB of disk:** 1.2 GB for the Python environment, 740 MB for the
  images (the zip and its contents), 45 MB for the network's weights.
- **About 650 MiB of downloads** in all. Each one is listed below, and the
  two big files are named, with their sizes, before anything downloads.
- **git**: on a Mac, `xcode-select --install` provides it.

**1. Install uv**, the tool that manages the Python environment. One line,
from [astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/):

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

or `brew install uv` if you use Homebrew. Then open a new terminal.

**2. Get the code:**

```
git clone https://github.com/dkirkby/cnndemo.git
cd cnndemo
```

**3. Create the environment:**

```
uv sync
```

uv downloads:

- Python 3.12, about 20 MiB, if you do not have it;
- the packages pinned in `uv.lock`, about 270 MiB, most of it PyTorch;
  JupyterLab and matplotlib, for the notebook, are about 60 MiB of that.

Everything goes in `.venv/` inside the repo, and nothing else on your
computer changes. Every command below starts with `uv run`, which uses that
environment. You never need to activate it, or to install anything with
pip.

**4. Get the data and the weights:**

```
uv run cnndemo data
```

It asks before each download, and checks each file's SHA-256 afterwards:

- **UC Merced Land Use**: 317 MiB, from a copy on Hugging Face. It is
  unpacked into `data/`.
- **ResNet-18's ImageNet weights**: 44.7 MiB, from download.pytorch.org,
  into PyTorch's cache, `~/.cache/torch`.

**5. Time the in-class recipe:**

```
uv run cnndemo bench
```

This runs the recipe a student will run in class, on the Apple GPU:

- a linear probe at 224 pixels;
- then five epochs of full fine-tuning at 128 pixels.

It then runs the same on the CPU alone (the probe, and one epoch), and times
the browser model. It took about 2 minutes on each of the two Macs measured
so far. The results go in `notes/bench/<Mac model>-<date>.json`. The file
records the Mac's model, chip, memory and macOS version, but not its name.

**6. The case study notebook:**

```
uv run jupyter lab notebooks/finetune.ipynb
```

JupyterLab opens in your browser. Run the cells in order: a linear probe, a
five-epoch full fine-tune, what the model gets wrong, your results against
the instructor's, and what fine-tuning did to ResNet-18's ImageNet answers.
Its last, optional section exports your model so the browser demo can run it
(see "The browser demo" below; it needs Node.js).

### Cleaning up

Everything cnndemo wrote is in two places: its own folder, and one file in
PyTorch's cache. From the folder that **contains** `cnndemo`:

```
rm -rf cnndemo
rm ~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth
```

The first line removes the environment (`.venv/`, about 1.2 GB), the images
(`data/`, 740 MB) and anything you trained (`runs/`). The second removes
ResNet-18's weights (45 MB); skip it if another project of yours uses them.

uv keeps a copy of every package it downloaded, about as large as `.venv`,
and the Python it installed, if it installed one. If you use uv for nothing
else, remove those, and then uv itself:

```
uv cache clean
rm -rf "$(uv python dir)" "$(uv tool dir)"
rm ~/.local/bin/uv ~/.local/bin/uvx
```

Run them in that order: the first two need uv. If you installed uv with
Homebrew, use `brew uninstall uv` for the last line instead.

## The full pipeline (instructor)

```
uv sync
uv run cnndemo data          # UC Merced and the ResNet-18 weights (asks first)
uv run cnndemo experiments   # E-A to E-E, about 2 hours on an Apple GPU; cached in runs/
uv run cnndemo published     # the published model, on CPU, about 16 minutes; cached in runs/
uv run cnndemo evaluate      # -> published/metrics.json and one CSV per experiment
uv run cnndemo export        # -> published/model.onnx, golden.json, class lists, manifest.json
uv run cnndemo samples       # -> published/samples/: the demo's 21 images, the original model's answers
uv run cnndemo verify        # hashes; ONNX against PyTorch and metrics.json
```

Or all seven in one: `uv run cnndemo all`. From a clean clone it reproduces
`published/` exactly (checked: `notes/stage1.md` §8, `notes/stage2.md` §3).

The split under `splits/` is committed: every stage, and every student, uses
the same 1,260 training, 420 validation and 420 test images.

## The browser demo

`frontend/` is the page: the published model in onnxruntime-web's WebAssembly
build, with everything (the model, the runtime, the images) served from the
same place. Nothing leaves the page. It needs Node 20 or later, and the
published files (`uv run cnndemo export` and `samples`).

```
cd frontend
npm ci --ignore-scripts   # about 230 MB in node_modules/, never committed
npm test                  # the 23 golden probes through onnxruntime-web, in Node
npm run build             # -> frontend/dist/, about 63 MB, most of it the model
npm run preview           # http://localhost:4173, up to 4 threads
```

`npm run dev` serves the page while you edit it. The page's **Check against
PyTorch** button runs the same 23 probes in the browser. `frontend/dist/` runs
from any static server, but without cross-origin isolation (GitHub Pages, for
one) it uses one thread.

## Data and weights

Full credits and terms: [`published/CREDITS.md`](published/CREDITS.md).

- **UC Merced Land Use**: Yang & Newsam, *Bag-of-visual-words and spatial
  extensions for land-use classification*, ACM SIGSPATIAL 2010. Imagery from
  the USGS National Map, described by the USGS as public domain.
- **ResNet-18 ImageNet weights** from torchvision (BSD-3 code). The weights
  were trained on ImageNet, whose terms allow non-commercial research and
  education. **`published/model.onnx` is derived from them**, and is published
  for education, as a course case study. `uv run cnndemo all` regenerates it
  from torchvision's weights, bit for bit (`notes/stage1.md` §8,
  `notes/stage2.md` §3).

## Licence

Code: MIT, see [`LICENSE`](LICENSE).
