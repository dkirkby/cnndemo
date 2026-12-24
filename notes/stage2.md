# Stage 2 — export and verify

22 December 2026, on the instructor's laptop: Apple M1 Max, torch 2.15.0,
onnx 1.24.0, onnxscript 0.7.2, onnxruntime 1.32.0. The model's properties are
in [`published/manifest.json`](../published/manifest.json), the probes in
[`published/golden.json`](../published/golden.json), and the measurements in
[`stage2.json`](stage2.json), written by [`stage2.py`](stage2.py).

**Summary.** `uv run cnndemo export` writes the published model as one ONNX
file of 46,798,488 bytes. It has the preprocessing inside and two outputs.
`uv run cnndemo verify` passes, which is the exit criterion. On the CPU, ONNX
agrees with PyTorch to within 5.9 × 10⁻⁵ on every logit of every test image,
and gives the same top-1 answer on all 420 for both heads. The export is
byte-reproducible.

## 1. The ONNX model

| | |
| --- | --- |
| input | `pixels`: uint8 RGB, (N, 3, H, W). N, H and W are dynamic; H and W run from 16 to 1024 |
| inside the graph | to float, ÷ 255; resize to 224 × 224 (bilinear, **antialiased**, the whole square); ImageNet mean and standard deviation |
| outputs | `landuse` (N, 21) and `imagenet` (N, 1000), logits, from one pass through the shared backbone |
| file | one file, no external weights: **46,798,488 bytes**, as `PLAN.md` §5.4 predicted (46.8 MB of float32 parameters) |
| opset | 18; the operators used are Add, Cast, Concat, Conv, Div, Gemm, MaxPool, ReduceMean, Relu, Reshape, Resize, Shape, Sub |
| batch norm | folded into the convolutions by the exporter: no BatchNormalization operator remains |
| exporter | `torch.onnx.export(..., dynamo=True, external_data=False)`. Its defaults would have written the weights to a second file. |

- **The wrapper is the training code's evaluation path, exactly.** `Exported`
  produces the same tensors as `train.predict_both`, with a difference of
  0.0, which a test checks.
- **It always resizes**, so the graph has no branch on the input shape. At
  224 × 224 in, the resize is the identity.
- **The exporter's debugging metadata is stripped.** It held stack traces
  with absolute paths: the instructor's home directory, and the line numbers
  of `export.py`. A clean clone in another directory first produced a
  different file because of it, and the public file would have carried the
  path. `export` now removes every node's and graph's metadata (120 KB).
  `verify` fails if any metadata comes back, or if the file contains a
  user-directory path or a Python traceback.
- **Reproducible:** exporting twice gave byte-identical `model.onnx` and
  `golden.json`, and so did a clean clone in another directory (§3). `manifest.json` records the file's SHA-256 and the
  checkpoint it came from.
- **Antialiasing is the one feature to watch in the browser.** Resize's
  `antialias` attribute is new in opset 18. onnxruntime's CPU kernels
  implement it, and onnxruntime-web's WebAssembly build uses the same
  kernels. Whether the WebGPU backend does is **not checked**; Stage 3's
  golden-probe test in the browser will show it.

## 2. The golden probes

**23 probes** in `golden.json`:

- the first test image of each of the 21 classes, whole, at 256 × 256;
- two cut from the first of them (`agricultural`), so the dynamic sizes are
  exercised: a 256 × 200 crop, and every second row and column (128 × 128,
  which the graph resizes *up*).

Each probe records:

- its source file in the test split;
- a recipe that needs only array slicing, so the front end can rebuild the
  input exactly;
- the SHA-256 of the input pixels;
- the 21 + 1000 PyTorch logits (7 significant figures);
- the top-1 class of each head.

`PLAN.md` §5.5's tolerance applies: an absolute difference of at most 10⁻⁴
in every logit, and the same top-1.

**The bundled photos** that §5.5 also asks for come with Stage 3, when they
are downloaded. `export` will add them as probes then.

## 3. What `verify` checks

1. **The manifest:** every file in `published/` is listed, and its SHA-256
   matches. `metrics.json` and the ONNX model name the same checkpoint.
2. **The graph:** it passes `onnx.checker`, and has the interface above.
3. **The golden probes:** ONNX, and PyTorch from `runs/published.pt` if it is
   present, both match all 23 within the tolerance, with the same top-1 on
   both outputs.
4. **The whole test split:** ONNX's confusion matrix equals `metrics.json`'s
   E-D matrix. That is stronger than equal accuracy (97.38%, 409 of 420)
   and needs no `runs/`. With `runs/published.json` present, it also checks
   that the top-1 answer is the same on every image, for both heads.

**Result: all checks pass, and the top-1 answer differs on 0 of 420 images
for both heads.**

**From a clean clone too.** The check:

- a fresh clone of the would-be commit, in another directory;
- the data zip, and a copy of `runs/`, so nothing retrains;
- `UV_OFFLINE=1 uv run cnndemo all`.

`model.onnx` is ignored by git, so the clone started without it. `all`
rebuilt it, `verify` passed, and all 11 files in `published/` came out
byte-identical to the main repo's.

**`verify` catches changes:**

- appending one byte to `published/e_a.csv` made it fail on that file's
  hash;
- a pytest test shifts one golden logit by twice the tolerance, and checks
  that exactly that probe is reported.

## 4. Precision and speed

**Precision**, the largest absolute difference between ONNX and PyTorch over
all 420 test images:

| | largest difference |
| --- | --- |
| land-use logits | 3.4 × 10⁻⁵ |
| ImageNet logits | 5.9 × 10⁻⁵ |

That is within the 10⁻⁴ tolerance, **but only by a factor of 1.7**, and these
are two CPU implementations on one machine. onnxruntime-web's WebAssembly
kernels may differ by more. If Stage 3's browser test exceeds 10⁻⁴ while the
top-1 answers still agree, revisit the tolerance then; do not loosen it in
advance.

**Speed: onnxruntime on this laptop's CPU, one 256 × 256 image at a time**,
median of 30 runs:

| CPU threads | S = 224 | S = 128 |
| --- | --- | --- |
| 1 | 47.5 ms | 15.8 ms |
| 2 | 26.1 ms | 8.4 ms |
| 4 | 15.0 ms | 5.0 ms |
| default | 13.2 ms | 4.7 ms |

- **One thread is the case that matters.** onnxruntime-web runs WebAssembly
  on several threads only on a cross-origin-isolated page, and GitHub Pages
  cannot send the headers that requires. The demo will probably run on one
  thread there.
- **Here the thread limit really does change the timings**, unlike Stage 0's
  attempt to throttle PyTorch. So the one-thread numbers are a fair lower
  bound for this machine.
- **The browser is still unmeasured.** WebAssembly is slower than native
  code, and a student's laptop is slower than an M1 Max. Even at several
  times 47 ms, an image is classified well under a second, which is fine for
  a page where each image is a click. **S = 224 stands**; Stage 3 measures in
  Chrome and Safari.
- Creating a session takes 13 ms here, once the file is in memory. In the
  browser the 47 MB download will dominate the first load, once.

## 5. Changes to the plan

- **New dependencies:** onnx 1.24.0, onnxruntime 1.32.0 and onnxscript
  0.7.2, which torch's exporter needs. With them came onnx-ir, ml-dtypes,
  protobuf and flatbuffers: 7 packages, about 28 MiB, approved by the
  instructor.
- **The class lists are two files:** `landuse_classes.json` and
  `imagenet_classes.json`. The second comes from torchvision's weight
  metadata.
- **`manifest.json`** holds the hashes. It also records the model's
  interface, size, opset, torch version and checkpoint.
- **`model.onnx` is in `.gitignore`** until Stage 5 commits it once.
  `manifest.json` records its hash meanwhile, and `cnndemo export` rebuilds
  it byte for byte.
- **`cnndemo all`** now ends with `export` and `verify`.

## 6. Brought forward from Stage 4: `bench`, and setting up a laptop

A slower laptop's timings decide the in-class recipe (`PLAN.md` §9, option
(b)). Stage 0 could not emulate one. So two pieces of Stage 4 come early:

- **`uv run cnndemo bench`** times the recipe on whatever computer runs it:
  - on the GPU, if there is one: the probe at 224, then five epochs of full
    fine-tuning at 128, with the test accuracy of each and the time of each
    epoch (a fanless laptop slows down as it heats up);
  - on the CPU alone: the probe, and one epoch;
  - onnxruntime's time per image at 224, measured on an untrained model of
    the same shape, so the laptop needs no published model.

  It writes `notes/bench/<computer model>-<date>.json`, with the model,
  chip, cores, memory and OS, but not the computer's name.
- **The README's "On your own laptop" section:** install uv, clone,
  `uv sync`, `uv run cnndemo data`, `uv run cnndemo bench`, with every
  download and its size.
- **`cnndemo data` now fetches the ResNet-18 weights too.** It asks first,
  and checks their SHA-256. Before, torchvision would have downloaded them
  silently on first use.
- **`.python-version` pins Python 3.12**, so a laptop gets the same
  environment.
- **torch 2.15 has Mac wheels only for Apple silicon on macOS 14 or later.**
  An Intel Mac cannot install the environment at all. That matters for
  students too; Stage 4 covers Windows and Linux. On Linux, the default
  PyPI torch pulls in several GB of CUDA libraries, so it will need
  PyTorch's CPU index.

**Baseline**, on this M1 Max, from
[`bench/MacBookPro18_4-20261223-1654.json`](bench/MacBookPro18_4-20261223-1654.json)
(23 December, after a restart):

| | GPU (`mps`) | CPU alone |
| --- | --- | --- |
| linear probe at 224, test accuracy included | 3.4 s, 93.6% | 52 s |
| full fine-tune at 128, five epochs | 11 s, 95.5% | about 2.9 min (one epoch: 35 s) |
| time per epoch | 2.3, 1.9, 1.9, 1.9, 1.9 s | |
| onnxruntime at 224, per image | 48.2 ms on one thread, 13.4 ms on all | |

The whole benchmark took 2.0 minutes. The recipe on the GPU, probe plus five
epochs, takes **about 15 seconds** here. A slower laptop's file, put beside
this one, decides whether option (b) fits in class.

The first two runs, on 22 December
([15:30](bench/MacBookPro18_4-20261222-1530.json), and idle at
[16:50](bench/MacBookPro18_4-20261222-1650.json)), were about 7x slower on
the GPU: 13–14 s per epoch, 1.3 minutes for the fine-tune, 3.3 minutes for
the whole benchmark. macOS and torch were the same, and the CPU and
onnxruntime times matched 23 December's. A restart cleared it; the cause is
not known. `PLAN.md` §9 compares the Macs.
