# cnndemo — fine-tuning a pretrained CNN on aerial images, and running it in the browser

Implementation plan, written 21 December 2026 for lecture 4 of *Neural
Networks and Deep Learning* (UCI, MS Applied AI for Science).

- **Revised the same day:**
  - the instructor's decisions (§9);
  - measured training times (§6.1);
  - **the pivot from EuroSAT to the UC Merced Land Use dataset** (§3).
- **Nothing is built yet**; the directory holds only this file.

## 1. Purpose and boundaries

One pipeline, one model, two uses:

1. **The fine-tuning case study.** Students take ResNet-18, pretrained on
   ImageNet, and fine-tune it on their laptops. The task is classifying
   aerial images of US land use into 21 classes.
2. **The browser demo.** The fine-tuned model, exported to ONNX, classifies
   aerial images in a web page, running in WebAssembly from local files.
   There is no server, and **no network** is needed once the page is
   loaded.

The lecture ends on a three-step story: pretrained features, then
fine-tuned on a science task, then the students' own model running in a
browser.

**Decided by the instructor (21 December 2026):**

- **Public** repository on GitHub.
- **The final ONNX file is committed**, about 47 MB, once it is tested and
  final. The code that reproduces it is in the repo, so that it can be
  regenerated bit for bit where possible.
- **Model: ResNet-18** from torchvision (11.7M parameters; ImageNet weights
  44.7 MB).
- **Dataset: UC Merced Land Use**, 21 classes of 256 × 256 aerial images
  (§3). It replaces EuroSAT. The reasons:
  - its scale matches ImageNet's;
  - it is small enough to fine-tune fully;
  - it comes from a UC campus.
- **One model in the browser: the best one**, the fully fine-tuned model.
  The page can be tested both on UC Merced images and on everyday photos of
  the kind ImageNet contains (§6, Stage 3).
- **The model keeps ResNet-18's original ImageNet head as a second
  output.** The head is copied unchanged from torchvision and never trained
  here. It now reads the fine-tuned backbone, so its answers show how much
  ImageNet knowledge survived the fine-tuning (§5.6).
- **No multispectral exercise.**
- **The rotation-augmentation experiment, E-E, is included.**
- **The UC Merced download is approved**: about 317 MiB, for Stage 0.
- **The demo is served on GitHub Pages**, and also runs locally.
- **The code is MIT-licensed.**

**Reopened by the pivot (§9):** what students run in class. Under EuroSAT,
full fine-tuning was too slow for class, so the decision was that students
train only the final layer. With 1,260 training images, a short full
fine-tune now fits in class (§6.1).

**Boundaries:**

- The lectures repo (`../../lectures/`) treats this repo as **read-only**,
  as it does `../nnintro/`. It reads this repo's published metrics and never
  writes here.
- The lecture's numbers come from this repo's committed metrics. A check in
  the lectures repo confirms them, so the slide and the demo cannot disagree
  (§8).

## 2. Learning outcomes

After the case study, a student can:

1. Load a pretrained model, and replace its final layer for a new number of
   classes. That layer is `fc`, and 512 → 1000 becomes 512 → 21.
2. Say what each of three set-ups learns, and predict their order of
   accuracy:
   - **from scratch:** every weight starts random;
   - **linear probe:** the backbone is frozen, and only the new layer is
     trained;
   - **full fine-tuning:** every weight is trained, starting from ImageNet's.
3. Explain why pretraining helps most when labelled data is scarce, and
   measure it. With 60 training images a class, it is scarce.
4. Prepare inputs the way the pretrained network expects. That means
   resizing, and normalizing with **ImageNet's** mean and standard deviation.
   It is lecture 3's "scale with the training set's statistics", for a
   training set they never saw.
5. Read a confusion matrix of the result (lecture 3), and name the classes
   that get confused, with a physical reason. Dense, medium and sparse
   residential are the obvious candidates.
6. Quote an accuracy with its uncertainty, for a test set of 420 images
   (lecture 3's standard error and seed spread).
7. Export a model to ONNX, and check that the exported model agrees with the
   PyTorch one.

## 3. Datasets and fine-tuning tasks

### Chosen: UC Merced Land Use

| | |
| --- | --- |
| what | aerial orthophotos of US urban areas at 0.3 m (1 ft) per pixel, cut from the USGS National Map |
| size | **2,100 images, 256 × 256, RGB, in 21 classes of 100**. 44 images are not exactly 256 × 256 and are resized on loading. |
| classes | agricultural, airplane, baseball diamond, beach, buildings, chaparral, dense residential, forest, freeway, golf course, harbor, intersection, medium residential, mobile home park, overpass, parking lot, river, runway, sparse residential, storage tanks, tennis court |
| download | `UCMerced_LandUse.zip`, about 317 MiB (TIFF), from the dataset's homepage, weegee.vision.ucmerced.edu/datasets/landuse.html. A mirror is at Hugging Face, `torchgeo/ucmerced`. |
| licence | The imagery is from the USGS. TensorFlow Datasets describes it as public domain, and torchgeo's mirror was re-marked "public domain" in 2024. **To confirm at the homepage in Stage 0**, together with its citation request. |
| reference | Yang & Newsam, *Bag-of-visual-words and spatial extensions for land-use classification*, ACM SIGSPATIAL 2010 |
| loader | none in torchvision. A plain `ImageFolder` after unzipping works, so no new dependency is needed. Pillow reads the TIFFs. |

**Why UC Merced rather than EuroSAT:**

- **It is at ImageNet's scale.**
  - Each image is 256 × 256, and ImageNet's standard evaluation transform
    is "resize to 256, centre-crop 224". The data needs no upscaling.
  - At 0.3 m a pixel, aircraft, cars, boats, storage tanks and tennis courts
    are objects at roughly the scale the pretrained filters learned.
  - EuroSAT's 10 m pixels, in 64 × 64 tiles, showed texture rather than
    objects.
- **It is small**: 1,260 training images. That makes full fine-tuning
  possible in class (§6.1), and it makes this a true small-data problem, so
  pretraining should matter a great deal.
- **The ImageNet head has something to recognize.** The airplane, harbor and
  parking-lot classes contain ImageNet objects, so the original head should
  give recognizable answers on them, and the effect of fine-tuning on those
  answers is easy to see (§5.6).
- **It is overhead imagery, which has no preferred orientation.** That is
  the property lecture 4 uses to discuss equivariance: a CNN is not
  rotation-equivariant, so rotated copies are added as training data (E-E).
- **UC Merced is a UC campus.**

**The costs, and how the plan deals with them:**

| cost | handling |
| --- | --- |
| a small test set: 420 images | Standard error about ±1.1 points at 95% accuracy, ±1.5 at 90%. Every accuracy is quoted with its standard error, and the E-A comparison with the spread over 3 seeds. |
| results crowd near the ceiling once pretrained | The probe-versus-fine-tune gap may be only a few points, so error bars decide it. The scratch-versus-pretrained gap should be large. |
| possible near-duplicates across the split (tiles from the same large photos) | Stage 0 hashes every image, exact and perceptual. If duplicates exist, the split keeps each group on one side. |
| aerial photographs, not satellite images | Say "aerial" throughout. |
| the licence is not yet confirmed at the source | Stage 0 confirms it before anything is bundled. |

**Published numbers to reproduce**, all **to be verified** in Stage 0
before any is quoted:

| set-up | top-1 accuracy | source |
| --- | --- | --- |
| features from ImageNet-trained CNNs, then a linear SVM | ≈ 91–93% | Penatti, Nogueira & dos Santos, CVPR Workshops 2015 (OverFeat, CaffeNet) |
| fine-tuned CNNs | ≈ 97–99% | various; to confirm |
| a ResNet-18 trained from scratch on 1,260 images | unknown | measured here |

### The fine-tuning tasks: one dataset, five experiments

Each experiment answers one question with one plot or table. Together they
make up the case study. What students run in class is §9's open question;
the rest are the instructor's figures, or homework.

| | question | how | why it matters |
| --- | --- | --- | --- |
| **E-A** | How much does pretraining give? | scratch, linear probe and full fine-tune; same data, same epochs; 3 seeds | the case study's main result |
| **E-B** | When does pretraining matter most? | train with 5, 15 and 60 images per class, pretrained against scratch | lecture 3's "too little data", now with a remedy |
| **E-C** | Does input size matter? | S = 128 against S = 224 | the trade between accuracy and time; picks the published model's size |
| **E-D** | Which classes get confused, and why? | confusion matrix of the final model | lecture 3's confusion matrix; physical reasons |
| **E-E** | Does rotation augmentation help? | train with and without the 8 flips and quarter-turns of the square | lecture 4's equivariance section: rotation symmetry has to be added through the data |

**The linear probe is lecture 3 again.**

- Run the frozen backbone once, and keep the 512 features of every image.
- Fit scikit-learn's `LogisticRegression` on them. It takes seconds on a
  laptop, with no GPU.
- The network has become lecture 3's "feature engineering", done by a
  machine.

### Alternatives, considered

| dataset | for | against |
| --- | --- | --- |
| **EuroSAT RGB**: 27,000 Sentinel-2 tiles, 64 × 64, 10 classes, MIT, about 95 MB, loader built into torchvision | satellite imagery; large; clean licence | 10 m pixels in 64 × 64 tiles do not match ImageNet's scale; full fine-tuning too slow for class. **Replaced** by UC Merced (instructor, 21 December). |
| **NWPU-RESISC45**: 31,500 images, 256 × 256, 45 classes, about 408 MB | harder, more classes | imagery from Google Earth: **licence unclear for a public repo** that bundles images. AID and PatternNet have the same problem. |
| **EuroSAT MS**: 13 bands, about 2.1 GB | real multispectral science | **not used** (instructor) |
| **Galaxy10 DECaLS**: galaxy images from the DESI Legacy Surveys | ties to lecture 4's galaxy figure | not aerial; several GB |

## 4. Architecture of the repo

The repo mirrors nnintro: an offline Python pipeline, a tracked published
snapshot, a front end built from the snapshot, and a verify command.

```
src/cnndemo/       the pipeline: data, train, evaluate, export, verify
tests/             pytest
notebooks/         the student-facing case study (one notebook, see Stage 4)
splits/            the train / val / test file lists: committed, small text
published/         the tracked snapshot: model.onnx, metrics.json,
                   golden.json, imagenet_classes.json, sample images,
                   CREDITS.md
frontend/          the browser demo: Vite + TypeScript + onnxruntime-web
```

**The command line**, as in nnintro:

```
uv run cnndemo data                     # fetch UC Merced (asks first), hash it, write splits/
uv run cnndemo train --mode finetune    # also: scratch, probe; --per-class, --size, --rotations
uv run cnndemo evaluate                 # test accuracy +- SE, confusion matrix -> metrics
uv run cnndemo export                   # -> published/model.onnx, golden.json
uv run cnndemo verify                   # hashes, ONNX vs PyTorch, metrics reproduce
```

**Environment:** `uv`, Python 3.12, with:

- torch and torchvision, at the same versions as the lectures repo;
- `onnx` and `onnxruntime` (Python), for export and verification;
- scikit-learn, for the linear probe;
- Pillow, which also reads the TIFFs;
- a perceptual-hash library for the duplicate check, or a short
  implementation of its own. Decided in Stage 0.

**Front end:**

- Vite, TypeScript and `onnxruntime-web`, installed from a committed
  lockfile.
- **onnxruntime-web's WebAssembly files are copied into the build**, never
  loaded from a CDN. The lecture decks follow the same rule.

## 5. Design decisions worth making early

1. **Put the preprocessing inside the ONNX model.**
   - **Input:** the exported graph takes **uint8 RGB pixels of any size**,
     (1, 3, H, W), with H and W dynamic.
   - **The graph does the rest itself:** it converts to float, resizes to
     the model's size S × S, and normalizes with ImageNet's mean and
     standard deviation.
   - **UC Merced images go in at their native 256 × 256.** Photos go in
     centre-cropped to a square.
   - **Evaluation preprocessing is "resize the whole square to S × S", with
     no crop.** An aerial scene's border is part of the scene.
   - **Why:** without this, the browser has to re-implement torchvision's
     resize in JavaScript and match it to many decimal places. That is the
     most likely way for the demo and the notebook to disagree. With it, the
     page hands over pixels, and agreement is a property of the ONNX file
     alone.
2. **A fixed, committed split.**
   - **Default:** stratified 60 / 20 / 20 from a fixed seed. That is 60
     training, 20 validation and 20 test images per class, so **420 test
     images**. It is committed as file lists under `splits/`.
   - **Grouped** if Stage 0 finds near-duplicates.
   - **If torchgeo's published split** (from Neumann et al., *In-domain
     representation learning for remote sensing*, 2019) suits these needs,
     use it instead, so the results compare with the literature. Stage 0
     checks its proportions and its licence.
3. **Seeds and determinism.**
   - Fix seeds for the split, the new layer's initialization, the
     augmentation and the data order. Record the library versions in
     `metrics.json`.
   - **Full fine-tuning on the `mps` device is not bit-reproducible.** But a
     run is now short enough (§6.1) to **train the published model on CPU**.
     That run is the record, and the 3-seed spread is quoted beside it.
4. **What the 47 MB file is.**
   - **Parameters:** the fully fine-tuned ResNet-18, with its 21-class head
     **and** the original 1000-class ImageNet head, has **11,700,285**.
     That is torchvision's 11,689,512, plus 10,773 for the new head.
   - **Size:** at float32 that is **46.8 MB**: 44.7 MB for the backbone and
     the new head, plus 2.1 MB for the ImageNet head.
   - **Batch norm** adds only 19,200 numbers: 9,600 scale and shift
     parameters, and 9,600 running statistics. Whether the exporter folds
     them into the convolutions barely changes the size.
   - **One file: the best model**, fully fine-tuned, with **two outputs**:
     `landuse` (21 logits) and `imagenet` (1000 logits), from one pass
     through the shared backbone.
5. **Golden probes**, like nnintro's golden fixtures:
   - a dozen fixed test images, plus a few of the bundled photos;
   - their PyTorch logits, **for both outputs**, stored in
     `published/golden.json`;
   - checked three times: by `verify` with `onnxruntime` in Python, by
     pytest, and by the front end's tests with `onnxruntime-web`.

   Tolerance: a maximum absolute difference of 1e-4 in the logits, and the
   same top-1 class on every probe.
6. **The ImageNet head: what it shows, and how to measure it.**
   - **Full fine-tuning changes every backbone weight.** The batch-norm
     running statistics now describe aerial scenes, not ImageNet. The old
     head reads features it was never trained on.
   - **Expected result:** its answers degrade. This is **catastrophic
     forgetting**, made visible rather than described.
   - **The comparison has to be fair.** On the page alone, a student cannot
     tell forgetting from a hard image. So the pipeline also runs the
     **original, unmodified ResNet-18** on the same images, and publishes
     its answers in `metrics.json`.
     - The page shows the original model's top answer for each bundled image
       as a fixed caption.
     - No second network is shipped. Student uploads get only the
       fine-tuned model's two outputs.
   - **Two forgetting measures in `metrics.json`**, neither of which needs
     ImageNet data (its validation set cannot be redistributed):
     - **on the bundled everyday photos:** the fraction where the fine-tuned
       model's ImageNet top-1 still matches the original's;
     - **on the 420 UC Merced test images:** the same agreement. Here the
       original model's answers are themselves interesting: which ImageNet
       class does it give for "airplane", "harbor", "storage tanks"?
   - **Labels:** the 1000 ImageNet class names ship in torchvision's weight
     metadata (`ResNet18_Weights.DEFAULT.meta["categories"]`). They go into
     `published/imagenet_classes.json`.
7. **Input size.**
   - **ResNet-18 runs at any input size.** It ends in global average
     pooling (`AdaptiveAvgPool2d(1)`). Checked: 128 gives a 512 × 4 × 4 last
     feature map, 224 gives 512 × 7 × 7, and 256 gives 512 × 8 × 8.
   - **For UC Merced the question is only whether to shrink**: 256 → 224,
     the ImageNet-standard size, or 256 → 128, which costs about a third of
     the time.
   - **Experiment E-C measures the trade-off**, and Stage 0 picks S from it.
   - **The ImageNet head prefers 224**, its training size. So S = 224
     unless E-C shows a large saving at 128 for a small loss.
8. **Augmentation for overhead imagery.** Training uses random crops and the
   8 symmetries of the square: flips and quarter-turns. That is valid
   because an aerial scene has no "up". E-E measures what this buys, and it
   connects to lecture 4's point that CNNs have no built-in rotation
   symmetry.

## 6. Stages

### 6.1 Measured training time

**How it was measured:**

- **When and where:** 21 December 2026, on the instructor's laptop, an
  Apple M1 Max (8 performance cores, 64 GB), with torch 2.15.0.
- **What:** ResNet-18 with a new head, in batches of 64.
- **Why random data works:** the arithmetic does not depend on the values,
  so the cost was measured with random weights and random images.
- **Not included:** loading and decoding the images, and the evaluation
  passes.

**Cost per image, from the measurement** (scaled from epochs of 21,600
images):

| device | size | full fine-tuning, per 1,000 images | frozen backbone, per 1,000 images |
| --- | ---: | ---: | ---: |
| CPU | 128 | 24 s | 14 s |
| CPU | 224 | 46 s | 24 s |
| `mps` (Apple GPU) | 128 | 9 s | 2.5 s |
| `mps` | 224 | 30 s | 8.5 s |

**For UC Merced**, with 1,260 training images and the frozen backbone run
over all 2,100:

| device | size | one epoch of full fine-tuning | five epochs | the linear probe's single feature pass |
| --- | ---: | ---: | ---: | ---: |
| CPU | 128 | 31 s | 2.6 min | 29 s |
| CPU | 224 | 58 s | 4.8 min | 50 s |
| `mps` | 128 | 11 s | 0.9 min | 5 s |
| `mps` | 224 | 38 s | 3.2 min | 18 s |

**What it means for class:**

- **The linear probe takes about a minute** on this laptop's CPU at 224,
  feature pass included.
- **A short full fine-tune now fits too:** five epochs take 2.6 minutes on
  CPU at 128, or 4.8 at 224.
- **Students' laptops will be slower.** An M1 Max is a fast laptop, and a
  machine without a usable GPU runs everything on CPU. Plan for **2–4×
  these CPU times**: 5–10 minutes for five epochs at 128, and 10–19 at 224.
  Stage 0 measures a typical student machine.
- **How many epochs full fine-tuning needs** is not yet known. Stage 0
  measures it.

**Proposed in-class recipe**, for the instructor to decide (§9):

1. the linear probe at 224 (about 1 min);
2. then a full fine-tune of five epochs at 128 (5–10 min on a student
   laptop);
3. then a comparison of both with the instructor's published model and its
   error bars.

### Stage 0 — scaffold, confirm, measure

- `git init`, `pyproject.toml`, `CLAUDE.md`, the MIT `LICENSE`, and a README
  skeleton.
- **Confirm the licence and the citation request** at the dataset's
  homepage.
- **Fetch UC Merced** (approved). Record the file, its source, its size
  and its SHA-256 in `notes/stage0.md`. The licence is confirmed first, but
  the fetch itself does not wait for it: nothing is bundled until the
  licence is confirmed.
- **Fetch the ResNet-18 weights** (already approved).
- **Hash every image** for exact and near-duplicates, then write the split
  (§5.2).
- **Measure what §6.1 could not:**
  - the cost of loading the TIFFs;
  - **the epochs full fine-tuning needs** at 128 and 224;
  - the accuracy of the in-class recipe;
  - timings on a slower, CPU-only machine.
- **Run the original ResNet-18** on the test images, and record what
  ImageNet classes it gives for each land-use class (§5.6).
- **Reproduce the published numbers in §3.** Proceed only if they are
  matched, or the difference is understood.

**Exit:** a table of measured times and accuracies, committed as
`notes/stage0.md`.

### Stage 1 — the pipeline

- `data`, `train` (three modes; `--per-class`, `--size`, `--rotations`),
  and `evaluate`, with standard errors.
- Runs E-A to E-E. Each experiment writes its numbers to `metrics.json`, and
  its plot's data to a small CSV.
- pytest checks:
  - the split: stratified, disjoint, stable, and grouped if duplicates
    exist;
  - the head replacement: the parameter counts in §5.4;
  - the probe's frozen weights: unchanged after training;
  - the ImageNet head: bit-identical to torchvision's;
  - one tiny training run, which must lower the loss.

**Exit:** `metrics.json` reproduces from a clean clone with one command.

### Stage 2 — export and verify

- **`export`** writes:
  - the ONNX model, with preprocessing in the graph (§5.1) and two outputs;
  - the golden probes;
  - the class lists;
  - the SHA-256 of each file.
- **`verify`** checks:
  - ONNX against PyTorch on the golden probes, for both outputs;
  - that ONNX's top-1 accuracy on the whole test split equals PyTorch's;
  - the hashes of everything in `published/`.

**Exit:** `verify` passes. The ONNX file is **not yet committed**; that
happens at Stage 5.

### Stage 3 — the browser demo

A single page.

**Inputs:** two strips of bundled examples, plus the student's own.

- **UC Merced test images**, credited. They come from the test split, so
  the model never trained on them. They are converted from TIFF to PNG for
  the web.
- **Everyday photos of the kind ImageNet contains**: animals, vehicles,
  household objects.
  - ImageNet's own images belong to their photographers, and cannot be
    redistributed in a public repo.
  - So openly licensed photographs are used instead (public domain or
    CC0, for example from Wikimedia Commons), credited in `CREDITS.md`.
  - Each one is downloaded only after asking.
- **The student's own image**, by drag-and-drop or a file chooser.
  - It is centre-cropped to a square and scaled to at most 256 × 256 in a
    canvas.
  - The page passes pixels, and the graph resizes them to S × S.

**Outputs:** side by side, from the one model.

- **Land use:** the 21 class probabilities as a bar chart, with the top
  class named.
- **ImageNet (original head):** the top 5 of 1000, with probabilities.
- **For the bundled images:** a caption with **the original ResNet-18's**
  top answer, from `metrics.json`.

**What the page teaches:**

- **The everyday photos.** The model knows only its 21 land-use classes.
  Given a cat, it still answers with one of them, often confidently. The page
  says so in one line: *"This model can only answer with one of the 21
  classes it was trained on."* Fine-tuning replaced the 1,000 ImageNet
  classes; it did not add to them.
- **The ImageNet head.** Seen next to the original model's caption, it makes
  forgetting visible, on an airplane scene as much as on a cat. Fine-tuning a
  whole network for a new task costs it part of its old one. That is a
  reason to freeze layers when the old task still matters.
- **Rotation.** A "rotate 90°" button on any image shows whether the answer
  changes. The model was trained with rotations (E-E), so ideally it should
  not change.

**Running it:**

- The model loads once, from the same origin.
- A status line reports the backend and the time per image. **WebGPU was
  dropped in Stage 3** (it fails on the uint8 input in onnxruntime-web
  1.31.1; `notes/stage3.md` §3): WebAssembly only.
- The page must work **with the network unplugged** after its first load,
  and from `npm run preview` on the lecture laptop. That needs checking in
  the browser the lecture hall uses.

**Tests:** vitest runs the golden probes through `onnxruntime-web`, and the
results must match `golden.json`.

**Deploy:**

- A GitHub Actions workflow builds the front end and publishes it to
  **GitHub Pages**, with the model and the sample images from `published/`.
- Pages serves files up to 100 MB, so the 47 MB model fits.
- The local route, `npm run preview`, stays as the lecture hall's fallback.

**Exit:**

- the golden-probe test passes in Node;
- the page is checked by hand in Chrome and Safari, both offline from the
  local build and online from Pages.

### Stage 4 — the student case study

One notebook, `notebooks/finetune.ipynb`, runnable on a laptop CPU in the
time Stage 0 measured. Its steps:

1. Load ResNet-18 and look at its `fc` layer.
2. Replace it with a 21-class layer, and count the parameters.
3. **Linear probe:** frozen features, then `LogisticRegression`. Record the
   test accuracy, with its standard error.
4. **Full fine-tune:** five epochs at 128, on CPU or `mps`. **In class**:
   option (b) of §9, confirmed by the 22 December measurements.
5. Confusion matrix.
6. **Compare with the instructor's published model**, read from
   `published/metrics.json`, with error bars.
7. **Homework, optional:** export the student's model to ONNX and drop it
   into the demo page. The demo accepts a local model file, so students see
   **their own model in the browser**.

The notebook uses the same `src/cnndemo` functions as the pipeline, so its
numbers match the published ones.

The README for students covers:

- installing with `uv`;
- the download sizes, stated before anything downloads: about 317 MiB of
  data and 44.7 MB of weights;
- what runs where: CPU, `mps`, CUDA.

### Stage 5 — publish

- Commit the final `published/model.onnx`, about 47 MB, with its hash in
  `metrics.json`.
- Tag a release.
- Write `CREDITS.md`, crediting:
  - UC Merced, with Yang & Newsam 2010, and the USGS National Map as the
    imagery's source;
  - torchvision's ResNet-18 weights, with the ImageNet note (§7);
  - each everyday photo.
- GitHub Pages: the Stage 3 deploy workflow runs on the tag.

## 7. Licences and attribution

| item | terms | what the repo does |
| --- | --- | --- |
| this repo's code | **MIT** (decided) | `LICENSE` |
| UC Merced Land Use | USGS imagery, described as public domain; **to confirm at the source** (Stage 0) | bundles about 20 test images; cites Yang & Newsam 2010 and credits the USGS |
| ResNet-18 ImageNet weights | torchvision is BSD-3. The weights were trained on ImageNet, whose terms restrict its use to non-commercial research and education. torchvision's documentation leaves the question of what that means for the weights to the user. | **The committed ONNX file is derived from them.** The README says so plainly, states the educational purpose, and gives the command that regenerates the file from torchvision's weights. |
| onnxruntime-web | MIT | vendored into the build, with its licence file |
| everyday sample photos | public domain or CC0 only | credited one by one in `CREDITS.md`; no ImageNet images |

## 8. How the lecture uses it

- **Lecture 4's notes**, in "Case Study: Fine Tuning" and "State of the
  Art", link the notebook and the demo.
- **The lectures repo gets a small checker**, in the spirit of
  `assets-src/nnmodel.py`.
  - It reads `../code/cnndemo/published/metrics.json` read-only, and
    verifies its hash.
  - It provides every number a slide quotes: accuracies with their errors,
    parameter counts, times.
  - The lectures repo's `CLAUDE.md` then gains one line saying
    `../code/cnndemo/` is read-only, like nnintro.
- **The lecture's figures** are drawn by the lectures repo's
  `assets-src/lecture4/figures.py`, from the CSVs in the snapshot. They are
  never copied as images. They are:
  - E-A, E-B, E-C and E-E plots;
  - the confusion matrix;
  - the original model's ImageNet answers on aerial scenes.
- **The equivariance section** can point to E-E and to the rotate button.

## 9. Decisions

**Decided by the instructor, 21 December 2026:**

1. **One model in the browser: the best one** (full fine-tune). It must be
   testable on UC Merced images and on ImageNet-type photos (Stage 3). **It
   keeps the original ImageNet head as a second output** (§5.6).
2. **No multispectral exercise.**
3. **GitHub Pages**, with the local build as a fallback.
4. **MIT licence** for the code.
5. **UC Merced Land Use replaces EuroSAT.**
6. **E-E, rotation augmentation, is included.**
7. **The UC Merced download is approved** (about 317 MiB).

**Reopened by the pivot:**

- **What students run in class.** Under EuroSAT the decision was "the
  final layer only; full fine-tuning results shown". With UC Merced, a
  five-epoch full fine-tune at 128 takes 5–10 minutes on a student laptop
  (§6.1). The options:
  - **(a) keep the original decision:** the probe only, about 1 minute;
  - **(b) the probe, then a short full fine-tune in class** (recommended),
    so that students see both set-ups on their own machines;
  - **(c) the probe in class, and the full fine-tune as homework.**

  **Measured, 22–23 December 2026 (`notes/bench/`), confirming (b).** The
  in-class recipe (probe at 224, then 5 epochs at 128):

  | Mac | macOS | GPU: probe + 5 epochs | CPU only: probe + 1 epoch | all of `bench` |
  | --- | --- | ---: | ---: | ---: |
  | M1, 16 GB (MacBookPro17,1) | 26.7.3 | 10 s + 35 s | 43 s + 35 s | 2.2 min |
  | M1 Max, 64 GB (MacBookPro18,4) | 15.3.2 | 3.4 s + 11 s | 52 s + 47 s | 2.0 min |

  Each time is the whole step, evaluation included; one CPU epoch alone
  takes 28 s on the M1 and 35 s on the M1 Max. The M1 Max row is from
  23 December, after a restart. Its two runs on 22 December (15:27, and
  idle at 16:50) agreed with each other but were about 7x slower on the
  GPU (13.2 s per epoch against 1.9 s), with the same macOS and torch; the
  CPU and onnxruntime times did not change. So the cause was some GPU
  state that the restart cleared, not macOS 15's Metal as first guessed;
  what that state was is not known. The M1 Max is now 2.7x faster per GPU
  epoch than the base M1 (1.9 s against 5.2 s), in line with its larger
  GPU. Test accuracies are identical on every run (probe 93.6%, fine-tune
  95.5%).

  So the whole recipe takes under a minute on the GPU of every Mac
  measured (15–45 s), and 3–4 minutes on the CPU alone (probe plus 5
  epochs of 28–35 s). Not yet measured: an 8 GB Mac, an Intel Mac (no
  PyTorch 2.15 build), Windows and Linux.

**Still open:**

- **Downloads still to approve:** each everyday sample photo, when Stage 3
  needs it. UC Merced and the ResNet-18 weights are approved.
- ~~The input size S, 128 or 224.~~ **224**, decided by the instructor
  after E-C (Stage 1); the published model is trained at 224.

## 10. Risks

| risk | mitigation |
| --- | --- |
| differences smaller than the error bars | 420 test images, 3 seeds, and standard errors on every number. The scratch-versus-pretrained gap, the main lesson, should be large. |
| near-duplicate images inflate the accuracy | hashed in Stage 0; grouped split if needed |
| the licence turns out more restrictive than "public domain" | confirmed in Stage 0, before anything is bundled. EuroSAT (MIT) is the fallback. |
| full fine-tuning too slow on some student laptops | the probe always works; the full fine-tune can drop to fewer epochs or 128 pixels, or move to homework |
| browser and PyTorch disagree | preprocessing in the graph (§5.1); golden probes checked in three places |
| no network in the lecture hall | everything served locally, and tested offline |
| the published numbers cannot be reproduced | the Stage 0 gate; the split committed; versions recorded; the published model trained on CPU |
| students' own photos are not aerial images | The page says what the model was trained on. A phone photo of a car park classified as "parking lot" is a success. A cat classified as "dense residential" is a teaching moment, not a bug. |
| GitHub Pages unreachable from the lecture hall | the local build, tested offline |
| a 47 MB file in git history | committed **once**, at Stage 5, after it is final; earlier versions stay out of git |
