# Stage 1 — the pipeline, and experiments E-A to E-E

22 December 2026, on the instructor's laptop: Apple M1 Max, torch 2.15.0,
torchvision 0.29.2, scikit-learn 1.10.0, Python 3.12.13. Every number below is
in [`published/metrics.json`](../published/metrics.json) or the CSVs beside it,
written by `uv run cnndemo evaluate` from the cached runs in `runs/`.

**Summary.** Pretraining is worth a lot, and more the less data there is: on
the full training split, scratch 81.3%, linear probe 92.6%, full fine-tune
97.4%; with 5 images per class, 47.6%, 73.6% and 80.7%. Input size barely
matters (+0.6 points at 224), and rotation augmentation helps the fine-tuned
model a little (+1.1 points) but not the one trained from scratch. The
published model, fine-tuned at 224 on CPU, scores **97.4 ± 0.8%** on the 420
test images. **The exit criterion holds:** `uv run cnndemo all` in a clean
clone, offline, reproduced `metrics.json` byte for byte (§8).

## 1. What ran

| | |
| --- | --- |
| runs | 39: E-A, E-B, E-C and E-E share runs (`experiment_runs()` in `experiments.py`); 3 seeds each (0, 1, 2) |
| training | AdamW, one-cycle schedule peaking at 3 × 10⁻⁴, batch 32, weight decay 10⁻⁴; random 80–100% crop, then one of the 8 symmetries of the square (flips only for E-E's comparison) |
| step matching | every scratch or fine-tune run takes **600 optimizer steps**, 15 epochs of the full split: 15 epochs at 60 per class, 60 at 15, 150 at 5 |
| probe | logistic regression on the 512 frozen features; C from {0.001 … 100} on validation; its weights copied into the land-use head |
| size | 128 for every experiment except E-C's 224 runs |
| device | experiments on the Apple GPU (`mps`); the published model on CPU with `torch.use_deterministic_algorithms(True)` |
| time | about 197 s per scratch or fine-tune run at 128, 608 s at 224; a probe takes 2–16 s |

**The seed** picks the training subset (E-B), the initial weights (scratch,
and the new head), and the augmentation. A probe on all 60 images per class
has no randomness left, so its three seeds agree exactly and its spread is
zero: its uncertainty is the test set's alone.

**Errors.** Each accuracy has a binomial standard error over the 420 test
images (about ±0.8 points at 97%, ±1.9 at 81%). The seeds share that test set,
so their spread misses it. **Comparisons use paired differences**
(`metrics.json` → `paired`): the per-image difference in correctness,
averaged over seeds, and its standard error.

## 2. E-A: how much does pretraining give?

| | test accuracy, mean of 3 seeds | seed spread (sd) |
| --- | --- | --- |
| scratch | 81.3 ± 1.9% | 1.1 |
| linear probe | 92.6 ± 1.3% | 0.0 |
| full fine-tune | 97.4 ± 0.8% | 0.8 |

Paired: **probe − scratch = +11.3 ± 1.9 points; fine-tune − probe = +4.8 ±
1.2 points.** Both are clear. Frozen ImageNet features already beat a network
trained on these images from scratch, and letting them adapt removes most of
the remaining error.

## 3. E-B: when does pretraining matter most?

Test accuracy, mean of 3 seeds, with the same 600 steps at every size:

| images per class | scratch | probe | fine-tune |
| --- | --- | --- | --- |
| 5 (105 images) | 47.6% | 73.6% | 80.7% |
| 15 (315) | 68.2% | 85.6% | 93.2% |
| 60 (1,260) | 81.3% | 92.6% | 97.4% |

The fine-tuning gain over scratch is **16 points at 60 per class and 33 at 5**.
Fine-tuning on 15 images per class beats scratch on 60.

**The probe's C is unstable at 5 per class:** the three seeds chose 0.01,
0.001 and 10, two of them at or near the ends of the grid. At 15 per class
one seed chose 100. At 60 per class every seed and both sizes chose 0.1. The
validation set picks C noisily when there are only 105 training images.

## 4. E-C: does input size matter? The published size

| | 128 | 224 | paired, 224 − 128 |
| --- | --- | --- | --- |
| probe | 92.6% | 93.6% | +1.0 ± 1.3 |
| fine-tune | 97.4% | 97.9% | +0.6 ± 0.4 |
| fine-tune training time | 197 s | 608 s | 3.1 × |

**The gain is small, at the edge of the errors; the time is three times.**
`PLAN.md` §5.7's rule is S = 224 unless 128 saves a lot for a small loss.

**Chosen: S = 224.** The published model is trained once, so the threefold
training time is paid once (16 minutes on CPU). The ImageNet head was trained
at 224, and its answers on everyday photos at that size are the point of the
forgetting demo. The cost that remains is in the browser: a pass at 224 is
about 3 × the arithmetic of one at 128. **Stage 2 should time ONNX inference
at 224 on a slow machine**; if it is too slow there, S = 128 loses only the
0.6 points above, and the published model retrains in about 9 minutes
(Stage 0 measured 36 s an epoch at 128 on CPU).

## 5. E-E: does rotation augmentation help?

| | 8 symmetries | flips only | paired, rotations − flips |
| --- | --- | --- | --- |
| scratch | 81.3% | 83.3% | −2.0 ± 1.2 |
| fine-tune | 97.4% | 96.3% | +1.1 ± 0.5 |

- **Fine-tuning: a small gain, about 2 standard errors.** All three seeds
  agree in sign (+0.5, +0.7, +2.1 points).
- **Scratch: no gain at this budget**, and probably a small loss. All three
  seeds agree in sign (−1.0, −0.7, −4.3). A likely reading, **not tested**:
  quarter-turns make the task harder to fit in 600 steps, and a network that
  starts from nothing needs more steps to profit. Stage 0's single scratch
  run with 30 epochs reached 87.1%.
- **For lecture 4:** the effect is real but small. It supports "rotation
  symmetry has to be added through the data", not "rotation augmentation
  gives big gains". The rotate button in the browser (Stage 3) is the
  stronger demonstration.

## 6. The published model, and E-D

`finetune-s224-n60-rot-seed0`, trained on CPU in 981 s (65 s an epoch).

- **Test: 97.4 ± 0.8%**, 409 of 420. The same run on the GPU in E-C scored
  97.4% too.
- **14 of the 21 classes are perfect.** Seven lose one or two of their 20:
  airplane, buildings, river and storage tanks (18 of 20), dense residential,
  intersection and sparse residential (19 of 20).
- **The confusions are few and physical:**
  - buildings → dense residential, twice;
  - airplane → buildings, twice;
  - river → freeway and river → runway, once each: long linear features;
  - intersection → overpass;
  - sparse residential → medium residential;
  - dense residential → tennis court;
  - storage tanks → sparse residential and → golf course.
- The full matrix is `metrics.json` → `E-D`, and `published/e_d.csv`.
- **11 errors is few for a confusion-matrix lecture.** Stage 3 or the deck may
  want the 128 or scratch confusion matrices, which have more errors
  (`pred` in each run's JSON).

## 7. The ImageNet head on aerial scenes

The fine-tuned model's frozen ImageNet head gives **the same top-1 answer as
the original ResNet-18 on 4 of the 420 test images (1%).**

**This is not a bug.** A `TwoHead` before training agrees with the original
on all 420. Full fine-tuning changed every backbone weight and batch-norm
statistic, and the original model's answers on aerial scenes were weak
guesses anyway:

- its mean top probability is 24%;
- it reads chaparral as a shower curtain or a poncho, parking lots as a
  scoreboard, and storage tanks as a hard disc.

That makes aerial images a poor probe of forgetting. **The everyday photos of
Stage 3 are the real test**, as `PLAN.md` §5.6 already intends. The original
answers per class are in `metrics.json` → `original_imagenet_on_test`.

## 8. Reproducibility: the exit criterion

The check:

1. **A fresh clone of this repo**, plus Stage 1's uncommitted files (and not
   `published/`), in the scratchpad.
2. **A copy of the zip** only, not the unpacked images.
3. **`UV_OFFLINE=1 uv run cnndemo all < /dev/null`**, so any attempt to
   download a package or the data would fail instead.

It ran for about 2.5 hours and exited 0.

- **The split files came out unchanged.**
- **The published checkpoint is bit-identical**: SHA-256 `13fc6468…aad73` in
  both.
- **All 39 experiment runs gave identical predictions** on every test image,
  including those trained on the GPU. On this machine and these versions the
  GPU runs repeat too. That is observed, not guaranteed: another machine or
  another torch may differ, which is why experiments are still quoted over 3
  seeds.
- **`metrics.json` and all five CSVs are byte-identical** to the main repo's
  once the timing fix (§9) is in both: training times differ between runs,
  and the main repo now holds the clean clone's runs.

## 9. Bugs found on the way

- **Device mismatch.** `fit` returns its model on the CPU, and `predict_both`
  did not move it back to the GPU. The first launch of the experiments
  crashed on it. The fix: `predict_both` moves the model to the device it is
  given.
- **Training time undercounted for E-B.** Only the epochs that logged a
  validation score were timed, which is 15 of 150 at 5 per class. The fix:
  `fit` now records cumulative training time, and a test checks it. E-B runs
  in fact take about 180 s, like the others, because the steps are matched.
  Accuracies were unaffected.
- **`all` retrained the published model every time.** It is now cached like
  the experiment runs; delete `runs/published.pt` to retrain.

## 10. Differences from Stage 0

- **The probe's C grid** widened from {0.01 … 10} to {0.001 … 100}, after the
  5-per-class smoke test chose C at the edge. Stage 0's probe numbers are
  unchanged (92.6% at 128, 93.6% at 224), since 0.1 is chosen there.
- **Training subsets are new** (`per_class`, for E-B). They draw from their
  own generator, seeded 1000 + seed, so choosing a subset leaves the
  training run's own random stream alone. Stage 0's single-seed fine-tunes
  on the full split (96.9% at 128, 97.4% at 224) agree with seed 0 here.
- **Scratch trains for 15 epochs here, 30 in Stage 0**, so it scores lower:
  81.3% against 87.1%. E-A compares the three modes at equal steps, as
  `PLAN.md` asks.

## 11. Open, for later stages

- **ONNX inference time at 224** on a slow machine (Stage 2), which could
  still move S to 128 (§4).
- **The homepage's licence and citation**, still to confirm before Stage 5
  (`notes/stage0.md` §1).
- **Penatti et al.'s published numbers**, still unchecked against the paper.
- **The in-class option** (a, b or c in `PLAN.md`) is the instructor's
  decision.
