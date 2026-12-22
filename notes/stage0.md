# Stage 0 — what was confirmed and measured

21 December 2026, on the instructor's laptop: Apple M1 Max, torch 2.15.0,
torchvision 0.29.2, Python 3.12. Every number below is in
[`stage0.json`](stage0.json), written by [`stage0.py`](stage0.py); rerun a
measurement with `uv run python notes/stage0.py <name>`. **All training runs
are one seed (0)**; the 3-seed spreads are Stage 1's job.

**Summary.** The data, the split and the weights are in place. Pretraining
gives a large and clear gain: from scratch 87%, linear probe 94%, full
fine-tune 97%. The in-class recipe takes under 5 minutes on this laptop.
Three things did not go as the plan assumed (§9): the dataset's homepage was
down, the original ImageNet head reads aerial scenes poorly, and the
slow-laptop timings could not be emulated.

## 1. Source and licence

| | |
| --- | --- |
| homepage | `weegee.vision.ucmerced.edu` **did not answer** (connections timed out, 21 December). Its licence statement and citation request are **not yet confirmed at the source**. |
| file used | `UCMerced_LandUse.zip`, 332,468,434 bytes, from torchgeo's Hugging Face copy (instructor's decision), `huggingface.co/datasets/torchgeo/ucmerced`. |
| SHA-256 | `06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb`: the mirror's published LFS id, checked by `cnndemo data` before unpacking. |
| mirror's card | marked **CC0-1.0**; says "Redistributed from [the homepage] without modification", and refers to the USGS National Map terms. |
| USGS terms | The National Map FAQ: data are "free and in the public domain", with "no restrictions". Requested credit: "Map services and data available from U.S. Geological Survey, National Geospatial Program." |
| citation | Yang & Newsam, ACM SIGSPATIAL 2010 (from the plan; to confirm against the homepage's own request). |

**Recommendation:** treat the images as public domain, credit the USGS with
the wording above and cite Yang & Newsam. **Recheck the homepage before
Stage 5** bundles any image.

## 2. The data

- **2,100 images in 21 classes of 100**, as documented.
- **44 are not exactly 256 × 256** (from 242 to 257 pixels on a side; 10 of
  them are overpasses). They are resized to 256 × 256 on loading.
- **Decoding is cheap:** all 2,100 TIFFs in 2.3 s, about 1 ms each. Loading
  is not a cost worth optimizing.

## 3. Duplicates, and the split

**Method** (`data.py`):

1. an exact hash of the decoded pixels;
2. a 64-bit difference hash, keeping every pair within 10 bits: 228
   candidate pairs;
3. a pixel correlation, on 64 × 64 grey thumbnails, of at least 0.8.

**Step 3 matters.** The low-bit hash matches across classes were false
alarms: low-contrast scenes with similar hashes and a pixel correlation of
only about 0.3–0.4. With step 3, **45 pairs remain**, all within a class.
On a contact sheet they are:

- **one exact copy**: `airplane01` = `airplane02`;
- **neighbouring tiles of the same beach**: `beach85`–`beach92`, where the
  people on the sand differ;
- **segments of the same runways**, for example `runway41` and `runway48`.

**The split:** the linked images form **14 groups**
([`splits/linked.txt`](../splits/linked.txt)), and each group is kept on one
side of the split. The split is stratified, 60 / 20 / 20 per class from seed
0: **1,260 / 420 / 420**. `cnndemo data` asserts both properties, and
`tests/test_data.py` checks them again.

**Caveat:** neighbouring tiles that are not similar enough to link (other
segments of the same airport, the same neighbourhood) still straddle the
split. The dataset has no location metadata, so this cannot be fixed. The
literature uses random splits, so our numbers stay comparable.

**Not done:** comparing with torchgeo's published split. Its three text
files (36 KB in all, on the same mirror) have byte sizes in the proportions
60 / 20 / 20, but **they were not downloaded**: ask first, if wanted.

## 4. The original ResNet-18 on aerial scenes

The unmodified ImageNet model, on the 420 test images at 224, gives its top-1
ImageNet class for each image. Most common answers per land-use class, with
counts out of 20:

| land use | the original model says |
| --- | --- |
| airplane | sundial (4), park bench (2), aircraft carrier (2) |
| harbor | accordion (4), carpenter's kit (2), scoreboard (2) |
| storage tanks | hard disc (4), rain barrel (2), chime (1) |
| parking lot | scoreboard (5), remote control (2), abacus (2) |
| forest | cliff (4), coral reef (3), valley (3) |
| river | valley (4), cliff (3), volcano (2) |
| chaparral | shower curtain (8), poncho (7), velvet (3) |

The full table is in `stage0.json`. **The plan expected recognizable
answers** on airplanes, harbors and parking lots (PLAN §3, §5.6). **It does
not get them:** seen from directly above, at this scale, the objects look
nothing like ImageNet's photographs of them. That is itself a good lesson in
how far ImageNet's features transfer, and it is the case study's point:
the features are useful, but the head is not.

**Consequence for §5.6:** forgetting measured on UC Merced images says
little, because the original answers are already near-random there. **The
everyday photos carry the forgetting demonstration.**

## 5. Accuracy

Test accuracy on the 420 test images, with the binomial standard error:

| set-up | size | epochs | test accuracy | device |
| --- | ---: | ---: | ---: | --- |
| from scratch | 128 | 30 | **87.1 ± 1.6%** | mps |
| linear probe (logistic regression, C = 0.1) | 128 | — | 92.6 ± 1.3% | CPU |
| linear probe (logistic regression, C = 0.1) | 224 | — | **93.6 ± 1.2%** | CPU |
| full fine-tune, 5-epoch schedule (the in-class recipe) | 128 | 5 | 95.7 ± 1.0% | CPU |
| full fine-tune, 15-epoch schedule | 128 | 15 | 96.9 ± 0.8% | mps |
| full fine-tune, 15-epoch schedule | 224 | 15 | **97.4 ± 0.8%** | mps |

**Training set-up:** AdamW with a one-cycle schedule, peak learning rate
3e-4, batch 32. Augmentation is a random 80–100% crop and the 8 symmetries
of the square. Images are resized whole to S × S, with no crop at
evaluation.

**Learning rate:** after 5 epochs at 128, validation accuracy was 95.7%
(1e-4), 96.4% (3e-4) and 95.5% (1e-3), all within one standard error of each
other. 3e-4 learned fastest early.

## 6. How many epochs?

With a 15-epoch schedule, validation accuracy plateaus **after about 10
epochs**, at both sizes: 97.1% at 128 and 98.1% at 224. But the plateau
follows the schedule's decay, not the epoch count: a **5-epoch schedule**
ends at 96.4–96.9% validation (two runs), and 95.7% test, within about one standard
error of the 15-epoch result. **Five epochs is enough for class; 15 for the
published model.**

**128 against 224:** 96.9 ± 0.8% against 97.4 ± 0.8%. The difference is
inside the error bars, while 224 costs three times as long per epoch (41 s
against 13 s on mps). E-C will decide S with 3 seeds; for now, **128 in
class**. 224 remains the likely size for the published model, because the
ImageNet head was trained at 224.

## 7. Time

On this laptop:

| step | CPU | mps |
| --- | ---: | ---: |
| probe feature pass, all 2,100 images, at 128 | 33 s | — |
| probe feature pass, all 2,100 images, at 224 | 54–58 s | — |
| logistic-regression fit | 0.2 s | — |
| one epoch of full fine-tuning at 128 (1,260 images) | 36 s | 13 s |
| one epoch of full fine-tuning at 224 | — | 41 s |
| **the in-class recipe**: probe at 224, then 5 epochs at 128 | **about 1 + 3.5 min** | — |

These are 8–18% slower than PLAN §6.1's estimates, which were measured
on random tensors without data handling.

**Slower laptops: NOT measured.** The plan's stand-in, limiting PyTorch to 4
or 2 CPU threads, does not slow this machine down. One training batch takes
0.84–0.91 s at 2 to 8 threads, and 1.04 s at 1 thread: on this Apple-silicon
build, convolution does not scale with PyTorch's thread count. The
`slow_threads` entry in `stage0.json` is kept only as the record of that
failed attempt. **A real timing needs a real machine**: an older Intel or a
low-end laptop, running

    uv run python notes/stage0.py recipe

## 8. Published numbers

| set-up | PLAN §3 quotes | measured here |
| --- | --- | --- |
| ImageNet CNN features, then a linear classifier | ≈ 91–93% (Penatti et al., CVPRW 2015) | 93.6 ± 1.2% (ResNet-18, logistic regression) |
| fine-tuned CNNs | ≈ 97–99% | 97.4 ± 0.8% |

**The published values are still unverified.** The paper's PDF could not be
read here: CVF's server refuses automated fetches, and the repository copy's
text is in an encoded font. The paper is Penatti, Nogueira & dos Santos,
CVPRW 2015, pp. 44–51, doi:10.1109/CVPRW.2015.7301382. Its UC Merced table
needs checking by eye. The measured values fall in the quoted ranges, but
the protocols differ: the paper used cross-validation over folds, and these
numbers come from one fixed split.

## 9. What this changes in the plan

1. **Source:** the dataset comes from the Hugging Face mirror, with the
   checksum; the homepage is checked again before Stage 5.
2. **§5.6, the ImageNet head:** on aerial scenes it already gives
   near-random answers, so **forgetting is measured on the everyday
   photos**. The original model's answers on UC Merced stay in
   `metrics.json` as a lesson in transfer, not as a forgetting measure.
3. **§6.1 and §9, the in-class choice:** option **(b)**, the probe and then
   a 5-epoch fine-tune at 128, takes about 5 minutes here and gives 95.7%.
   It still needs a real timing on a slower machine before it is final.
4. **Training recipe for Stage 1:** AdamW with a one-cycle schedule, peak
   3e-4, batch 32; 15 epochs for the record, 5 in class.
5. **The gate** ("proceed only if the published numbers are matched"):
   matched in range, **pending a check of Penatti et al.'s table**.
