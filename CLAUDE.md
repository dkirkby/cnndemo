# Working in cnndemo

Fine-tuning a pretrained ResNet-18 on the UC Merced Land Use aerial images,
and running the result in a browser, offline. A case study for lecture 4 of
*Neural Networks and Deep Learning* (UCI). The lectures repo,
`../../lectures`, reads this repo's `published/` snapshot read-only.

## Status: Stage 1 done (`notes/stage1.md`); Stage 2, export and verify, is next

`PLAN.md` is the design; **read it before writing anything**. Its §9
decisions are settled. `notes/stage0.md` and `notes/stage1.md` record what
each stage measured and where it changed the plan (Stage 1 chose S = 224);
where they disagree with the plan, the notes are newer.

## Standing constraints

- **Everything runs in the uv environment**: `uv run ...`. Never a bare
  `python`, never a pip install.
- **torch and torchvision stay pinned at the lectures repo's versions**
  (2.15.0 and 0.29.2), so the deck and this pipeline cannot disagree.
- **Ask before downloading any file**: name it, its source and its size.
  Approved so far: UC Merced (from the Hugging Face mirror, checked against
  its SHA-256 in `data.py`) and torchvision's ResNet-18 weights.
- **`data/` and `runs/` are never committed.** `splits/` is, and it is the
  contract: every stage, and every student, uses those exact files.
- **The 47 MB ONNX file is committed once**, at Stage 5, when final.
- **Every number quoted anywhere comes from a JSON file a script wrote**
  (`notes/stage0.json` now; `published/metrics.json` from Stage 1), never
  typed from memory.
- Commits only when the user asks, on `main`, ending with the attribution
  line the session gives. Push only when asked.

## Layout

| path | what |
| --- | --- |
| `src/cnndemo/data.py` | fetch, checksum, decode, duplicate survey, grouped split |
| `src/cnndemo/model.py` | `TwoHead`: ResNet-18 with the land-use head and the frozen ImageNet head |
| `src/cnndemo/train.py` | preprocessing, augmentation, the probe, full fine-tune / scratch |
| `src/cnndemo/experiments.py` | E-A to E-E, the published model, `published/metrics.json` |
| `src/cnndemo/cli.py` | `uv run cnndemo data / train / experiments / published / evaluate / all` |
| `notes/stage0.py` | Stage 0's measurements → `notes/stage0.json` (a record; not rerun by Stage 1) |
| `splits/` | train / val / test file lists, and `linked.txt`, the groups kept together |
| `runs/` | one cached JSON per training run, and the published checkpoint; delete a file to rerun it; never committed |
| `published/` | `metrics.json` and one CSV per experiment, assembled by `cnndemo evaluate` |
| `tests/` | `uv run pytest`; tests needing the ImageNet weights skip if they are not cached |

**The published model trains on CPU with
`torch.use_deterministic_algorithms(True)`** and is bit-reproducible: a clean
clone reproduced its checkpoint's SHA-256. **Experiments run on `mps`.** On
this laptop they repeated exactly too, but that is not guaranteed elsewhere,
so they are quoted as a mean and spread over 3 seeds, compared by paired
differences (`notes/stage1.md` §1, §8).
