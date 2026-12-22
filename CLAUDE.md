# Working in cnndemo

Fine-tuning a pretrained ResNet-18 on the UC Merced Land Use aerial images,
and running the result in a browser, offline. A case study for lecture 4 of
*Neural Networks and Deep Learning* (UCI). The lectures repo,
`../../lectures`, reads this repo's `published/` snapshot read-only.

## Status: Stage 0 done, see `notes/stage0.md`

`PLAN.md` is the design; **read it before writing anything**. Its §9
decisions are settled. `notes/stage0.md` records what Stage 0 measured and
where it changed the plan; where the two disagree, the notes are newer.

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
| `src/cnndemo/train.py` | preprocessing, augmentation, probe features, full fine-tune |
| `src/cnndemo/cli.py` | `uv run cnndemo data` (more commands from Stage 1) |
| `notes/stage0.py` | Stage 0's measurements → `notes/stage0.json` |
| `splits/` | train / val / test file lists, and `linked.txt`, the groups kept together |
| `tests/` | `uv run pytest` |
