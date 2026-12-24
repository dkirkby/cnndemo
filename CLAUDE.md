# Working in cnndemo

Fine-tuning a pretrained ResNet-18 on the UC Merced Land Use aerial images,
and running the result in a browser, offline. A case study for lecture 4 of
*Neural Networks and Deep Learning* (UCI). The lectures repo,
`../../lectures`, reads this repo's `published/` snapshot read-only.

## Status: published, v1.0.0 (`notes/stage5.md`); the demo is at https://dkirkby.github.io/cnndemo/

`PLAN.md` is the design; **read it before writing anything**. Its §9
decisions are settled. `notes/stage0.md` to `notes/stage4.md` record what
each stage measured and where it changed the plan (Stage 1 chose S = 224);
where they disagree with the plan, the notes are newer.

## Standing constraints

- **Everything runs in the uv environment**: `uv run ...`. Never a bare
  `python`, never a pip install.
- **torch and torchvision stay pinned at the lectures repo's versions**
  (2.15.0 and 0.29.2), so the deck and this pipeline cannot disagree. Python
  is pinned to 3.12 in `.python-version`. torch 2.15 has Mac wheels only for
  Apple silicon on macOS 14 or later, and none for Windows on ARM:
  `notebooks/README.md`, the students' setup page for Mac, Windows and
  Linux, says so. Windows and Linux are not tested yet. `.gitattributes`
  turns off line-ending conversion so a Windows checkout keeps the published
  hashes; split paths are always written with `/` (`data.survey`).
- **Ask before downloading any file**: name it, its source and its size.
  Approved so far: UC Merced (from the Hugging Face mirror, checked against
  its SHA-256 in `data.py`), torchvision's ResNet-18 weights (SHA-256 in
  `model.py`; `cnndemo data` asks before fetching them), and onnx,
  onnxruntime and onnxscript with their dependencies; the npm packages
  onnxruntime-web, vite, typescript and vitest with theirs (`frontend/`,
  22 December 2026); jupyterlab and matplotlib, and nbclient in the dev
  group, with their dependencies (Stage 4, 22 December 2026). No everyday
  photos yet: each needs approval.
- **`data/` and `runs/` are never committed.** `splits/` is, and it is the
  contract: every stage, and every student, uses those exact files.
- **The 47 MB ONNX file is committed once**, at Stage 5. A new one means a
  new commit of 47 MB in a public history: only for a real fix, and only
  when the user asks.
- **Every number quoted anywhere comes from a JSON file a script wrote**
  (`notes/stageN.json`, `published/metrics.json`, `published/manifest.json`), never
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
| `src/cnndemo/export.py` | the ONNX model (preprocessing in the graph), golden probes, manifest; `verify` |
| `src/cnndemo/samples.py` | the demo's 21 bundled PNGs (golden.json's whole-image probes) and the original model's top 5 for each |
| `notebooks/README.md` | the students' starting page: install git and uv, clone, `uv sync`, `cnndemo data`, open the notebook, on a Mac, Windows or Linux. Lecture 4's #ex-finetune slide links to it |
| `notebooks/finetune.ipynb` | the student case study (Stage 4), committed without outputs; `CNNDEMO_NOTEBOOK=1 uv run pytest tests/test_notebook.py` runs it end to end, then `notes/stage4.py` writes `notes/stage4.json` |
| `frontend/` | the browser demo: Vite + TypeScript + onnxruntime-web (WebAssembly only); `npm test` runs the golden probes in Node; `npm run record` writes `notes/stage3.json` |
| `src/cnndemo/bench.py` | `cnndemo bench`: times the in-class recipe on a laptop → `notes/bench/<model>-<date>.json` |
| `src/cnndemo/cli.py` | `uv run cnndemo data / train / experiments / published / evaluate / export / samples / verify / all / bench` |
| `notes/stage0.py`, `notes/stage2.py` | each stage's measurements → `notes/stageN.json` (records; not rerun by later stages) |
| `splits/` | train / val / test file lists, and `linked.txt`, the groups kept together |
| `runs/` | one cached JSON per training run, and the published checkpoint; delete a file to rerun it; never committed |
| `published/` | `metrics.json` and one CSV per experiment (`cnndemo evaluate`); `model.onnx` (committed at Stage 5; its SHA-256 is in `metrics.json`), `CREDITS.md`, `samples/`, `golden.json`, the class lists and `manifest.json` (`cnndemo export`) |
| `tests/` | `uv run pytest`; tests needing the ImageNet weights skip if they are not cached |

**The published model trains on CPU with
`torch.use_deterministic_algorithms(True)`** and is bit-reproducible: a clean
clone reproduced its checkpoint's SHA-256. **Experiments run on `mps`.** On
this laptop they repeated exactly too, but that is not guaranteed elsewhere,
so they are quoted as a mean and spread over 3 seeds, compared by paired
differences (`notes/stage1.md` §1, §8).
