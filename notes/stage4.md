# Stage 4 — the student case study

22 December 2026, on the instructor's laptop (Apple M1 Max, macOS 15.3.2),
on the Apple GPU. The numbers are in [`stage4.json`](stage4.json), written by
[`stage4.py`](stage4.py) from the notebook as `tests/test_notebook.py`
executed it.

**Summary.** `notebooks/finetune.ipynb` runs end to end in about 2 minutes
on the GPU: the test passes (`CNNDEMO_NOTEBOOK=1 uv run pytest
tests/test_notebook.py`, 122 s including the kernel's start). The student's
linear probe reproduces the instructor's exactly (0.936 ± 0.012; it is
deterministic). The 5-epoch fine-tune at 128 gives 0.955 ± 0.010, as
`cnndemo bench` did, against 0.974 for the instructor's longer runs. The
optional last section exports the student's model, and the demo page loads
and runs it.

## 1. What was built

| | |
| --- | --- |
| `notebooks/finetune.ipynb` | 25 cells, committed **without outputs**, US spelling. The PLAN's seven steps: the data; ResNet-18's `fc` layer and its replacement, with parameter counts; the linear probe at 224; 5 epochs of full fine-tuning at 128; the confusion matrix and the commonest mistakes; the student's results against `published/metrics.json`, with error bars; and, added, **what fine-tuning did to the ImageNet head** (agreement with the original network on the test images, against the published model's). The optional homework exports the model for the browser. |
| `export.to_onnx` | the ONNX export, factored out of `export()` so the notebook uses the same code. It moves the model to the CPU first (a model trained on `mps` otherwise fails to export). The published model re-exports byte-identically (the manifest is unchanged). |
| the demo page | **Your own model**: an `.onnx` file input. It checks the interface (input `pixels`, a 21-class `landuse` output), swaps the session, says "your model (name)" in the status line, and turns off the self-test, whose probes are the published model's. A model without the ImageNet output is accepted. Reload to return. |
| `tests/test_notebook.py` | runs the notebook with nbclient and checks it printed both accuracies and wrote `runs/my-model.onnx`; opt-in (`CNNDEMO_NOTEBOOK=1`), because it trains for real |
| dependencies | jupyterlab and matplotlib (instructor's choice, 22 December); nbclient in the dev group. They add about 59 MiB to a student's download (270 MiB of macOS wheels in `uv.lock`, against 211 before); `.venv` is now 1.2 GB. |

## 2. What the run printed

| | |
| --- | --- |
| parameters | 11,689,512 for torchvision's ResNet-18, 513,000 in its `fc`; 11,187,285 with the 21-class layer, 10,773 of them new |
| linear probe, 224 | 0.936 ± 0.012, 16.3 s on the GPU |
| full fine-tune, 128, 5 epochs | 0.955 ± 0.010; 12.7–13.4 s per epoch, 64.9 s of training |
| commonest mistakes | buildings taken for dense residential, 3 of 20; runway for harbor, 2 of 20 |
| ImageNet answers unchanged | 2.6% of test images, against the published model's 1.0% |
| the exported model | 46.8 MB, the same interface as the published one |

The page, with that model loaded: the airplane test image is "airplane
91.8%", and the ImageNet head says "wing, airliner, warplane", closer to the
original network than the published model's "nail". A shorter fine-tune
forgets less, which matches the 2.6% against 1.0%.

## 3. Notes

- **The kernel outlived the test once.** After a passing run, its
  ipykernel process kept running (a quarter of one core, in PyTorch's CPU
  convolutions) and held the shell open, until it was stopped by hand. Not
  reproduced or explained yet; if it recurs, shut the kernel down explicitly
  in the test.
- **Not yet measured:** the notebook on a student's laptop, and on the CPU
  alone. `cnndemo bench` times the same recipe (PLAN §9), so it is the
  reference.
