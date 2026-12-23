"""Stage 4's record: the numbers the executed notebook printed -> notes/stage4.json.

Run the notebook first (CNNDEMO_NOTEBOOK=1 uv run pytest tests/test_notebook.py
writes runs/notebook-executed.ipynb), then: uv run python notes/stage4.py
"""

import json
import platform
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
nb = nbformat.read(ROOT / "runs" / "notebook-executed.ipynb", as_version=4)
text = "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code"
                 for o in c.get("outputs", []) if o.get("output_type") == "stream")


def num(pattern: str) -> list[float]:
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"not in the notebook's output: {pattern}")
    return [int(v) if (v := g.replace(",", "")).isdigit() else float(v) for g in m.groups()]


probe = num(r"linear probe: test accuracy ([\d.]+) ± ([\d.]+)")
ft = num(r"full fine-tune: test accuracy ([\d.]+) ± ([\d.]+)")
epochs = [float(x) for x in re.findall(r"epoch +\d+ +([\d.]+) s", text)]
record = {
    "about": "Stage 4: what notebooks/finetune.ipynb printed when run end to end "
             "(tests/test_notebook.py), extracted by notes/stage4.py.",
    "device": re.search(r"device: (\w+)", text).group(1),
    "machine": platform.machine(), "mac": platform.mac_ver()[0],
    "parameters": {"resnet18": num(r"parameters: ([\d,]+) in all, ([\d,]+) in the last layer")[0],
                   "imagenet_fc": num(r"parameters: ([\d,]+) in all, ([\d,]+) in the last layer")[1],
                   "with_21_class_fc": num(r"parameters: ([\d,]+) in all, ([\d,]+) of them new")[0],
                   "new_fc": num(r"parameters: ([\d,]+) in all, ([\d,]+) of them new")[1]},
    "probe_224": {"test": probe[0], "test_se": probe[1],
                  "seconds": num(r"probe: C=[\d.]+, val [\d.]+, features [\d.]+ s, in all ([\d.]+) s")[0]},
    "finetune_128_5_epochs": {"test": ft[0], "test_se": ft[1], "epoch_seconds": epochs,
                              "training_seconds": round(sum(epochs), 1)},
    "imagenet_unchanged_percent": num(r"unchanged by your fine-tuning: ([\d.]+)% of test images")[0],
    "onnx_mb": num(r"my-model\.onnx: ([\d.]+) MB")[0],
}
(ROOT / "notes" / "stage4.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
