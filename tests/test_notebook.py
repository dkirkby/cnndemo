"""Stage 4: the student notebook runs end to end (PLAN Stage 4).

It trains for real (a few minutes on an Apple GPU), so it runs only when
asked: CNNDEMO_NOTEBOOK=1 uv run pytest tests/test_notebook.py
"""

import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from cnndemo import data
from cnndemo.model import weights_path

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not os.environ.get("CNNDEMO_NOTEBOOK") or not data.IMAGES.exists() or not weights_path().exists(),
    reason="set CNNDEMO_NOTEBOOK=1, with the data and weights present")


def test_notebook_runs(tmp_path):
    nb = nbformat.read(ROOT / "notebooks" / "finetune.ipynb", as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    text = "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code"
                     for o in c.get("outputs", []))
    assert "linear probe: test accuracy" in text and "full fine-tune: test accuracy" in text
    assert (ROOT / "runs" / "my-model.onnx").exists()
    nbformat.write(nb, tmp_path / "executed.ipynb")
    (ROOT / "runs" / "notebook-executed.ipynb").write_bytes((tmp_path / "executed.ipynb").read_bytes())
