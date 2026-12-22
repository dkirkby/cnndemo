"""The exported graph: its preprocessing, and the golden probes (PLAN 5.1, 5.5).

The last two tests need published/model.onnx (`cnndemo export`) and the data
(`cnndemo data`); they skip without them.
"""

import copy
import json

import numpy as np
import pytest
import torch

from cnndemo import data, train as T
from cnndemo import export as E
from cnndemo.model import TwoHead

READY = E.MODEL.exists() and E.GOLDEN.exists() and data.IMAGES.exists()
ready = pytest.mark.skipif(not READY, reason="needs `cnndemo export` and the data")


@pytest.mark.parametrize("shape", [(3, 3, 256, 256), (1, 3, 256, 200), (2, 3, 128, 128)])
def test_wrapper_equals_the_training_evaluation_path(shape):
    torch.manual_seed(0)
    m = TwoHead(pretrained=False).eval()
    x = torch.randint(0, 256, shape, dtype=torch.uint8)
    with torch.no_grad():
        a, b = E.Exported(m, 224)(x)
    la, ib = T.predict_both(m, x, 224, "cpu")
    assert torch.equal(a, la) and torch.equal(b, ib)


@ready
def test_onnx_matches_the_golden_probes():
    s = E.session()
    golden = json.loads(E.GOLDEN.read_text())
    assert E.check_probes(lambda x: s.run(None, {"pixels": x.numpy()}), golden) == []


@ready
def test_a_logit_off_by_more_than_the_tolerance_is_caught():
    s = E.session()
    golden = json.loads(E.GOLDEN.read_text())
    bad = copy.deepcopy(golden)
    bad["probes"][3]["imagenet"][500] += 2 * golden["tolerance"]
    found = E.check_probes(lambda x: s.run(None, {"pixels": x.numpy()}), bad)
    assert len(found) == 1 and found[0].startswith(golden["probes"][3]["name"])
