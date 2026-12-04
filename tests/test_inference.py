import numpy as np
from PIL import Image

from inference import assess, build_result, prepare_inputs
from storage import read_data, save_data, total_points

CATS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def make(cat_scores, bin_scores):
    return build_result(CATS, np.array(cat_scores), ["O", "R"], np.array(bin_scores), "t")


def test_prepare_inputs_shapes():
    c, b = prepare_inputs(Image.new("RGB", (300, 200)))
    assert c.shape == (1, 224, 224, 3) and b.shape == (1, 160, 160, 3)
    assert c.dtype == np.float32


def test_ok():
    assert make([.9, .02, .02, .02, .02, .02], [.1, .9])["status"] == "ok"


def test_low():
    assert make([.5, .3, .1, .05, .03, .02], [.3, .7])["status"] == "low"


def test_conflict():
    assert make([.05, .05, .05, .05, .8, 0], [.9, .1])["status"] == "conflict"


def test_unsure():
    assert make([.3, .25, .2, .1, .1, .05], [.55, .45])["status"] == "unsure"


def test_trash_never_conflicts():
    assert assess({"category": "trash", "category_confidence": 90,
                   "binary_label": "O", "binary_confidence": 90}) == "ok"


def test_storage_roundtrip(tmp_path):
    p = tmp_path / "x.json"
    assert read_data(p) == []
    assert save_data(p, [{"user": "A", "points": 10}, {"user": "B", "points": "5"}, {"points": "bad"}])
    data = read_data(p)
    assert total_points(data) == 15
    assert total_points(data, "A") == 10
    p.write_text("not json")
    assert read_data(p) == []
