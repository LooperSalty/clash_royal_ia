"""Labels of the composed arena frames are the units one can see."""

import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_arena_dataset as build  # noqa: E402

SPRITE = Image.new("RGBA", (40, 50), (255, 0, 0, 255))
SCENE = Image.new("RGB", (build.W, build.H), (0, 80, 0))


def boxes(monkeypatch, items):
    monkeypatch.setattr(build, "place", lambda sprites, rng: items)
    monkeypatch.setattr(build, "OVERLAY_SHARE", 0.0)
    nothing = [Image.new("RGBA", (1, 1), (0, 0, 0, 0))]
    _image, lines = build.compose(SCENE, {}, nothing, nothing, {"royal-hog": 7}, random.Random(1))
    return [line.split() for line in lines]


def test_each_unit_of_a_pack_is_labelled(monkeypatch):
    found = boxes(monkeypatch, [("royal-hog", SPRITE, 100, 100), ("royal-hog", SPRITE, 120, 110)])
    assert [row[0] for row in found] == ["7", "7"]
    assert abs(float(found[1][3]) * build.W - 40) < 1.5


def test_a_unit_hidden_by_another_is_not(monkeypatch):
    assert len(boxes(monkeypatch, [("royal-hog", SPRITE, 100, 100), ("royal-hog", SPRITE, 102, 104)])) == 1


def test_a_frame_whose_labels_lack_a_unit_is_noticed():
    rows = np.array([[0.5, 0.5, 0.2, 0.2]])
    assert build._labelled((0.42, 0.42, 0.58, 0.58), rows)
    assert not build._labelled((0.1, 0.1, 0.2, 0.2), rows)
    assert not build._labelled((0.1, 0.1, 0.2, 0.2), np.zeros((0, 4)))
