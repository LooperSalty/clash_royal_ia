"""The red level plate that marks an enemy unit."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from brain.vision import red_badge  # noqa: E402

BOX = (300, 500, 380, 600)


def frame(colour, x, y, size=26, width=1080):
    pixels = np.full((width * 16 // 9, width, 3), (150, 200, 230), np.uint8)
    pixels[y:y + size, x:x + size] = colour
    return pixels


def test_a_red_plate_over_the_unit_marks_an_enemy():
    assert red_badge(frame((205, 30, 70), 325, 470), BOX)
    assert not red_badge(frame((60, 150, 235), 325, 470), BOX)          # ours is blue
    assert not red_badge(frame((205, 30, 70), 420, 470), BOX)           # the neighbour's
    assert not red_badge(frame((205, 30, 70), 310, 470, size=60), BOX)  # a health bar or an effect


def test_it_follows_the_size_of_the_frame():
    assert red_badge(frame((205, 30, 70), 162, 235, size=13, width=540), tuple(v / 2 for v in BOX))
