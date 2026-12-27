"""The second detector only fills the gaps of the first."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from brain.vision import fill_gaps, one_name  # noqa: E402

NONE = np.zeros((0, 6), np.float32)
PACK = np.array([[0, 0, 100, 50, 0.6, 1]], np.float32)               # one box over a pack
INSIDE = np.array([[10, 5, 40, 45, 0.9, 2]], np.float32)
ELSEWHERE = np.array([[300, 300, 340, 350, 0.9, 2]], np.float32)


def test_only_what_the_main_detector_missed_is_added():
    both = fill_gaps(PACK, np.concatenate([INSIDE, ELSEWHERE]))
    assert both.tolist() == np.concatenate([PACK, ELSEWHERE]).tolist()


def test_either_detector_may_see_nothing():
    assert fill_gaps(NONE, ELSEWHERE).tolist() == ELSEWHERE.tolist()
    assert fill_gaps(PACK, NONE).tolist() == PACK.tolist()
    assert len(fill_gaps(NONE, NONE)) == 0


def test_a_unit_keeps_its_surest_name():
    twice = np.array([[0, 0, 40, 50, 0.40, 1], [1, 0, 41, 50, 0.43, 2], [30, 0, 70, 50, 0.30, 1]], np.float32)
    assert one_name(twice)[:, 5].tolist() == [2, 1]             # the third stands beside them
    assert len(one_name(NONE)) == 0
