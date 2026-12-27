"""Which recorded frames may teach the detector, and with what labels."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_plate_dataset import frame_units  # noqa: E402

HOG, WIZARD, KNIGHT = 1, 2, 3
UNITS = {HOG, WIZARD, KNIGHT}
PLATE = [(325, 470, 26, 26)]                      # over a unit at x 300-380, y 500-600
NONE = np.zeros((0, 6))


def row(cls, conf, x=300):
    return np.array([[x, 500, x + 80, 600, conf, cls]], float)


def test_a_faint_unit_is_proved_by_its_plate():
    found, hard = frame_units(row(HOG, 0.08), NONE, PLATE, {HOG}, UNITS)
    assert [c for c, _ in found] == [HOG] and hard == 1


def test_its_name_is_a_card_the_opponent_plays():
    both = np.concatenate([row(WIZARD, 0.15), row(HOG, 0.08)])
    found, _hard = frame_units(both, NONE, PLATE, {HOG}, UNITS)
    assert [c for c, _ in found] == [HOG]


def test_a_frame_with_something_unexplained_is_refused():
    assert frame_units(NONE, NONE, PLATE, {HOG}, UNITS) == "plate without a unit"
    assert frame_units(row(WIZARD, 0.9), NONE, PLATE, {HOG}, UNITS) == "name unseen elsewhere"
    assert frame_units(row(KNIGHT, 0.3, x=600), NONE, [], {HOG}, UNITS) == "doubt"


def test_the_helper_adds_what_the_detector_forgot():
    found, hard = frame_units(row(KNIGHT, 0.9, x=600), row(HOG, 0.8), PLATE, {HOG}, UNITS)
    assert sorted(c for c, _ in found) == [HOG, KNIGHT] and hard == 0
