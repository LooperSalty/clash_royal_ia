"""A unit under its deploy clock is named by what stands there a second later."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_deploy_dataset import name_units, paste_clock, without_splashes  # noqa: E402
from build_real_dataset import class_ids  # noqa: E402

_IDS = {name: i for i, name in class_ids()[0].items()}
VALKYRIE, ARCHER, KNIGHT = _IDS["valkyrie"], _IDS["archer"], _IDS["knight"]
CLOCK = (340, 590, 0.9, True)                     # on the feet of a unit at x 300-380, y 500-600
PLATE = (325, 470, 26, 26)


def rows(*units):
    return np.array([[x, 500, x + 80, 600, conf, cls] for cls, conf, x in units], float).reshape(-1, 6)


def test_the_next_frame_names_the_unit_under_the_clock():
    named, under = name_units(rows((ARCHER, 0.4, 300)), [CLOCK], [PLATE], rows((VALKYRIE, 0.9, 310)), [PLATE])
    assert [(int(r[5]), r[4]) for r in named] == [(VALKYRIE, 1.0)] and [c for c, _ in under] == [VALKYRIE]


def test_no_name_without_a_single_sure_answer():
    now = rows((ARCHER, 0.4, 300))
    assert name_units(now, [CLOCK], [PLATE], rows((VALKYRIE, 0.5, 310)), [PLATE]) is None       # unsure
    assert name_units(now, [CLOCK], [PLATE], rows((VALKYRIE, 0.9, 310)), []) is None             # one of ours
    assert name_units(rows((ARCHER, 0.8, 300)), [CLOCK], [PLATE], rows((VALKYRIE, 0.9, 310)), [PLATE]) is None
    assert name_units(rows((ARCHER, 0.4, 340)), [CLOCK], [PLATE], rows((VALKYRIE, 0.9, 310)), [PLATE]) is None
    two = rows((VALKYRIE, 0.9, 310), (KNIGHT, 0.9, 400))
    assert name_units(now, [CLOCK], [PLATE], two, [PLATE, (425, 470, 26, 26)]) is None


def test_a_faint_reading_that_is_no_card_of_the_match_is_a_splash():
    kept, splashes = without_splashes(rows((ARCHER, 0.4, 600), (KNIGHT, 0.4, 800)), [], {KNIGHT})
    assert [int(r[5]) for r in kept] == [KNIGHT] and splashes == 1
    kept, splashes = without_splashes(rows((ARCHER, 0.4, 300)), [PLATE], {KNIGHT})
    assert len(kept) == 1 and splashes == 0                                    # a plate: somebody is there


def test_a_clock_pasted_at_the_edge_stays_inside():
    image = np.zeros((896, 568, 3), np.uint8)
    picture = (np.full((40, 40, 3), 200, np.uint8), np.ones((40, 40, 1), np.float32))
    assert paste_clock(image, picture, 5, 890).sum() > 0 and image.sum() == 0
