"""Which boxes of an unlabelled match become labels, and how foreign classes map to ours."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_external_dataset import agreed, class_map, frame_labels, still_spots  # noqa: E402

KNIGHT, ARCHER = 1, 2


def at(x, cls=KNIGHT, conf=0.9):
    return ((x, 300, x + 40, 350), cls, conf)


def test_a_faint_box_needs_a_sure_neighbour():
    frames = [[at(100), at(300, ARCHER)], [at(104, conf=0.15), at(300, ARCHER), at(400, conf=0.15)]]
    assert [c for c, _ in frame_labels(frames, 1, set())] == [KNIGHT, ARCHER]


def test_a_doubtful_frame_is_left_out():
    sure = [at(100), at(300, ARCHER)]
    assert frame_labels([sure + [at(400, conf=0.3)]], 0, set()) is not None
    assert frame_labels([sure + [at(400, conf=0.3), at(450, conf=0.3)]], 0, set()) is None


def test_a_walker_that_never_moves_is_scenery():
    frames = [[at(100), at(200 + 20 * i), at(400 - 20 * i, ARCHER)] for i in range(10)]
    still = still_spots(frames, movers=lambda cls: True)
    assert len(still) == 1
    assert [b[0] for _, b in frame_labels(frames, 3, still)] == [260, 340]


def test_unknown_forms_become_the_base_card_and_unknown_cards_stay_unknown():
    ours = {0: "knight", 1: "knight-evolution", 2: "pekka"}
    assert class_map(["knight-evolution", "knight-hero", "pekka-evolution", "berserker"], ours) == {
        0: 1, 1: 0, 2: 2, 3: None}


def test_a_unit_only_the_second_detector_sees_rules_the_frame_out():
    labels = [(KNIGHT, at(100)[0])]
    assert agreed(labels, [at(105)]) and agreed(labels, [at(400, conf=0.4)])
    assert not agreed(labels, [at(105, ARCHER)]) and not agreed(labels, [at(105), at(400)])
