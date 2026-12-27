"""The hand of the Hog 2.6 account, on frames of its match of 2026-12-26."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]
pytest.importorskip("clashroyalebuildabot")

from clashroyalebuildabot.namespaces.cards import Cards  # noqa: E402
from hand_reader import HandReader, extra_pictures  # noqa: E402

DECK = [Cards.HOG_RIDER, Cards.MUSKETEER, Cards.CANNON, Cards.FIREBALL,
        Cards.BARBARIAN_BARREL, Cards.ICE_GOLEM, Cards.ICE_SPIRIT, Cards.SKELETONS]
# next card, then the four slots, read by eye
HANDS = {
    "0003_94": ["barbarian_barrel", "cannon", "hog_rider", "musketeer", "fireball"],
    "0040_58": ["fireball", "musketeer", "hog_rider", "barbarian_barrel", "ice_golem"],
    "0044_52": ["ice_spirit", "fireball", "hog_rider", "barbarian_barrel", "ice_golem"],
    "0053_33": ["cannon", "fireball", "hog_rider", "blank", "ice_spirit"],
    "0062_22": ["musketeer", "fireball", "hog_rider", "cannon", "skeletons"],
    "0085_20": ["skeletons", "fireball", "hog_rider", "ice_spirit", "barbarian_barrel"],
    "0092_31": ["musketeer", "fireball", "hog_rider", "skeletons", "barbarian_barrel"],
}


@pytest.mark.parametrize("frame", HANDS)
def test_other_illustrations_of_a_card_are_that_card(frame):
    screen = Image.new("RGB", (368, 652))
    screen.paste(Image.open(ROOT / "tests" / "fixtures" / f"hand_{frame}.png"), (0, 530))
    cards, _ready = HandReader(list(DECK)).run(screen)
    assert [card.name for card in cards] == HANDS[frame]


def test_a_picture_belongs_to_one_card_only():
    assert [p.stem for p in extra_pictures("musketeer")] == ["musketeer_helmet"]
    assert [p.stem for p in extra_pictures("skeletons")] == ["skeletons_ev1", "skeletons_evolved"]
    assert extra_pictures("ice") == []
