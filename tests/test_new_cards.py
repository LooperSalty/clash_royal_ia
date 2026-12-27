"""The cards released after the detector's class list was published reach the bot."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]
pytest.importorskip("clashroyalebuildabot")

from brain.vision import NEW_CARDS, SPELL_CLASSES, _extra_units, _key  # noqa: E402
from enemy_elixir import card_cost  # noqa: E402

UNKNOWN_COST = {"minion-giant"}


@pytest.mark.parametrize("card", NEW_CARDS)
def test_a_new_card_is_a_unit_or_a_spell_with_a_cost(card):
    assert card in SPELL_CLASSES or _key(card) in {_key(name) for name in _extra_units()}
    assert card in UNKNOWN_COST or card_cost(card) > 0


def test_each_has_a_spare_place_of_its_own():
    assert len(set(NEW_CARDS.values())) == len(NEW_CARDS)
    assert all(place.startswith("pad_") for place in NEW_CARDS.values())


def test_the_model_knows_them():
    obs = pytest.importorskip("brain.firstlight_obs")
    for card in set(NEW_CARDS) - {"minion-giant"}:       # not in FirstLight's catalogue
        assert obs.card_id(card.replace("-", "_")) is not None, card
