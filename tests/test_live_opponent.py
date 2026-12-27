"""Training against the decks the bot actually meets on ladder.

The `meta` pool is Path of Legends: top-ladder decks. Measured on 116 live
matches at 600-1100 trophies (2026-10-27), the losses cluster on cards that
pool barely holds - Lumberjack (65% of matches lost, 0 decks of 204),
Elite Barbarians (63%, 0 decks), Wizard (67%, 5 decks), P.E.K.K.A (78%,
9 decks). `live` is a scripted opponent like `meta`, drawing from decks
rebuilt from the units the runner logged in those matches, lost ones
weighted up.
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

from build_live_decks import deck_from_units                     # noqa: E402
from sim.gamedata import load_gamedata                           # noqa: E402
from sim.meta_decks import live_deck_pool                        # noqa: E402

CARDS = load_gamedata(11)
STARTER = ["knight", "archer", "minions", "arrows", "fireball", "giant", "musketeer", "minipekka"]


def test_units_become_simulator_cards_padded_with_spells():
    deck = deck_from_units(Counter({"lumberjack": 30, "elite_barbarian": 20, "skeleton": 9}), CARDS)
    assert len(deck) == 8 and len(set(deck)) == 8
    assert {"axe_man", "angry_barbarians", "skeletons"} <= set(deck)
    assert "fireball" in deck                                   # spells are never seen as units
    assert all(CARDS.get(card) is not None for card in deck)


def test_a_unit_seen_in_a_frame_or_two_is_a_misread_not_a_card():
    deck = deck_from_units(Counter({"pekka": 25, "wizard": 1}), CARDS)
    assert "pekka" in deck and "wizard" not in deck


def test_the_pool_keeps_repeats_as_weight_and_drops_unbuildable_decks(tmp_path):
    good = ["axe_man", "angry_barbarians", "skeletons", "fireball", "arrows", "zap", "knight", "archer"]
    path = tmp_path / "live_decks.json"
    path.write_text(json.dumps({"decks": [good, good, good[:7] + ["not_a_card"]]}), encoding="utf-8")
    pool = live_deck_pool(CARDS, path)
    assert [deck for _name, _style, deck in pool] == [good, good]
