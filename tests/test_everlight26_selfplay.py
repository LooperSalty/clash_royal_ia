"""The arithmetic of the self-play stage: who gets what credit, which decks come back."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("torch")
if not (ROOT / "vendor" / "FirstLight_CR_delay").is_dir() or not (ROOT / "vendor" / "kata_kit").is_dir():
    pytest.skip("needs the vendored engines", allow_module_level=True)

from arena.everlight26 import table  # noqa: E402


@pytest.fixture(scope="module")
def selfplay():
    from arena.everlight26 import selfplay
    return selfplay


def test_credit_of_a_sure_win_flows_back_to_every_decision(selfplay):
    reward = np.array([[0.0], [0.0], [1.0]])
    gain = selfplay.advantages(reward, np.zeros((3, 1)), np.array([[0], [0], [1]], bool), np.ones((3, 1), bool), np.array([9.0]))
    keep = selfplay.GAMMA * selfplay.LAMBDA
    assert gain[:, 0] == pytest.approx([keep ** 2, keep, 1.0])        # nothing leaks in from after the end


def test_steps_between_two_games_carry_nothing(selfplay):
    reward, value = np.array([[1.0], [5.0], [0.0]]), np.array([[0.0], [7.0], [0.5]])
    done, valid = np.array([[1], [0], [0]], bool), np.array([[1], [0], [1]], bool)
    gain = selfplay.advantages(reward, value, done, valid, np.array([0.5]))
    assert gain[0, 0] == 1.0 and gain[1, 0] == 0.0
    assert gain[2, 0] == pytest.approx(selfplay.GAMMA * 0.5 - 0.5)


def test_the_decks_that_beat_us_come_back_more_often():
    weights = table.draw_weights([0.0, 0.5, 1.0])
    assert weights.sum() == pytest.approx(1.0)
    assert weights[0] > weights[1] > weights[2] > 0.05


def test_the_tower_lead_counts_life_and_fallen_towers():
    towers = {(side, key): (100, 1.0) for side in ("mine", "enemy") for key in ("left", "right", "king")}
    assert table.lead_of(NS(towers=towers)) == 0.0
    hurt = {**towers, ("enemy", "left"): (50, 0.5)}
    fallen = {**towers, ("enemy", "left"): (0, 0.0)}
    assert table.lead_of(NS(towers=hurt)) == pytest.approx(0.5 / 6)
    assert table.lead_of(NS(towers=fallen)) == pytest.approx(2 / 6)


def test_only_the_exact_deck_counts_whatever_its_forms():
    from arena.everlight26.find_games import HOG, sides
    deck = lambda cards: [dict(card_key=c, level=16) for c in cards]  # noqa: E731
    hog = sorted(HOG - {"cannon"}) + ["cannon-ev1"]
    battle = dict(team=dict(crowns=1, players=[dict(deck=deck(hog), elixir_leaked=1.5)]),
                  opponent=dict(crowns=0, players=[dict(deck=deck(sorted(HOG - {"cannon"}) + ["tesla"]))]))
    assert [(r["side"], r["won"], r["leak"]) for r in sides("t", "f", "pathOfLegend", battle)] == [("team", True, 1.5)]


def test_a_blend_goes_part_of_the_way():
    import torch
    from arena.everlight26.blend import between
    out = between(dict(w=torch.tensor([0.0, 1.0]), n=torch.tensor(3)), dict(w=torch.tensor([1.0, 1.0]), n=torch.tensor(9)), 0.15)
    assert out["w"].tolist() == pytest.approx([0.15, 1.0]) and int(out["n"]) == 3
