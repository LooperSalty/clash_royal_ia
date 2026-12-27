"""The FirstLight 2.6 strategy with the real model: live state in, a Plan and a log out."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")):
    if path not in sys.path:
        sys.path.insert(0, path)

pytest.importorskip("torch")
pytest.importorskip("royalesim")

from firstlight_live_strategy import CHECKPOINT, FirstLight26Strategy  # noqa: E402

if not (ROOT / CHECKPOINT).exists():
    pytest.skip("FirstLight checkpoint missing", allow_module_level=True)


def unit(name, x, y):
    return NS(unit=NS(name=name), position=NS(tile_x=x, tile_y=y, conf=0.9))


def state():
    number = NS(number=1.0)
    hand = ("hog_rider", "musketeer", "cannon", "ice_golem")
    return NS(cards=[NS(name=n) for n in ("skeletons", *hand)], ready=[0, 1, 2, 3],
              allies=[unit("cannon", 8, 9)], enemies=[unit("hog_rider", 3, 17)],
              numbers=NS(elixir=NS(number=7), left_enemy_princess_hp=number,
                         right_enemy_princess_hp=number, left_ally_princess_hp=number,
                         right_ally_princess_hp=number))


@pytest.fixture(scope="module")
def built():
    lines = []
    return FirstLight26Strategy(log=lines.append), lines


def test_plan_and_log(built):
    strategy, lines = built
    strategy.start_match(100.0)
    plan = strategy.decide(state(), 110.0)
    assert plan.phase in ("wait", "firstlight26")
    if plan.card is not None:
        assert plan.card == state().cards[plan.slot + 1].name
        assert 0 <= plan.tile[0] < 18 and 0 <= plan.tile[1] < 32
    assert plan.reason == lines[-1]
    for part in ("p_act=", "value=", "hog_rider@(3,17)", "cannon@(8,9)"):
        assert part in plan.reason


def test_cadence_history_and_reset(built):
    strategy, lines = built
    strategy.start_match(200.0)
    strategy.decide(state(), 201.0)
    count = len(lines)
    assert strategy.decide(state(), 201.1).card is None and len(lines) == count
    strategy.played("musketeer", (4, 10), 202.0)
    assert strategy._history == [(40, 0, "musketeer", 0, 4, 10)]
    strategy.decide(state(), 203.0)
    assert len(lines) == count + 1
    strategy.start_match(300.0)
    assert strategy._history == []


def test_elixir_read_as_zero_while_a_card_is_paid(built):
    strategy, _lines = built
    strategy.start_match(400.0)
    assert strategy._own_elixir(7.0) == 7.0
    strategy.played("musketeer", (4, 10), 401.0)
    assert strategy._own_elixir(0.0) == 3.0
    assert strategy._own_elixir(0.0) == 0.0          # nothing was played: believed


def test_wrong_deck_is_loud():
    with pytest.raises(ValueError, match="Hog 2.6"):
        FirstLight26Strategy(deck_names=["knight"] * 8)
