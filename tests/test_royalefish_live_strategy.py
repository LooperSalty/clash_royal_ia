"""The RoyaleFish strategy: live state in, a Plan out (adapter faked)."""
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")):
    if path not in sys.path:
        sys.path.insert(0, path)

from royalefish_live_strategy import RoyaleFishLiveStrategy  # noqa: E402

DECK = ["hog_rider", "musketeer", "cannon", "fireball", "the_log", "ice_golem",
        "ice_spirit", "skeletons"]
FORMS = [0, 1, 0, 0, 0, 0, 0, 0]
ADAPTER = "brain.royalefish_adapter"


def state(hand=("hog_rider", "musketeer", "cannon", "fireball"), ready=(0, 1, 2, 3)):
    number = SimpleNamespace
    return SimpleNamespace(
        cards=[SimpleNamespace(name=n) for n in ("skeletons", *hand)],
        ready=list(ready), allies=[], enemies=[],
        numbers=SimpleNamespace(elixir=number(number=7),
                                left_enemy_princess_hp=number(number=1.0),
                                right_enemy_princess_hp=number(number=1.0),
                                left_ally_princess_hp=number(number=1.0),
                                right_ally_princess_hp=number(number=1.0)))


@pytest.fixture
def fake(monkeypatch):
    module = ModuleType(ADAPTER)
    module.answer, module.calls = (-1, 0), []
    module.load_model = lambda path, device="cpu": "model"
    module.build_v4_obs = lambda **kwargs: module.calls.append(kwargs) or kwargs
    module.act = lambda model, obs, device="cpu": module.answer
    monkeypatch.setitem(sys.modules, ADAPTER, module)
    return module


def strategy():
    built = RoyaleFishLiveStrategy("model.pt", DECK, FORMS)
    built.start_match(100.0)
    return built


def test_wait(fake):
    plan = strategy().decide(state(), 101.0)
    assert (plan.phase, plan.card, plan.tile) == ("wait", None, None)


def test_cell_is_our_tile_without_a_flip(fake):
    fake.answer = (1, 10 * 18 + 4)
    plan = strategy().decide(state(), 101.0)
    assert (plan.card, plan.slot, plan.tile) == ("musketeer", 1, (4, 10))


def test_river_row_troop_steps_back_but_spell_stays(fake):
    fake.answer = (0, 15 * 18 + 3)
    assert strategy().decide(state(), 101.0).tile == (3, 14)
    fake.answer = (3, 15 * 18 + 3)
    assert strategy().decide(state(), 101.0).tile == (3, 15)


def test_unready_card_waits(fake):
    fake.answer = (2, 0)
    assert strategy().decide(state(ready=(0,)), 101.0).card is None


def test_history_clock_and_reset(fake):
    built = strategy()
    built.played("musketeer", (4, 10), 110.0)
    built.decide(state(), 290.0)
    call = fake.calls[-1]
    assert call["history"] == [(200, 0, "musketeer", 1, 4, 10)]
    assert (call["elapsed_s"], call["overtime"], call["next_card"]) == (190.0, True, "skeletons")
    assert call["tower_hp"] == dict.fromkeys(
        ("left_ally", "right_ally", "left_enemy", "right_enemy"), 1.0)
    built.start_match(300.0)
    assert built.history == []


def test_missing_adapter_is_loud(monkeypatch):
    monkeypatch.setitem(sys.modules, ADAPTER, None)
    with pytest.raises(RuntimeError, match="adapter unavailable"):
        RoyaleFishLiveStrategy("model.pt", DECK, FORMS)
