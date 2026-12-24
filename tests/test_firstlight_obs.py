"""Live state -> FirstLight ObservationV1 (needs torch, royalesim, vendor/FirstLight_CR)."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("royalesim")
pytest.importorskip("torch")

from scripts.brain import firstlight_obs as F  # noqa: E402
from scripts.brain.royalefish_adapter import NAME_MAP  # noqa: E402

DECK = ["hog_rider", "musketeer", "cannon", "fireball", "barbarian_barrel", "skeletons", "ice_golem", "ice_spirit"]
FORMS = [0, 2, 1, 0, 0, 1, 0, 0]
TOWERS = {"left_ally": 1.0, "right_ally": 1.0, "left_enemy": 0.4, "right_enemy": 0.0}


def unit(name, x, y, **extra):
    return NS(unit=NS(name=name), position=NS(tile_x=x, tile_y=y, conf=0.9), **extra)


def observe(**changes):
    state = dict(allies=[unit("barbarian", 3, 10), unit("cannon", 8, 9), unit("musketeer", 4, 8)],
                 enemies=[unit("hog_rider", 3, 17, hp_left=0.5), unit("golemite", 10, 20), unit("nobody", 1, 1)],
                 our_elixir=3.0, elapsed_s=130.0, overtime=False, tower_hp=TOWERS,
                 hand=["barbarian_barrel", "fireball", "blank", "cannon"], next_card="hog_rider",
                 history=[(100, 0, "skeletons", 1, 5, 8), (200, 1, "hog_rider", 0, 3, 20)],
                 deck_names=DECK, forms=FORMS)
    return F.build_observation_v1(**{**state, **changes})


def test_card_ids():
    assert F.model_card_id("barbarian_barrel") == F.LOG_ID
    assert F.card_id("barbarian_barrel") == 28_000_015
    assert F.card_id("bat") == F.card_id("bats") is not None
    assert [n for n in NAME_MAP if F.card_id(n) is None] == ["minion_giant"]  # not in FirstLight


def test_fields():
    obs = observe()
    me, enemy = obs.players
    assert me.hand == (F.LOG_ID, 28_000_000, 27_000_000) and len(me.cycle) == 5
    assert me.cycle[0] == me.next_card == F.card_id("hog_rider")
    assert obs.action_mask.hand_slots == (True, False, False, True)  # fireball costs 4, blank slot
    assert enemy.revealed_cards == (F.card_id("hog_rider"),) and me.crowns == 1
    assert [t.active for t in obs.towers] == [True, True, True, True, True, False]
    assert len(obs.entities) == 5 and all(e.native_data_global_id for e in obs.entities)
    rows = obs.action_mask.placement_masks["0"]["row_major"]
    assert rows[10][9] and not rows[25][9] and rows[18][14]  # own half + destroyed right lane


def test_unknown_deck_card_is_refused():
    with pytest.raises(ValueError):
        observe(deck_names=["nope"] + DECK[1:])


def test_policy_accepts_it():
    from scripts.brain import firstlight_v4_adapter as V4
    if not (V4.ROOT / V4.CHECKPOINT).exists():
        pytest.skip("checkpoint not downloaded")
    policy = V4.load_specialist()
    state = policy.initial_state()
    for step, changes in enumerate(({"our_elixir": 10.0}, {"allies": [], "enemies": [], "hand": []}, {})):
        action, state, info = policy.act(observe(elapsed_s=130.0 + step / 4, **changes), state)
        assert action is None or action[0] in (0, 1, 3)
        print(action, info["p_act"], info["inference_ms"])
