"""Smoke test of the V4 adapter on a hand-built observation (needs torch + checkpoint)."""
import sys
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "brain"))  # scripts.brain's __init__ needs PIL

import firstlight_v4_adapter as V4  # noqa: E402

if not (ROOT / V4.CHECKPOINT).is_file():
    pytest.skip("V4 checkpoint absent", allow_module_level=True)

from native_runner.contracts import ObservationV1  # noqa: E402

# hog, musketeer, ice golem, ice spirit, skeletons, cannon, fireball, log
DECK = (26000021, 26000014, 26000038, 26000030, 26000010, 27000000, 28000000, 28000011)
COSTS = (4, 4, 2, 1, 1, 3, 4, 2)


def observation(tick: int, elixir: float = 10.0) -> ObservationV1:
    own_half = [[y < 15] * 18 for y in range(32)]
    towers = [
        {
            "entity_id": 1 + i + 3 * owner, "owner": owner, "tower_kind": kind,
            "position": (x, 32000 - y if owner else y), "hitpoints": 3000.0, "max_hitpoints": 3000.0,
            "tower_troop_id": None if kind == "king" else 159000000,
        }
        for owner in (0, 1)
        for i, (kind, x, y) in enumerate(
            (("king", 9000, 3000), ("princess_left", 3500, 6500), ("princess_right", 14500, 6500))
        )
    ]
    me = {
        "owner": 0, "private_state_visible": True, "elixir_exact": elixir, "elixir_visible": elixir,
        "deck": DECK, "hand": DECK[:4], "next_card": DECK[4], "cycle": DECK[4:],
        "metadata": {
            "hand_slot_by_card": {str(card): slot for slot, card in enumerate(DECK[:4])},
            "hand_runtime_by_slot": {str(slot): {"form_code": 0} for slot in range(4)},
        },
    }
    mask = {
        "kinds": {"wait": True, "play_card": True},
        "hand_slots": tuple(cost <= elixir for cost in COSTS[:4]),
        "placement_masks": {
            str(slot): {"card_id": DECK[slot], "effective_cost": COSTS[slot], "form_code": 0, "row_major": own_half}
            for slot in range(4)
        },
        "reasons": {"effective_elixir": elixir, "reserved_elixir": 0.0},
    }
    giant = {
        "entity_id": 100, "owner": 1, "card_id": 26000003, "entity_kind": "troop",
        "position": (3500, 12000), "hitpoints": 4000.0, "max_hitpoints": 4000.0,
    }
    return ObservationV1(
        tier="fair", owner=0, tick=tick, episode_id="test", phase="regulation",
        time={"remaining_ms": (6000 - tick) * 50, "elixir_multiplier": 1.0},
        players=(me, {"owner": 1, "revealed_cards": (26000003,)}),
        towers=towers, entities=(giant,), action_mask=mask,
    )


def test_act_returns_legal_actions_and_carries_state():
    policy = V4.load_specialist()
    state = policy.initial_state()
    assert len(policy.sha256) == 64
    played = []
    for tick in range(90, 190, 5):
        action, new_state, info = policy.act(observation(tick), state)
        assert not (new_state.hidden == state.hidden).all()
        state = new_state
        assert 0.0 <= info["p_act"] <= 1.0
        if action is not None:
            slot, x, y = action
            assert 0 <= slot < 4 and 0 <= x < 18 and 0 <= y < 15
            played.append((action, info["card_id"]))
    assert played, info  # a Giant on our side with 10 elixir must get an answer


def test_wait_when_nothing_is_affordable():
    policy = V4.load_specialist()
    action, _, info = policy.act(observation(90, elixir=0.0), policy.initial_state())
    assert action is None and info["p_act"] == 0.0


def test_low_pact_threshold_forces_a_play(monkeypatch):
    monkeypatch.setenv("HASTYCR_FL_PACT", "0.0")
    policy = V4.load_specialist()
    obs = replace(observation(90), entities=())  # quiet board: the gate alone waits
    action, _, info = policy.act(obs, policy.initial_state())
    assert info["forced"] and info["p_act"] < 0.5
    slot, x, y = action
    assert 0 <= slot < 4 and 0 <= x < 18 and 0 <= y < 15
    action, _, info = policy.act(observation(90, elixir=0.0), policy.initial_state())
    assert action is None and not info["forced"]
