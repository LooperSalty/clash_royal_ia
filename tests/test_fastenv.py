"""The Rust battles (rust/sim) behind the interface the trainer knows."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

pytest.importorskip("clash_sim")
from sim.env import ACTIONS, DECK_26, NUM_PLANES, NUM_SCALARS, RewardWeights  # noqa: E402
from sim.fastenv import RustVecEnv, deck_pool, engine_card  # noqa: E402

BARREL_DECK = [card if card != "the_log" else "barb_log" for card in DECK_26]


def play(vec, steps, seed=0):
    rng = np.random.default_rng(seed)
    obs, masks = vec.reset()
    out = []
    for _ in range(steps):
        obs, masks, rewards, dones, infos = vec.step((rng.random(masks.shape) * masks).argmax(1))
        out.append((obs, masks, rewards, dones, infos))
    return out


def test_the_shapes_the_network_reads():
    obs, masks = RustVecEnv(num_envs=3, deck=DECK_26).reset()
    assert obs["planes"].shape == (3, NUM_PLANES, 32, 18) and obs["scalars"].shape == (3, NUM_SCALARS)
    assert masks.shape == (3, ACTIONS) and masks.dtype == bool and masks[:, 0].all()


def test_the_same_seed_plays_the_same_battles():
    first, second = (play(RustVecEnv(num_envs=4, deck=DECK_26, base_seed=5), 60) for _ in range(2))
    for a, b in zip(first, second):
        assert np.array_equal(a[0]["planes"], b[0]["planes"]) and np.array_equal(a[2], b[2])


def test_finished_battles_report_their_result_and_start_over():
    vec = RustVecEnv(num_envs=8, deck=BARREL_DECK, opponent_levels=(12, 12))
    ended = [(info, obs["scalars"][i, 1]) for obs, _, _, dones, infos in play(vec, 420)
             for i, info in enumerate(infos) if dones[i]]
    assert len(ended) >= 8 and vec.dropped == 0
    assert all(info["result"] in ("bottom", "top", "draw") for info, _ in ended)
    assert all(clock < 0.02 for _, clock in ended)            # the look is at the new battle


def test_a_battle_can_be_filmed():
    """What sim/watch.py draws: every unit on the board, our side at the bottom."""
    vec, pictures, ended = RustVecEnv(num_envs=1, deck=BARREL_DECK, opponent_levels=(12, 12)), [], False
    while not ended:
        _, masks = vec.reset()
        new, ended, result = vec.film(int(np.flatnonzero(masks[0])[-1]))
        pictures += new
    seconds, elixir, towers, crowns, units = pictures[-1]
    assert result in (1, 0, -1) and seconds > 30 and len(elixir) == 2 and len(crowns) == 2
    assert all(0.0 <= share <= 1.0 for side in towers for share in side)
    first = next(unit for picture in pictures for unit in picture[4] if unit[1])
    assert first[3] > 10                                       # ours came from our half


def test_higher_levels_make_a_harder_opponent():
    """What the old simulator lacked: 96% at equal levels was 52% live."""
    def lost(level):
        vec = RustVecEnv(num_envs=48, deck=BARREL_DECK, opponent_levels=(level, level), opponent="meta")
        first = {}
        for *_, dones, infos in play(vec, 420):
            for i in np.flatnonzero(dones):
                first.setdefault(int(i), infos[i]["crowns"])
        return np.mean([theirs - ours for ours, theirs in first.values()])
    assert lost(13) > lost(6) + 0.3


def test_our_decks_are_known_to_the_engine():
    assert [engine_card(c) for c in ("the_log", "barbarian_barrel", "ice_golemite", "minipekka", "archer")] == \
        ["Log", "BarbLog", "IceGolemite", "MiniPekka", "Archer"]
    assert engine_card("no_such_card") is None
    assert len(deck_pool("live")) > 200 and len(deck_pool("meta")) > 100


def test_what_it_cannot_do_is_refused():
    with pytest.raises(ValueError):
        RustVecEnv(num_envs=1, deck=DECK_26[:7] + ["no_such_card"])
    with pytest.raises(ValueError):
        RustVecEnv(num_envs=1, deck=DECK_26, rewards=RewardWeights(loss=-20.0))
    with pytest.raises(ValueError):
        RustVecEnv(num_envs=2, deck=DECK_26).step([0])
