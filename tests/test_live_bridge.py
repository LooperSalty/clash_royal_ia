"""The live bot and the training battles must mean the same thing by a cell.

A policy reads and acts on one grid. If the live side turned it round, or
numbered the hand another way, nothing would crash: every card would go to the
wrong place.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

pytest.importorskip("clash_sim")
from brain.rl_policy import mask_from_live, observation_from_live  # noqa: E402
from sim.env import CARD_ACTIONS, GRID_H, GRID_W, NUM_SLOTS, RIVER_ROW  # noqa: E402
from sim.fastenv import RustVecEnv  # noqa: E402

DECK = ["knight", "archer", "minions", "arrows", "fireball", "giant", "musketeer", "minipekka"]
SPELLS = {"arrows", "fireball"}


def boards(steps=60):
    """(live-shaped observation, scalars, planes, mask) of battles under way."""
    vec = RustVecEnv(num_envs=8, deck=DECK, base_seed=11)
    obs, masks = vec.reset()
    rng = np.random.default_rng(1)
    for step in range(steps):
        obs, masks, *_ = vec.step((rng.random(masks.shape) * masks * (rng.random() < 0.3)).argmax(1))
        if step % 10 == 9:
            for scalars, planes, mask in zip(obs["scalars"], obs["planes"], masks):
                hand = {DECK[card]: slot for slot, card in
                        zip(*np.nonzero(scalars[7:39].reshape(NUM_SLOTS, 8)))}
                following = np.flatnonzero(scalars[39:47])
                yield SimpleNamespace(
                    allies=[], tracks=[], elixir=scalars[0] * 10, elapsed=scalars[1] * 180, multiplier=scalars[2] * 3,
                    ally_hp=dict(zip(("left", "right"), scalars[3:5])), enemy_hp=dict(zip(("left", "right"), scalars[5:7])),
                    hand=hand, next_card=DECK[following[0]] if len(following) else ""), scalars, planes, mask


def test_the_scalars_are_in_the_same_places():
    for live, scalars, _planes, _mask in boards():
        assert np.allclose(observation_from_live(live, [], deck=DECK)["scalars"], scalars, atol=1e-3)


def test_a_legal_cell_is_the_same_cell():
    """The engine also refuses cells under a building; everything else agrees."""
    checked = 0
    for live, _scalars, _planes, mask in boards():
        ours = mask_from_live(live, deck=DECK)[1:CARD_ACTIONS].reshape(NUM_SLOTS, GRID_H, GRID_W)
        theirs = mask[1:CARD_ACTIONS].reshape(NUM_SLOTS, GRID_H, GRID_W)
        for card, slot in live.hand.items():
            if not theirs[slot].any() or abs(live.elixir % 1) < 0.02:
                continue                       # not affordable, or right on the price
            checked += 1
            assert (ours[slot] == theirs[slot]).mean() > 0.9, card
            if card not in SPELLS and min(live.enemy_hp.values()) > 0:
                assert not theirs[slot][:RIVER_ROW - 1].any() and not ours[slot][:RIVER_ROW - 1].any()
    assert checked > 20


def test_enemies_come_from_the_top():
    first = {}
    for i, (_live, scalars, planes, _mask) in enumerate(boards(20)):
        if planes[1].any():
            first.setdefault(i % 8, np.nonzero(planes[1])[0].mean())
    assert first and np.mean(list(first.values())) < RIVER_ROW
