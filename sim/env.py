"""What a trained policy sees, may do and is paid for.

The battles themselves are in Rust (rust/sim, behind `sim.fastenv`); the live
bot reads the same shapes (`scripts/brain/rl_policy.py`, `scripts/native_rl.py`).

**The policy always plays the bottom.** Grid row 0 is the enemy back line, row
31 ours. **Actions are masked, not penalised**: of 2,321 perhaps 40 are legal.
**The opponent's elixir is not in the observation**: the live bot cannot see it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim import arena as sim_arena

GRID_W, GRID_H = 18, 32
TILES = GRID_W * GRID_H
NUM_SLOTS = 4
CARD_ACTIONS = 1 + NUM_SLOTS * TILES       # index 0 is "hold elixir"
ABILITY_SLOTS = 16                         # champions and heroes; never legal yet
ACTIONS = CARD_ACTIONS + ABILITY_SLOTS

DECK_26 = ["cannon", "fireball", "hog_rider", "ice_golem",
           "ice_spirit", "musketeer", "skeletons", "the_log"]
SPELLS = {"fireball", "the_log"}

PLANES = ("ally_units", "enemy_units", "ally_hp", "enemy_hp",
          "ally_air", "enemy_air", "ally_buildings", "enemy_buildings")
NUM_PLANES = len(PLANES)
# Elixir, elapsed, elixir multiplier, our two tower fractions and their two,
# hand one-hot (4 slots x 8 cards of the deck), next card one-hot (8).
LANES = ("left", "right")
RIVER_ROW = 16                             # our half is y >= 16
NUM_SCALARS = 3 + 2 * len(LANES) + NUM_SLOTS * len(DECK_26) + len(DECK_26)

DOUBLE_AT_MS, TRIPLE_AT_MS = 120_000, 240_000      # when elixir comes twice, three times as fast

_PLACEMENT_CACHE: dict[tuple, np.ndarray] = {}


def grid_to_point(x: int, y: int, side: int) -> sim_arena.Point:
    """Policy grid cell -> arena position; the top player's board is turned round."""
    return sim_arena.tile(x, y) if side > 0 else sim_arena.tile(17 - x, 31 - y)


def placeable(side: int, enemy_down: tuple, spell: bool) -> np.ndarray:
    """Cells a card may go in, by which enemy towers are down. A tower taken opens ground before it."""
    key = (side, enemy_down, spell)
    if key not in _PLACEMENT_CACHE:
        points = [[grid_to_point(x, y, side) for x in range(GRID_W)] for y in range(GRID_H)]
        _PLACEMENT_CACHE[key] = np.array(
            [[sim_arena.in_arena(p) if spell else sim_arena.deploy_area_ok(p, side, list(enemy_down)) for p in row]
             for row in points], dtype=bool)
    return _PLACEMENT_CACHE[key]


@dataclass
class RewardWeights:
    """What the agent is optimising: what the game scores, dealt and taken worth the same."""
    tower_damage_dealt: float = 10.0
    tower_damage_taken: float = -10.0
    crown_for: float = 3.0
    crown_against: float = -3.0
    win: float = 10.0
    loss: float = -10.0
    illegal_action: float = -0.01
