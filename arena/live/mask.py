"""An engine packet reduced to what the screen tells: the view Apex would have live.

Apex reads far more than a screen shows: for every card and tile a simulation of
what playing it would do (`effects`), where each unit will be in 1 and 3 seconds,
attack timers, targets, projectiles. `live_view` takes all that away and adds our
vision's own errors, so a copy trained on it can be fed by the detector.

What stays for a unit: whose it is, what it is, where, its life, ground or air,
building or not - the rest of its numbers follow from what it is (STATIC_TAB).
Works on numpy and on torch, one packet or a batch: [..., 3712] words.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ENTITY = 40                     # first entity token; six towers, then 42 others
UNITS = slice(ENTITY + 6, ENTITY + 48)
HEAD, NOW_XY, LATER_XY, DYNAMIC = 0, 192, 240, 384
NOWHERE = 0xFFFFFFFF
# Entity features the screen gives (docs/V4_INTERFACE_CONTRACT_V41.md, table A).
UNIT_KEPT = (0, 1, 2, 5, 9, 13, 14, 57)
TOWER_KEPT = (0, 1, 2, 5, 6, 9, 12, 13, 57)
# Without a simulation the published format repeats the present: (column, copied from).
LATER_COLUMNS = ((38, 1), (39, 2), (40, 5), (43, 1), (44, 2), (45, 5), (49, 5))
ALIVE_COLUMNS = (41, 46, 48)
# The global token: clock, our elixir, crowns, tower life. Left out: the opponent's elixir,
# tower damage to come, first hits, production.
GLOBAL_KEPT = (0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 40, 41, 42, 54,
               55, 56, 57)
HAND, QUEUE = slice(1, 5), slice(5, 9)
PENDING, CYCLE, META, RECENT = slice(11, 15), slice(15, 23), 23, slice(24, 40)
PENDING_XY, CYCLE_XY, RECENT_XY = slice(338, 342), slice(342, 350), slice(350, 366)
META_HIDDEN = (1, 19, 21, 23, *range(26, 34))     # what the opponent spent and showed, units left out, cards in flight
OPPONENT_ELIXIR = {7: 0.0, 8: 0.5, 9: 1.0, 10: 1.0}


@dataclass(frozen=True)
class Errors:
    """The vision's mistakes, as measured on our checked frames (2026-12-26)."""
    missed: float = 0.10        # units not seen
    flipped: float = 0.04       # seen on the wrong side
    shift: float = 0.35         # tiles, standard deviation of a position
    event: float = 0.30         # enemy cards nobody noticed


def _features(words: np.ndarray) -> np.ndarray:
    """[..., 88, 64] BF16 halves of the public tokens, a view on `words`."""
    return words[..., DYNAMIC:DYNAMIC + 88 * 32].view("<u2").reshape(*words.shape[:-1], 88, 64)


def bf16(values) -> np.ndarray:
    """Nearest BF16, ties to even, as the engine rounds."""
    bits = np.asarray(values, "<f4").view("<u4")
    return ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype("<u2")


def unbf16(halves: np.ndarray) -> np.ndarray:
    return (halves.astype("<u4") << 16).view("<f4")


def live_view(words: np.ndarray, rng: np.random.Generator | None = None, errors: Errors = Errors()) -> np.ndarray:
    """The packets as the live bot would have built them. `rng` None: a perfect eye."""
    batch = np.array(words, "<u4").reshape(-1, words.shape[-1])
    f = _features(batch)
    count, one = len(batch), bf16(1.0)
    units = f[:, UNITS]
    heads, xy = batch[:, UNITS], batch[:, NOW_XY + 6:NOW_XY + 48]
    gone = (units[..., 9] == 0) | (heads >> 16 & 1 == 0) | (xy == NOWHERE)        # projectiles and areas too
    if rng is not None:
        gone |= rng.random(gone.shape) < errors.missed
        flip = rng.random(gone.shape) < errors.flipped
        units[..., 0] = np.where(flip, np.where(units[..., 0] == 0, one, 0), units[..., 0])
        x = (xy & 0xFFFF).astype(float) + rng.normal(0, errors.shift * 1000, xy.shape)
        y = (xy >> 16).astype(float) + rng.normal(0, errors.shift * 1000, xy.shape)
        x, y = np.clip(x, 0, 18000).astype("<u4"), np.clip(y, 0, 32000).astype("<u4")
        xy[...] = x | y << 16
        units[..., 1], units[..., 2] = bf16(np.abs(x / 9000.0 - 1)), bf16(y / 32000.0)
    units[gone], heads[gone], xy[gone] = 0, 0, NOWHERE
    for tokens, kept in ((f[:, UNITS], UNIT_KEPT), (f[:, ENTITY:ENTITY + 6], TOWER_KEPT)):
        away = np.ones(64, bool)
        away[list(kept)] = False
        tokens[..., away] = 0
        there = tokens[..., 9] != 0
        for column, source in LATER_COLUMNS:
            tokens[..., column] = tokens[..., source]
        for column in ALIVE_COLUMNS:
            tokens[..., column] = np.where(there, one, 0)
    # heads: what it is and that it is there; no speed, no aim, no target
    entity_heads, everywhere = batch[:, ENTITY:ENTITY + 48], batch[:, NOW_XY:NOW_XY + 48]
    entity_heads &= 0x1FFFF
    present = everywhere != NOWHERE
    entity_heads |= (present.astype("<u4") << 17) | ((present & ((everywhere & 0xFFFF) > 9000)).astype("<u4") << 18)
    batch[:, LATER_XY:LATER_XY + 48] = everywhere
    batch[:, LATER_XY + 48:LATER_XY + 96] = everywhere
    kept = np.zeros(64, bool)
    kept[list(GLOBAL_KEPT)] = True
    f[:, 0, ~kept] = 0
    for column, value in OPPONENT_ELIXIR.items():
        f[:, 0, column] = bf16(value)
    if rng is not None:                                    # tokens 24-39: the opponent's last cards
        missed = rng.random((count, 16)) < errors.event
        f[:, RECENT][missed] = 0
        batch[:, RECENT][missed] = 0
        batch[:, RECENT_XY][missed] = NOWHERE
    # Our cards in flight are on the field a second later and paid at once; the opponent's
    # cycle is a full account of the match only an engine keeps.
    for tokens, places in ((PENDING, PENDING_XY), (CYCLE, CYCLE_XY)):
        f[:, tokens] = 0
        batch[:, tokens] = 0
        batch[:, places] = NOWHERE
    batch[:, 185] = 0
    # The screen writes whole elixir only, and what follows from it.
    elixir = batch[:, 186] // 10000
    batch[:, 186] = elixir * 10000
    f[:, 0, 4] = f[:, 0, 5] = bf16(elixir / 10.0)
    f[:, 0, 6] = 0
    hand = f[:, HAND]
    short = np.maximum(0, np.round(unbf16(hand[..., 0]) * 10) - elixir[:, None])
    hand[..., 4] = bf16(short / 10.0)
    hand[..., 2] = 0                                       # still in the hand of a card just sent
    f[:, QUEUE, 3] = f[:, QUEUE, 11] = 0                   # when it comes back
    flags = batch[:, 176] & ~np.uint32(1 << 16 | 1 << 17 | 1 << 19)
    playable = (flags & 0x3F) != 0
    batch[:, 176] = (flags | (elixir >= 10).astype("<u4") << 16 | ((elixir >= 8) & playable).astype("<u4") << 17
                     | ((elixir >= 10) & playable).astype("<u4") << 19)
    f[:, META, list(META_HIDDEN)] = 0
    return batch.reshape(words.shape)
