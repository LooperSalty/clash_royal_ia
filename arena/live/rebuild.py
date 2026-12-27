"""A position seen on a screen, put back into Apex's own engine.

Apex reads a packet full of what only an engine knows: where every unit will be in
three seconds, what each card would do on each tile. A screen shows where the units
are and how much life they have. That is enough to set the position up in the engine
(arena/live/native) and let it work the rest out: `Board.packet` returns what Apex
was trained on, made from what we saw.

What stays unknown: how far an attack is wound up, what hides in a building's timer,
the opponent's elixir (estimated by the caller) and cards nobody noticed.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace

import numpy as np

import arena.engine as live_engine
from arena.engine import ROOT, TOWER_KEYS, Engine, kata
from arena.live.mask import DYNAMIC, META, bf16, unbf16

BUILD = ROOT / "tmp" / "engine_build" / "build"
FIRST_UNIT = 257                # entity numbers of units start here in the packet
UNKNOWN = -1
OVERTIME, LAST_TICK = 3600, 5980        # the engine stops a match at 6000
DOUBTFUL_LIFE = 0.01
LANDING = 20                            # ticks between a play and the card on the field
SOONEST_LANDING = 10                    # from then on, a unit of ours near a card in flight is that card
LANDED_WITHIN = 2.5                     # tiles
PRINCESS_TROOP = 225


@dataclass(frozen=True)
class Piece:
    entity: int                 # Apex's number for the unit (arena/live/library.py)
    mine: bool
    x: float                    # tiles from the left edge, 0-18
    y: float                    # tiles from our back line, 0-32
    life: float = 1.0
    deploying: bool = False
    card: int = 0               # the card it came from, Apex's number


@dataclass(frozen=True)
class Seen:
    tick: int
    elixir: float
    hand: tuple                 # engine card names, None where unreadable
    next_card: str | None
    towers: dict                # ("mine" | "enemy", "left" | "right" | "king") -> share of life left
    pieces: tuple = ()
    events: tuple = ()          # the opponent's cards, newest first: (tick, card name, x, y)
    enemy_elixir: float | None = None
    plays: tuple = ()           # our cards, oldest first: (tick, hand slot 0-3, card name, tile x, tile y)


def load_engine() -> Engine:
    """The engine built by arena/live/native/build.py, beside the published one."""
    if not (BUILD / "libcrsim_v2.dll").exists():
        raise FileNotFoundError(f"{BUILD}: run arena/live/native/build.py")
    published, kata.BUILD = kata.BUILD, BUILD
    try:
        engine = Engine()
    finally:
        kata.BUILD = published
    place = engine.raw.lib.crsim_v2_battle_live_set
    place.restype = ctypes.c_int32
    place.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32)
    engine.raw.lib.battle_live_set = place
    return engine


class Board:
    """One match. The clock runs in an empty battle; each position is set up in a copy of it."""

    def __init__(self, engine: Engine, deck: list[str]):
        self.engine, self.deck = engine, list(deck)
        self.clock, self.copy = kata.CrSimV4Battle(engine.raw), kata.CrSimV4Battle(engine.raw)
        self.cards = engine.deck(self.deck)
        self.copy.init_paired_deck(1, self.cards, self.cards)
        self.fallen = frozenset()               # towers seen down
        self._restart()
        self.numbers = engine.raw.vocab["name_to_v2_card"]
        self.costs = engine.raw.vocab["card_cost"]

    def _restart(self) -> None:
        self.clock.init_paired_deck(1, self.cards, self.cards)
        self.tick, self.applied = 0, frozenset()

    def close(self) -> None:
        self.copy.close()
        self.clock.close()

    def _set(self, battle, seen: Seen, pieces=()) -> None:
        slot = lambda card: self.deck.index(card) if card in self.deck else UNKNOWN  # noqa: E731
        shares = [round(1000 * min(1.0, max(0.0, seen.towers[side, k]))) for side in ("mine", "enemy") for k in TOWER_KEYS]
        head = np.array([round(seen.elixir * 10000), *map(slot, seen.hand), slot(seen.next_card), *shares], np.int32)
        units = np.array([[p.entity - FIRST_UNIT, int(not p.mine), round(min(17.99, max(0.01, p.x)) * 1000),
                           round(min(31.99, max(0.01, p.y)) * 1000), round(1000 * min(1.0, max(0.001, p.life))),
                           int(p.deploying), 0] for p in pieces], np.int32).reshape(-1, 7)
        if self.engine.raw.lib.battle_live_set(battle.ptr, head.ctypes.data, units.ctypes.data, len(units)) < 0:
            raise RuntimeError("the engine refused the position")

    def packet(self, seen: Seen) -> tuple[np.ndarray, np.ndarray]:
        """(words, effects) for our seat."""
        flying = self._flying(seen)
        self._advance(seen, seen.tick - LANDING)
        doubtful = self.fallen - self.applied
        if doubtful:
            seen = replace(seen, towers={**seen.towers, **dict.fromkeys(doubtful, DOUBTFUL_LIFE)})
        self.clock.clone_active_to(self.copy)
        now = min(seen.tick, LAST_TICK)
        at, hand, coming, elixir = self.tick, list(seen.hand), seen.next_card, seen.elixir
        for tick, slot, card, x, y in flying:
            tick = min(max(tick, at), now)
            if tick > at:
                self.copy.step(tick - at)
                at = tick
            self._set(self.copy, replace(seen, elixir=10, hand=tuple(card if s == slot else None for s in range(4)), next_card=None))
            accepted, _ = self.copy.submit_action(0, slot + 1, y * 18 + x)
            if accepted:                        # the engine keeps it in hand, unpaid, until it lands
                coming = hand[slot] if hand[slot] not in (None, card) else coming
                hand[slot] = card
                elixir += self.costs[self.numbers[card]]
        if now > at:
            self.copy.step(now - at)
        self._set(self.copy, replace(seen, elixir=elixir, hand=tuple(hand), next_card=coming), seen.pieces)
        words, effects, fault = self.copy.extract_obs_v4_public(0)
        if fault:
            raise RuntimeError(f"engine fault {fault}")
        self._origins(words, seen)
        self._played(words, seen)
        self._opponent(words, seen)
        return words, effects

    def _flying(self, seen: Seen) -> list:
        """Our cards played but not on the field yet."""
        landed = lambda card, x, y: any(p.mine and p.card == self.numbers[card] and abs(p.x - x - 0.5) + abs(p.y - y - 0.5) < LANDED_WITHIN  # noqa: E731
                                        for p in seen.pieces)
        return [play for play in seen.plays if 0 <= seen.tick - play[0] < LANDING and play[2] in self.deck
                and not (seen.tick - play[0] >= SOONEST_LANDING and landed(*play[2:]))]

    def _played(self, words: np.ndarray, seen: Seen) -> None:
        """What we have spent so far: the empty battle saw us play nothing."""
        half = words[DYNAMIC:DYNAMIC + 88 * 32].view("<u2").reshape(88, 64)
        landed = [self.costs[self.numbers[play[2]]] for play in seen.plays if seen.tick - play[0] >= LANDING]
        half[0, 56] = bf16(float(bool(seen.plays)))
        half[META, [20, 22]] = bf16([len(landed) / 128, sum(landed) / 256])

    def _advance(self, seen: Seen, tick: int) -> None:
        """The empty battle up to `tick`, with the towers that fell: crowns, pockets and the king's cannon follow."""
        self.fallen |= {key for key, share in seen.towers.items() if share <= 0 and key[1] != "king"}
        tick = min(tick, LAST_TICK - LANDING)
        uneven = 2 * sum(side == "mine" for side, _ in self.fallen) != len(self.fallen)
        # A match still running in overtime has even crowns: we misread a tower, and the engine would stop here.
        falls = frozenset() if tick >= OVERTIME and uneven else self.fallen
        if self.applied - falls:
            self._restart()
        if tick > self.tick and self.applied != falls and tick >= OVERTIME > self.tick:
            self.clock.step(OVERTIME - 1 - self.tick)
            self.tick = OVERTIME - 1
        if falls - self.applied:
            standing = {key: 0.0 if key in falls else 1.0 for key in seen.towers}
            self._set(self.clock, Seen(self.tick, 10, (None,) * 4, None, standing))
            self.applied = falls
        if tick > self.tick:
            self.clock.step(tick - self.tick)
            self.tick = tick

    @staticmethod
    def _origins(words: np.ndarray, seen: Seen) -> None:
        """Which card each unit came from: the engine only notes it for cards it saw played."""
        half = words[DYNAMIC:DYNAMIC + 88 * 32].view("<u2").reshape(88, 64)
        left = list(seen.pieces)
        for token in range(46, 88):
            head, place = int(words[token]), int(words[152 + token])
            if not head >> 16 & 1 or place == 0xFFFFFFFF:
                continue
            x, y, mine = (place & 0xFFFF) / 1000, (place >> 16) / 1000, half[token, 0] != 0
            # units on the move have already taken a step: the nearest of their kind
            near = [p for p in left if p.entity == head & 0xFFFF and p.mine == mine and abs(p.x - x) + abs(p.y - y) < 0.6]
            if near:
                piece = min(near, key=lambda p: abs(p.x - x) + abs(p.y - y))
                left.remove(piece)
                half[token, 57] = bf16(piece.card / 256)

    def _opponent(self, words: np.ndarray, seen: Seen) -> None:
        """What we noticed of the opponent's cards: the empty battle saw nobody play."""
        half = words[DYNAMIC:DYNAMIC + 88 * 32].view("<u2").reshape(88, 64)
        if seen.enemy_elixir is not None:
            # one number, no range: Apex learnt from an exact count, and a range makes it overspend
            guess, ours = seen.enemy_elixir / 10, float(unbf16(half[0, 4]))
            half[0, 7:12] = bf16([guess, guess, guess, 0, ours - guess])
        half[0, 57] = bf16(float(bool(seen.events)))
        for rank, (tick, card, x, y) in enumerate(seen.events[:16]):
            sx, sy, number = round(x * 1000), round(y * 1000), self.numbers[card]
            words[24 + rank] = number | 1 << 16 | 1 << 17 | int(sx > 9000) << 18
            words[350 + rank] = sx | sy << 16
            row = np.zeros(64, "<f4")
            row[[0, 1, 2, 3, 4, 10, 11]] = (1, abs(sx - 9000) / 9000, sy / 32000, (seen.tick - tick) / 600,
                                            self.costs[number] / 10, rank / 16, 1)
            half[24 + rank] = bf16(row)
        self._cycle(words, half, seen)

    def _cycle(self, words: np.ndarray, half: np.ndarray, seen: Seen) -> None:
        """The opponent's deck as it shows: which cards, how long ago, how many plays since."""
        plays = seen.events[::-1]                                   # oldest first
        numbers = [self.numbers[card] for _, card, _, _ in plays]
        known = sorted(dict.fromkeys(numbers), key=lambda n: -numbers.count(n))[:8]
        known.sort(key=numbers.index)
        for rank, number in enumerate(known):
            last = len(numbers) - 1 - numbers[::-1].index(number)
            tick, _, x, y = plays[last]
            since, sx, sy = len(numbers) - 1 - last, round(x * 1000), round(y * 1000)
            words[15 + rank] = number | 1 << 16 | 1 << 17 | int(sx > 9000) << 18
            words[342 + rank] = sx | sy << 16
            row = np.zeros(64, "<f4")
            row[:8] = (1, min(since / 4, 2), since >= 4, min((seen.tick - tick) / 600, 2), self.costs[number] / 10,
                       abs(sx - 9000) / 9000, sy / 32000, (8 - len(known)) / 8)
            row[12] = min(numbers.count(number) / 10, 2)
            half[15 + rank] = bf16(row)
        half[META, [1, 19, 21, 23]] = bf16([PRINCESS_TROOP / 256, len(known) / 8, len(numbers) / 128,
                                            sum(self.costs[n] for n in numbers) / 256])


assert live_engine.KIT                          # imported for its path set-up
