"""The CR-Kata-v2 engine, and its public packet decoded into plain objects.

Everything a player gets comes from the packet of its own seat (hidden enemy
cards and elixir are not in it). Coordinates are the seat's own: x 0-18 left to
right, y 0-32 from our back line, in tiles.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "vendor" / "kata_kit"
if not KIT.is_dir():
    raise RuntimeError(f"missing {KIT}: unpack the CR-Kata-v2 EvalKit v1.2.0 there")
sys.path.insert(0, str(KIT / "runtime"))

import crsim_v4_min as kata  # noqa: E402

TICKS_PER_S = 20
DECISION_TICKS = 5
WAIT = (0, 0)
ACTOR = KIT / "weights" / "enhanced_actor.npz"
HOG = kata.HOG
HOG_EVO, HOG_HERO = (4, 5), (1,)            # Skeletons, Cannon; Musketeer
HOG_BARREL = [c if c != "Log" else "BarbLog" for c in HOG]     # the user's account: no evo, no hero
TOWER_KEYS = ("left", "right", "king")


@dataclass(frozen=True)
class Unit:
    card: str           # the card it came from
    mine: bool
    x: float
    y: float
    hp: float           # share of its full hit points
    kind: str           # "troop", "building", "projectile" or "area"
    air: bool
    deploying: bool


@dataclass(frozen=True)
class View:
    tick: int
    overtime: bool
    elixir: float
    hand: tuple[str, ...]
    next_card: str | None
    towers: dict            # ("mine" | "enemy", "left" | "right" | "king") -> (hp, share)
    units: tuple[Unit, ...]
    playable: tuple[bool, ...]
    tiles: np.ndarray       # bool [4, 32, 18]: where each hand card may go


def _dynamic(words: np.ndarray, token: int) -> np.ndarray:
    """The 64 BF16 features of a token."""
    raw = words[384 + 32 * token:416 + 32 * token].view("<u2").astype(np.uint32) << 16
    return raw.view(np.float32)


class Engine:
    def __init__(self):
        self.raw = kata.CrSimV4Engine(ACTOR)
        self.names = self.raw.vocab["card_names"]

    def deck(self, cards, evo=(), hero=()):
        return self.raw.deck_from_names(list(cards), evo_slots=evo, hero_slots=hero)

    def base_name(self, identifier: int) -> str:
        return self.names[identifier].split("_EV1")[0].split("_hero")[0]

    def view(self, words: np.ndarray) -> View:
        towers = {}
        for i in range(6):
            side = "mine" if i < 3 else "enemy"
            towers[side, TOWER_KEYS[i % 3]] = (int(words[179 + i]), float(_dynamic(words, 40 + i)[5]))
        units = []
        for slot in range(6, 48):
            head, xy = int(words[40 + slot]), int(words[192 + slot])
            if not head >> 16 & 1 or xy == 0xFFFFFFFF:
                continue
            f = _dynamic(words, 40 + slot)
            kind = "projectile" if f[10] else "area" if f[11] else "building" if f[13] else "troop"
            units.append(Unit(card=self.base_name(round(f[57] * 256)), mine=bool(f[0]), x=(xy & 0xFFFF) / 1000,
                              y=(xy >> 16) / 1000, hp=float(f[5]), kind=kind, air=bool(f[14]),
                              deploying=bool(f[16])))
        hand = tuple(self.base_name(round(_dynamic(words, 1 + i)[22] * 256)) for i in range(4))
        queue = int(words[5]) & 0xFFFF
        bits = np.unpackbits(words[104:176].view(np.uint8), bitorder="little").reshape(4, 576).astype(bool)
        return View(tick=int(words[177]), overtime=bool(words[178] & 1), elixir=int(words[186]) / 10000,
                    hand=hand, next_card=self.base_name(queue) if queue else None, towers=towers,
                    units=tuple(units), playable=tuple(bool(words[176] >> i & 1) for i in range(4)),
                    tiles=bits.reshape(4, 32, 18))


class Match:
    """One battle. `packet(seat)` for a player, `play(seat, action)`, then `step()`."""

    def __init__(self, engine: Engine, deck0, deck1, seed: int):
        self.engine = engine
        self.battle = kata.CrSimV4Battle(engine.raw)
        self.battle.init_paired_deck(seed, deck0, deck1)
        self.plays = []             # (tick, seat, card, tile x, tile y) in the seat's own frame

    def packet(self, seat: int):
        words, effects, fault = self.battle.extract_obs_v4_public(seat)
        if fault:
            raise RuntimeError(f"engine fault {fault} for seat {seat}")
        return words, effects

    def play(self, seat: int, action, view: View | None = None) -> bool:
        slot, tile = action
        accepted, _reason = self.battle.submit_action(seat, slot, tile)
        if accepted and 1 <= slot <= 4 and view is not None:
            self.plays.append((view.tick, seat, view.hand[slot - 1], tile % 18, tile // 18))
        return accepted

    def step(self, ticks: int = DECISION_TICKS) -> None:
        self.battle.step(ticks)

    def over(self) -> bool:
        return self.battle.is_over()

    def result(self) -> tuple[int, float]:
        """(+1 seat 0 won, -1 lost, 0 draw), and seat 0's lead in tower hp share."""
        towers = self.engine.view(self.packet(0)[0]).towers
        alive = lambda side: [towers[side, k][0] > 0 for k in TOWER_KEYS]  # noqa: E731
        mine, enemy = alive("mine"), alive("enemy")
        lead = sum(towers["mine", k][1] - towers["enemy", k][1] for k in TOWER_KEYS) / 3
        crowns = [3 if not side[2] else 2 - sum(side[:2]) for side in (enemy, mine)]
        if crowns[0] != crowns[1]:
            return (1 if crowns[0] > crowns[1] else -1), lead
        # equal crowns at the end of overtime: the lowest tower decides
        low = [min(towers[side, k][0] for k in TOWER_KEYS if towers[side, k][0] > 0) for side in ("mine", "enemy")]
        return (low[0] > low[1]) - (low[0] < low[1]), lead

    def close(self) -> None:
        self.battle.close()
