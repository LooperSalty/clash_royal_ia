"""An Apex packet built from what the live bot knows, field for field what mask.live_view leaves.

tests/test_apex_live.py rebuilds real engine packets with it and compares every word.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from arena.engine import KIT, TOWER_KEYS
from arena.live import mask as M
from arena.live.library import ENTITIES, TILES

WORDS = 3712
LEVEL, PRINCESS_TROOP = 11, 225
FULL = {"left": 3052, "right": 3052, "king": 4824}          # level 11, as the engine deals
EVENT_SECONDS = 30
TOWER_HEADS = {"left": 0x3BE, "right": 0x3BE, "king": 0x38E}


@dataclass(frozen=True)
class SeenUnit:
    entity: int             # Apex's number for what it is (library.py)
    card: int               # the card it came from
    mine: bool
    x: float                # tiles from the left edge, 0-18
    y: float                # tiles from our back line, 0-32
    life: float = 1.0       # share left
    building: bool = False
    air: bool = False


@dataclass(frozen=True)
class Screen:
    tick: int
    elixir: int
    hand: tuple             # four card names of the engine, None where unreadable
    next_card: str | None
    towers: dict            # ("mine" | "enemy", "left" | "right" | "king") -> share of life left
    units: tuple[SeenUnit, ...] = ()
    events: tuple = ()      # the opponent's cards, newest first: (tick, card name, x, y)
    plays: tuple = ()       # names of the cards we played
    overtime: bool = False


@dataclass
class Builder:
    deck: list              # our eight cards, engine names
    vocab: dict = field(default_factory=lambda: json.loads((KIT / "runtime" / "card_vocab_v4.json").read_text(encoding="utf-8")))

    def __post_init__(self):
        self.number = {c: self.vocab["name_to_v2_card"][c] for c in self.vocab["name_to_v2_card"]}
        self.cost = {c: self.vocab["card_cost"][n] for c, n in self.number.items()}
        with np.load(TILES) as archive:
            self.tiles = {k: archive[k] for k in archive.files}
        self.ids = sorted(self.number[c] for c in self.deck)

    def build(self, s: Screen) -> np.ndarray:
        words, f = np.zeros(WORDS, "<u4"), np.zeros((88, 64), "<f4")
        words[M.NOW_XY:384] = M.NOWHERE
        elixir, seconds = max(0, min(10, int(s.elixir))), s.tick / 20
        hp = {key: round(FULL[key[1]] * min(1.0, max(0.0, share))) for key, share in s.towers.items()}
        self._clock(words, f, s, elixir, seconds, hp)
        self._cards(words, f, s, elixir, hp)
        self._events(words, f, s)
        self._field(words, f, s, hp)
        words[M.DYNAMIC:M.DYNAMIC + 88 * 32] = M.bf16(f).reshape(-1).view("<u4")
        return words

    def _clock(self, words, f, s, elixir, seconds, hp):
        g = f[0]
        words[0] = 1 << 16 | 1792
        words[177], words[178] = s.tick, 0x3C1C | int(s.overtime)
        words[186] = elixir * 10000
        mine, enemy = ([hp[side, k] for k in TOWER_KEYS] for side in ("mine", "enemy"))
        words[179:185] = mine + enemy
        # regular time to 3:00 (double elixir from 2:00), then two minutes (triple from 4:00)
        rate, rate_ends = (1, 120) if seconds < 120 else (2, 240) if seconds < 240 else (3, 300)
        g[0] = ((300 if s.overtime else 180) - seconds) / 180
        g[1], g[2] = rate / 3, float(s.overtime)
        g[4] = g[5] = elixir / 10
        for column, value in M.OPPONENT_ELIXIR.items():
            g[column] = value
        g[12], g[13] = ((3 if not side[2] else sum(v == 0 for v in side[:2])) / 3 for side in (enemy, mine))
        g[14] = float(mine[2] < FULL["king"] or 0 in mine[:2])
        for at, scale in ((16, None), (22, 5000)):
            for i, side in enumerate((mine, enemy)):
                value = [v / (scale or FULL[k]) for v, k in zip(side, TOWER_KEYS)]
                g[at + 3 * i:at + 3 * i + 3] = min(value[:2]), max(value[:2]), value[2]
        low = [min((v for v in side if v > 0), default=0) for side in (mine, enemy)]
        g[40] = np.clip((low[0] - low[1]) / 1000, -3, 3)
        g[41] = np.clip((300 - seconds) / 300, 0, 1)
        g[42] = np.clip((rate_ends - seconds) / 60, 0, 2)
        g[54], g[56], g[57] = s.tick / 6000, float(bool(s.plays)), float(bool(s.events))

    def _cards(self, words, f, s, elixir, hp):
        state = "".join("1" if hp[side, k] > 0 else "0" for side in ("mine", "enemy") for k in ("left", "right"))
        ready = 0
        for i, card in enumerate(s.hand):
            if card is None or card not in self.deck:
                continue
            number, cost = self.number[card], self.cost[card]
            tiles = self.tiles.get(f"{card}|{state}", self.tiles[f"{card}|1111"])
            words[1 + i] = 1 << 16 | number
            playable = cost <= elixir and tiles.any() and s.tick > 0
            if playable:
                words[104 + 18 * i:122 + 18 * i] = np.packbits(tiles.reshape(-1), bitorder="little").view("<u4")
            ready |= int(playable) << i
            f[1 + i, [0, 1, 3, 4]] = cost / 10, cost <= elixir, tiles.sum() / 576, max(0, cost - elixir) / 10
            f[1 + i, 6] = float(self._anywhere(number))
            f[1 + i, [7, 14, 19, 21, 22, 23]] = 1, 1, playable, LEVEL / 16, number / 256, 1
            words[176] |= int(self.vocab["card_is_even_fp"][number]) << (8 + i) | int(self.vocab["card_is_spell"][number]) << (12 + i)
        words[176] |= ready | int(elixir >= 10) << 16 | int(elixir >= 8 and ready > 0) << 17 | int(elixir >= 10 and ready > 0) << 19
        rest = sorted(self.number[c] for c in self.deck if c not in s.hand and c != s.next_card)
        names = self.vocab["card_names"]
        queue = ([self.number[s.next_card]] if s.next_card in self.deck else []) + rest
        for i, number in enumerate(queue[:4]):
            words[5 + i] = 1 << 16 | number
            f[5 + i, [1, 5, 13]] = self.cost[names[number]] / 10, 1, LEVEL / 16
            f[5 + i, 2] = float(i == 0)
        meta = f[M.META]
        words[M.META] = 1 << 16 | 1793
        meta[0] = PRINCESS_TROOP / 256
        meta[2:10] = np.array(self.ids) / 256
        meta[18] = np.mean([self.cost[c] for c in self.deck]) / 10
        meta[20], meta[22] = len(s.plays) / 128, sum(self.cost.get(c, 0) for c in s.plays) / 256
        for column, side in ((24, "mine"), (25, "enemy")):
            meta[column] = sum(FULL[k] - hp[side, k] for k in TOWER_KEYS) / 20000
        meta[34:38] = 0.5, 1, 1, 0.5

    def _anywhere(self, number: int) -> bool:
        """Spells thrown at any tile; the Log and the barrel stay on our side."""
        name = self.vocab["card_names"][number]
        return bool(self.vocab["card_is_spell"][number]) and name not in ("Log", "BarbLog")

    def _events(self, words, f, s):
        for rank, (tick, card, x, y) in enumerate(s.events[:16]):
            number, sx, sy = self.number[card], round(x * 1000), round(y * 1000)
            words[24 + rank] = 1 << 16 | number | 1 << 17 | int(sx > 9000) << 18
            words[350 + rank] = sx | sy << 16
            row = f[24 + rank]
            row[[0, 1, 2]] = 1, abs(sx - 9000) / 9000, sy / 32000
            row[3] = (s.tick - tick) / 20 / EVENT_SECONDS
            row[[4, 10, 11]] = self.cost[card] / 10, rank / 16, 1

    def _field(self, words, f, s, hp):
        for i, (side, key) in enumerate((side, k) for side in ("mine", "enemy") for k in TOWER_KEYS):
            if not hp[side, key]:
                continue
            x, y = {"left": (3500, 6500), "right": (14500, 6500), "king": (9000, 3000)}[key]
            y = y if side == "mine" else 32000 - y
            self._token(words, f, i, TOWER_HEADS[key], x, y, hp[side, key] / FULL[key], side == "mine")
            f[40 + i, [6, 12, 13, 57]] = np.log1p(hp[side, key]) / 10, 1, 1, PRINCESS_TROOP / 256
        for i, unit in enumerate(s.units[:42]):
            x, y = (round(min(top, max(0.0, v)) * 1000) for v, top in ((unit.x, 18.0), (unit.y, 32.0)))
            self._token(words, f, 6 + i, unit.entity, x, y, unit.life, unit.mine)
            f[46 + i, [13, 14, 57]] = unit.building, unit.air, unit.card / 256

    @staticmethod
    def _token(words, f, i, head, x, y, life, mine):
        words[40 + i] = head | 1 << 16 | 1 << 17 | int(x > 9000) << 18
        words[[192 + i, 240 + i, 288 + i]] = x | y << 16
        row = f[40 + i]
        row[[0, 1, 2, 5, 9]] = mine, abs(x - 9000) / 9000, y / 32000, life, 1
        for column, source in M.LATER_COLUMNS:
            row[column] = row[source]
        row[list(M.ALIVE_COLUMNS)] = 1

