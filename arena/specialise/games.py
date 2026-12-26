"""Many Hog 2.6 games at once: the learner on one seat, the general Apex on the other."""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass

import numpy as np
import torch

from arena.engine import HOG, HOG_BARREL, HOG_EVO, HOG_HERO, KIT, ROOT

sys.path.insert(0, str(ROOT / "vendor" / "CR-Kata-v2"))
from sim.crsim_vecenv_v2 import CrSimVecEnvV2, V4Batch  # noqa: E402
from train_v2.contracts import DeckSpecV2  # noqa: E402

BUILD = KIT / "engine" / "build"
GAMMA = 0.9998                      # per decision (0.25 s), as in Apex's own training
SHAPING = 0.2                       # potential-based: tower lead speeds learning, the best play is unchanged
FULL_TOWERS = np.array([3052, 3052, 4824] * 2, np.float32)
# (share of games, deck): mostly the account's own version, then the common one, then its evolved form
OWN_DECKS = ((0.6, (HOG_BARREL, (), ())), (0.25, (HOG, (), ())), (0.15, (HOG, HOG_EVO, HOG_HERO)))


@dataclass(frozen=True)
class Step:
    reward: np.ndarray      # learner's, shaping included
    done: np.ndarray
    won: np.ndarray         # 1 / 0.5 / 0 where done
    deck: np.ndarray        # opponent deck index of the game that was just played


def _potential(towers: np.ndarray, seat: np.ndarray) -> np.ndarray:
    share = towers / FULL_TOWERS
    lead = (share[:, :3].sum(1) - share[:, 3:].sum(1)) / 3
    return SHAPING * np.where(seat == 0, lead, -lead)


class Games:
    """`words`/`effects`: every learner row first, then every opponent row, on the GPU."""

    def __init__(self, count: int, threads: int, seed: int, own=OWN_DECKS, device: str = "cuda"):
        self.env = CrSimVecEnvV2(count, num_threads=threads, seed=seed, include_privileged=False, ghost_horizon=60,
                                 ghost_idle_mode=1, tables_bin_path=BUILD / "tables_17.456.261210.bin",
                                 lib_path=BUILD / "libcrsim_v2.dll", auto_reset=False)
        self.count, self.device, self.own = count, device, own
        self.rng = np.random.default_rng(seed)
        ids = json.loads((KIT / "runtime" / "card_vocab_v4.json").read_text(encoding="utf-8"))["name_to_v2_card"]
        self.ids = ids
        table = json.loads((ROOT / "data" / "top_decks.json").read_text(encoding="utf-8"))["decks"]
        self.rivals = [self._spec((d["cards"], (), ())) for d in table]
        weights = np.array([math.sqrt(d["played"]) for d in table])       # common decks more, rare ones still seen
        self.weights = weights / weights.sum()
        self.own_specs = [self._spec(deck) for _, deck in own]
        self.seat = np.arange(count) % 2                    # learner's physical seat, fixed per game slot
        rows = np.arange(count)
        self.order = np.concatenate((self.seat * count + rows, (1 - self.seat) * count + rows))
        # the first deal is staged before the reset, the next one right after it
        self.playing = self._stage(np.ones(count, bool))
        self.env.reset(seed=seed)
        self.next = self._stage(np.ones(count, bool))
        self.batch = V4Batch(count)
        self.env.pack_v4(out=self.batch)
        self._load()

    def _spec(self, deck) -> DeckSpecV2:
        cards, evo, hero = deck
        flags = tuple(1 if i in evo else 2 if i in hero else 0 for i in range(8))
        return DeckSpecV2(card_ids=tuple(self.ids[c] for c in cards), slot_flags=flags, is_modern=any(flags))

    def _stage(self, where: np.ndarray) -> np.ndarray:
        """Decks of the next game of the slots in `where`; the engine deals them when the current one ends."""
        rival = self.rng.choice(len(self.rivals), self.count, p=self.weights)
        own = self.rng.choice(len(self.own), self.count, p=[share for share, _ in self.own])
        mine, theirs = [self.own_specs[i] for i in own], [self.rivals[i] for i in rival]
        blue = [m if s == 0 else t for m, t, s in zip(mine, theirs, self.seat)]
        red = [t if s == 0 else m for m, t, s in zip(mine, theirs, self.seat)]
        self.env.set_env_decks_batch(blue, red, env_mask=where)
        for i in np.flatnonzero(where):
            self.env.set_env_next_seed(int(i), int(self.rng.integers(1 << 62)))
        return rival

    def _load(self) -> None:
        if self.batch.fault.any():
            raise RuntimeError(f"engine fault in games {np.flatnonzero(self.batch.fault).tolist()}")
        to = lambda a: torch.from_numpy(a[self.order].view(np.int32)).to(self.device, non_blocking=True)  # noqa: E731
        self.words, self.effects = to(self.batch.packed), to(self.batch.oracle)

    def step(self, slots: np.ndarray, tiles: np.ndarray) -> Step:
        """Actions in the order of `words`: learner rows, then opponent rows."""
        slot, tile = np.empty(2 * self.count, np.int32), np.empty(2 * self.count, np.int32)
        slot[self.order], tile[self.order] = slots, tiles
        n = self.count
        self.env.step_v4(slot[:n], tile[:n], slot[n:], tile[n:], out=self.batch)
        if not self.batch.accepted.all():
            raise RuntimeError("the engine refused an action the mask allowed")
        meta = self.batch.meta
        done = meta["done"].copy()
        result = np.where(self.seat == 0, meta["winner"], -meta["winner"]) * done
        after = np.where(done, 0.0, _potential(meta["curr_towers_hp"], self.seat))
        reward = result + GAMMA * after - _potential(meta["prev_towers_hp"], self.seat)
        step = Step(reward.astype(np.float32), done, (result + 1) / 2, self.playing.copy())
        if done.any():
            self.playing = np.where(done, self.next, self.playing)
            staged = self._stage(done)
            self.next = np.where(done, staged, self.next)
        self._load()
        return step

    def close(self) -> None:
        self.env.close()
