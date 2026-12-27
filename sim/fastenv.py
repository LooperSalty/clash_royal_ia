"""The training battles in Rust (rust/sim), in the shape of `sim.vecenv`.

    vec = RustVecEnv(num_envs=64, deck=DECK_26)
    obs, masks = vec.reset()
    obs, masks, rewards, dones, infos = vec.step(actions)

Same observations, actions, mask and rewards as `VecClashEnv`. The battles are
RoyaleSim's instead of `sim/engine.py`'s, with what our live logs showed was
missing (2026-12-27): both sides at real card levels (a policy that won 96% at
equal levels won 52% against stronger units, its live record), the bot blind
for a while after each card it plays, and the hand refilled in place.

A policy trained here numbers its hand by the slots on screen. `native_rl`
renumbers them the old simulator's way unless the checkpoint says
`"hand": "slots"`, which `sim.train_ppo --engine rust` writes.
"""

from __future__ import annotations

import json
import re
import statistics
from functools import cache
from pathlib import Path

import numpy as np

try:
    import clash_sim
except ImportError as exc:
    raise ImportError("clash_sim is not built: see rust/sim/README.md") from exc

DATA = Path(__file__).resolve().parents[1] / "data"
# Our names that are not the engine's spelled differently.
ALIASES = {"thelog": "Log", "icegolem": "IceGolemite", "icespirit": "IceSpirits", "barbarianbarrel": "BarbLog",
           "firespirit": "FireSpirits", "elitebarbarians": "AngryBarbarians", "lumberjack": "RageBarbarian",
           "bandit": "Assassin", "archers": "Archer", "guards": "SkeletonWarriors", "xbow": "Xbow"}
# The Hog 2.6 account's cards, read on its deck page.
ACCOUNT_LEVELS = {"HogRider": 8, "Musketeer": 8, "IceSpirits": 8}
ACCOUNT_LEVEL = 7                      # every other card of it
TOWER_LEVEL = 9                        # both towers, live 2026-12-27
OPPONENT_LEVELS = (8, 10)              # units met live wore 8 and 9; 10 keeps it hard


@cache
def _engine_cards() -> dict[str, tuple[str, int]]:
    """key -> (engine name, elixir)."""
    return {_key(name): (name, cost) for name, cost in clash_sim.catalogue()}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def engine_card(name: str) -> str | None:
    """The engine's name of one of our cards, None when it has no such card."""
    key = _key(name)
    if key in ALIASES:
        return ALIASES[key]
    found = _engine_cards().get(key)
    return found[0] if found else None


def style_of(deck: list[str]) -> str:
    """How the scripted opponent plays an engine-named deck (as sim.meta_decks)."""
    average = statistics.mean(_engine_cards()[_key(card)][1] for card in deck)
    tanks = {"Golem", "LavaHound", "Giant", "Pekka", "ElectroGiant", "GoblinGiant", "RoyalGiant", "MegaKnight"}
    if tanks & set(deck) and average > 3.6:
        return "beatdown"
    return "cycle" if average <= 3.3 else "control"


@cache
def deck_pool(kind: str) -> tuple:
    """(style, eight engine cards) of the `live` or `meta` decks the engine can play."""
    file = {"live": "live_decks.json", "meta": "meta_decks.json"}[kind]
    decks = json.loads((DATA / file).read_text(encoding="utf-8"))["decks"]
    known = [[engine_card(card) for card in deck] for deck in decks]
    playable = [deck for deck in known if None not in deck and len(set(deck)) == 8]
    if not playable:
        raise ValueError(f"no deck of data/{file} can be played by the engine")
    return tuple((style_of(deck), tuple(deck)) for deck in playable)


class RustVecEnv:
    """`num_envs` battles against scripted opponents, stepped together."""

    def __init__(self, num_envs: int, deck: list[str], base_seed: int = 0, opponent: str = "live",
                 rewards=None, levels: list[int] | None = None, tower_level: int = TOWER_LEVEL,
                 opponent_levels: tuple[int, int] = OPPONENT_LEVELS, after_play_ms: int = 1000,
                 threads: int = 8):
        from sim.env import ACTIONS, NUM_PLANES, NUM_SCALARS, RewardWeights
        if (clash_sim.ACTIONS, clash_sim.NUM_PLANES, clash_sim.NUM_SCALARS) != (ACTIONS, NUM_PLANES, NUM_SCALARS):
            raise RuntimeError("rust/sim and sim/env.py no longer agree: rebuild clash_sim")
        cards = [engine_card(card) for card in deck]
        if None in cards or len(set(cards)) != 8:
            raise ValueError(f"not eight distinct cards of the engine: {deck}")
        weights = rewards or RewardWeights()
        if weights.elixir_traded or weights.step_cost or weights.draw:
            raise ValueError("elixir_traded, step_cost and draw rewards are not in rust/sim")
        if (weights.tower_damage_taken, weights.crown_against, weights.loss) != (
                -weights.tower_damage_dealt, -weights.crown_for, -weights.win):
            raise ValueError("rust/sim takes back exactly what it gives: set symmetric rewards")
        self.num_envs = num_envs
        self._battles = clash_sim.VecBattle(
            num_envs, base_seed, cards, levels or [ACCOUNT_LEVELS.get(card, ACCOUNT_LEVEL) for card in cards],
            tower_level, [(style, list(d)) for style, d in deck_pool(opponent)], tuple(opponent_levels),
            (weights.tower_damage_dealt, weights.crown_for, weights.win, weights.illegal_action),
            after_play_ms=after_play_ms, threads=threads)
        self._shapes = ((num_envs, NUM_PLANES, 32, 18), (num_envs, NUM_SCALARS), (num_envs, ACTIONS))

    def _read(self, look) -> tuple[dict, np.ndarray]:
        planes, scalars, masks = look
        shapes = self._shapes
        return ({"planes": np.frombuffer(planes, np.float32).reshape(shapes[0]),
                 "scalars": np.frombuffer(scalars, np.float32).reshape(shapes[1])},
                np.frombuffer(masks, np.uint8).reshape(shapes[2]).astype(bool))

    @property
    def dropped(self) -> int:
        """Battles the engine gave up on, counted as draws."""
        return self._battles.dropped

    def reset(self) -> tuple[dict, np.ndarray]:
        return self._read(self._battles.observe())

    def step(self, actions) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """As VecClashEnv: a finished battle is replaced, its result left in `infos`."""
        look, rewards, ended = self._battles.step([int(a) for a in actions])
        obs, masks = self._read(look)
        dones = np.zeros(self.num_envs, bool)
        infos: list[dict] = [{} for _ in range(self.num_envs)]
        for index, result, ours, theirs in ended:
            dones[index] = True
            infos[index] = {"result": {1: "bottom", -1: "top"}.get(result, "draw"), "crowns": (ours, theirs)}
        return obs, masks, np.array(rewards, np.float32), dones, infos

    def close(self) -> None:
        self._battles = None


def evaluate(network, device, episodes: int = 64, seed: int = 900_000, **options) -> dict:
    """Greedy play, one battle per seat: the first result of each counts."""
    import torch
    from sim.train_ppo import masked_distribution
    vec = RustVecEnv(num_envs=episodes, base_seed=seed, **options)
    obs, masks = vec.reset()
    results: list[dict | None] = [None] * episodes
    plays = 0
    while None in results:
        with torch.no_grad():
            logits, _ = network(torch.from_numpy(obs["planes"]).to(device), torch.from_numpy(obs["scalars"]).to(device))
            actions = masked_distribution(logits, torch.from_numpy(masks).to(device)).probs.argmax(1).cpu().numpy()
        plays += sum(int(a) > 0 for a, r in zip(actions, results) if r is None)
        obs, masks, _, dones, infos = vec.step(actions)
        results = [info if r is None and done else r for r, done, info in zip(results, dones, infos)]
    count = [r["result"] for r in results]
    return {"wins": count.count("bottom"), "losses": count.count("top"), "draws": count.count("draw"),
            "crowns_for": sum(r["crowns"][0] for r in results), "crowns_against": sum(r["crowns"][1] for r in results),
            "hog_share": 0.0, "plays_per_match": plays / episodes}


def benchmark(num_envs: int = 128, steps: int = 200) -> float:
    """Decisions a second, random legal play."""
    import time
    from sim.env import DECK_26
    vec, rng = RustVecEnv(num_envs=num_envs, deck=DECK_26), np.random.default_rng(0)
    _, masks = vec.reset()
    started, battles = time.perf_counter(), 0
    for _ in range(steps):
        noise = rng.random(masks.shape, np.float32) * masks
        noise[:, 0] *= 1.5                    # hold now and then, elixir has to come back
        _, masks, _, dones, _ = vec.step(noise.argmax(1))
        battles += int(dones.sum())
    seconds = time.perf_counter() - started
    print(f"{num_envs * steps / seconds:,.0f} decisions/s, {battles} battles ended, {vec.dropped} dropped")
    return num_envs * steps / seconds


if __name__ == "__main__":
    benchmark()
