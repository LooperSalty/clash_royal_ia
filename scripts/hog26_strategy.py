"""Hog 2.6 for the native runner: the upstream 2.6 brain on our perception.

`brain/policy.py` is the hand-written Hog 2.6 engine this project shipped
with (candidates scored by weights, placements from current 2.6 guidance).
Upstream ran it in `cr_bot.py` on BuildABot's unit detector; here it reads
the native runner's perception instead - the YOLO detector, side classifier
and tracker that won the 2026-11-06 vision A/B 16-12 against 8-20.

The user's 2.6 has the Barbarian Barrel where the brain expects The Log.
Both are two-elixir rolling spells for ground swarms; the brain places the
Log one tile in front of the swarm, which the barrel's shorter roll (about
4.5 tiles against 10) still carries through, so the brain is shown the
barrel as its Log and its Log is played as the barrel.

Grids: the brain counts y from the enemy King (`brain.arena.to_grid`), the
runner's BuildABot tiles from our back row; both put a cell on the same
pixel (checked against `mumu_buildabot_native.tile_centre`).
"""

from __future__ import annotations

from dataclasses import is_dataclass, replace
from types import SimpleNamespace
from typing import Optional

from beatdown_strategy import Plan
from brain import arena
from brain.policy import Brain, Candidate

CARD_ALIASES = {"barbarian_barrel": "the_log"}       # our card -> the brain's name
# The user's Cannon (2026-11-08): in the middle, on the attacker's side - or
# one tile further, which drags the attacker across to the other tower.
MIDDLE_X = {"left": 8, "right": 9}
ACROSS_X = {"left": 9, "right": 8}
# Our tower in the attacked lane this much weaker than the other: drag across.
PULL_ACROSS_GAP = 0.25
# Live 2026-11-08, first match: the barrel went five times at a lone unit, and
# a Fireball was thrown at a full tower at 0:15 only to unblock the hand.
CONFIG_OVERRIDES = {
    "log_min_units": 2,
    "cycle_unblock_exclude": ["hog_rider", "cannon", "the_log", "fireball"],
}


class Hog26Brain(Brain):
    """The upstream 2.6 brain with the user's corrections on top."""

    def reload_config(self) -> bool:
        changed = super().reload_config()
        if changed:
            self.config = {**self.config, **CONFIG_OVERRIDES}
        return changed

    def cannon_spot(self, lane: str) -> tuple[int, int]:
        y = arena.RIVER_Y + int(self.cfg("cannon_from_river", 4))
        obs = self.last_obs
        across = False
        if obs is not None:
            other = "right" if lane == "left" else "left"
            here_hp, other_hp = obs.ally_hp.get(lane, 1.0), obs.ally_hp.get(other, 1.0)
            # A destroyed tower (0) has nowhere to drag to or from.
            across = here_hp > 0 and other_hp > 0 and here_hp + PULL_ACROSS_GAP <= other_hp
        x = (ACROSS_X if across else MIDDLE_X)[lane if lane in MIDDLE_X else "left"]
        return arena.clamp(x, y)
REAL_NAMES = {alias: real for real, alias in CARD_ALIASES.items()}
GRID_MAX_X, GRID_MAX_Y = 17, 31
# A decide() this recent means the runner is feeding the brain every frame
# itself; watch() then has nothing to add.
WATCH_AFTER_SECONDS = 0.25


def brain_tile(x: float, y: float) -> tuple[int, int]:
    """A brain cell as the runner's BuildABot tile."""
    tile_x = max(0, min(GRID_MAX_X, int(round(x))))
    tile_y = max(0, min(GRID_MAX_Y, GRID_MAX_Y - int(round(y))))
    return tile_x, tile_y


def _as_brain_card(card):
    alias = CARD_ALIASES.get(getattr(card, "name", None))
    if alias is None:
        return card
    if is_dataclass(card):
        return replace(card, name=alias)
    return SimpleNamespace(**{**vars(card), "name": alias})


def brain_view(state, numbers=None):
    """The runner's state as the brain reads it, our cards under its names."""
    return SimpleNamespace(
        enemies=state.enemies, allies=state.allies,
        numbers=numbers if numbers is not None else state.numbers,
        cards=[_as_brain_card(card) for card in state.cards],
        ready=getattr(state, "ready", ()))


def _phase(candidate: Candidate) -> str:
    key = candidate.weight_key
    if key.startswith("defend"):
        return "défense"
    if "spell" in key or "finish" in key:
        return "sort"
    if "cycle" in key or "idle" in key:
        return "cycle"
    return "attaque"


class Hog26Strategy:
    """The 2.6 brain behind the runner's strategy interface."""

    name = "hog26"
    handles_spells = True           # the brain casts Fireball and the barrel itself

    def __init__(self, brain: Optional[Brain] = None):
        # learn=False: the experience book rewrites its weights file after
        # plays; a live A/B must compare fixed rules.
        self.brain = brain if brain is not None else Hog26Brain(learn=False)
        self.match_started: Optional[float] = None
        self.pending: Optional[Candidate] = None
        self.last_decide: Optional[float] = None

    def _elapsed(self, now: float) -> float:
        if self.match_started is None:
            self.match_started = now
        return max(0.0, now - self.match_started)

    def start_match(self, now: float) -> None:
        self.brain.reset()
        self.match_started = now
        self.pending = None
        self.last_decide = None

    def watch(self, state, now: float) -> None:
        """Called on frames where the runner will not ask for a play (the
        gap after one): the brain's tracker and enemy-elixir count still see
        them, as they did in `cr_bot`, which asked it every frame."""
        if self.last_decide is not None and now - self.last_decide < WATCH_AFTER_SECONDS:
            return
        self.brain.observe(brain_view(state), self._elapsed(now), now)

    def decide(self, state, now: float) -> Plan:
        self.last_decide = now
        candidate = self.brain.decide(brain_view(state), self._elapsed(now), now)
        self.pending = candidate
        if candidate is None:
            elixir = state.numbers.elixir.number
            return Plan(phase="économie",
                        reason=f"Cerveau 2.6 : rien qui vaille le coup, j'économise ({elixir}/10)")
        card = REAL_NAMES.get(candidate.card, candidate.card)
        tile = brain_tile(candidate.x, candidate.y)
        return Plan(phase=_phase(candidate), card=card, slot=candidate.slot, tile=tile,
                    reason=f"Cerveau 2.6 ({candidate.tag}, score {candidate.score:.1f}) : "
                           f"{card} en {tile}")

    def played(self, card: str, tile: tuple[int, int], now: float) -> None:
        """Only the card the brain asked for is confirmed to it: its cooldowns
        and committed elixir must not count a play it did not make."""
        candidate, self.pending = self.pending, None
        if candidate is not None and REAL_NAMES.get(candidate.card, candidate.card) == card:
            self.brain.confirm(candidate, now)
