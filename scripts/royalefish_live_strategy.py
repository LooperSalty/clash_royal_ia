"""A published RoyaleFish model as a strategy of the native runner.

`brain.royalefish_adapter` turns the live state into the model's input; this
module keeps what the model needs between frames (match clock, play history,
tower bars) and turns its (slot, cell) into a `Plan`.

The adapter's cells count y from our back row, as BuildABot tiles do: no flip
(unlike `native_rl`, whose simulator grid counts from the enemy side).
"""

from __future__ import annotations

import importlib
from typing import Optional

from beatdown_strategy import Plan
from native_rl import (LAST_ALLY_ROW, RIVER_ROW, SPELL_NAMES, TOWER_BARS,
                       TowerMemory)

PHASE = "royalefish"
GRID_W = 18
TICKS_PER_S = 20
REGULAR_SECONDS = 180
# native_rl's tower keys ("ally_left") as the adapter's ("left_ally").
TOWER_KEYS = {key: "_".join(reversed(key.split("_"))) for key in TOWER_BARS}


class RoyaleFishLiveStrategy:
    """`decide(state, now) -> Plan` from a RoyaleFish checkpoint."""

    name = "royalefish"
    handles_spells = True            # the model casts its own spells

    def __init__(self, checkpoint: str, deck_names: list[str], forms: list[int], device="cpu"):
        try:
            self.adapter = importlib.import_module("brain.royalefish_adapter")
        except ImportError as exc:
            raise RuntimeError(
                f"RoyaleFish adapter unavailable ({exc}): it needs brain/royalefish_adapter.py, "
                "royalesim, torch and vendor/RoyaleFish") from exc
        self.deck = list(deck_names)
        self.forms = list(forms)
        self.device = device
        self.model = self.adapter.load_model(str(checkpoint), device)
        self.started: Optional[float] = None
        self.history: list[tuple] = []
        self.towers = TowerMemory()

    def start_match(self, now: float) -> None:
        self.started = now
        self.history = []
        self.towers = TowerMemory()

    def _elapsed(self, now: float) -> float:
        return 0.0 if self.started is None else max(0.0, now - self.started)

    def played(self, card: str, tile, now: float) -> None:
        # shortcut: our plays only, the live view does not say when the enemy
        # played; add enemy entries once perception reports deployments.
        form = self.forms[self.deck.index(card)] if card in self.deck else 0
        tick = int(self._elapsed(now) * TICKS_PER_S)
        self.history = self.history + [(tick, 0, card, form, tile[0], tile[1])]

    def decide(self, state, now: float) -> Plan:
        elapsed = self._elapsed(now)
        hand = [state.cards[slot + 1].name for slot in range(4)]
        readings = {key: float(getattr(state.numbers, bar).number)
                    for key, bar in TOWER_BARS.items()}
        towers = {TOWER_KEYS[key]: value for key, value in self.towers.update(readings).items()}
        obs = self.adapter.build_v4_obs(
            allies=state.allies, enemies=state.enemies,
            our_elixir=float(state.numbers.elixir.number), elapsed_s=elapsed,
            overtime=elapsed >= REGULAR_SECONDS, tower_hp=towers, hand=hand,
            next_card=state.cards[0].name, history=self.history,
            deck_names=self.deck, forms=self.forms, device=self.device)
        slot, cell = self.adapter.act(self.model, obs, self.device)
        if slot < 0:
            return Plan(phase="wait", reason="RoyaleFish : j'attends")
        card = hand[slot]
        if card == "blank" or slot not in state.ready:
            return Plan(phase="wait", reason=f"RoyaleFish : {card} pas encore jouable")
        tile_y, tile_x = divmod(cell, GRID_W)
        if tile_y == RIVER_ROW and card not in SPELL_NAMES:
            tile_y = LAST_ALLY_ROW            # a troop cannot stand in the river
        tile = (tile_x, tile_y)
        return Plan(phase=PHASE, card=card, slot=slot, tile=tile,
                    reason=f"RoyaleFish : {card} en {tile}")
