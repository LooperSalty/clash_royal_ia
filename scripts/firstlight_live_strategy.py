"""The FirstLight Hog 2.6 specialist as a strategy of the native runner.

Every decision is logged with what the model SEES (units as name@x,y) and what
it THINKS (p_act = probability of playing, value = critic, chosen card).

`brain.firstlight_obs` builds the observation, `brain.firstlight_v4_adapter`
runs the model; this module keeps what they need between frames (match clock,
play history, tower bars, LSTM state). Tiles count y from our back row, as
BuildABot's do: no flip. Barbarian Barrel is shown to the model as The Log.
"""

from __future__ import annotations

import importlib
from typing import Optional

from beatdown_strategy import Plan
from native_rl import LAST_ALLY_ROW, RIVER_ROW, SPELL_NAMES, TOWER_BARS, TowerMemory

PHASE = "firstlight26"
CHECKPOINT = "vendor/FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist2.pt"
TICKS_PER_S = 20
DECISION_TICKS = 5                    # the cadence the model was trained at (0.25 s)
REGULAR_SECONDS = 180
DECK = ("hog_rider", "musketeer", "cannon", "fireball", "barbarian_barrel", "ice_golem",
        "ice_spirit", "skeletons")
FORMS = {"musketeer": 2, "cannon": 1, "skeletons": 1}      # hero, evo, evo
# native_rl's tower keys ("ally_left") as the observation's ("left_ally").
TOWER_KEYS = {key: "_".join(reversed(key.split("_"))) for key in TOWER_BARS}


def _units(group) -> str:
    return ",".join(f"{d.unit.name}@({d.position.tile_x:.0f},{d.position.tile_y:.0f})"
                    for d in group)


class FirstLight26Strategy:
    """`decide(state, now) -> Plan` from the Hog 2.6 specialist."""

    name = "firstlight26"
    handles_spells = True            # the model casts its own spells

    def __init__(self, checkpoint=CHECKPOINT, deck_names=None, forms=None, device="cpu",
                 log=print):
        self.deck = list(deck_names or DECK)
        if sorted(self.deck) != sorted(DECK):
            raise ValueError(f"firstlight26 only plays Hog 2.6 (--deck hog26), got {self.deck}")
        self.forms = list(forms) if forms else [FORMS.get(card, 0) for card in self.deck]
        try:
            self._obs = importlib.import_module("brain.firstlight_obs")
            adapter = importlib.import_module("brain.firstlight_v4_adapter")
        except ImportError as exc:
            raise RuntimeError(
                f"FirstLight adapter unavailable ({exc}): it needs torch, royalesim and "
                "vendor/FirstLight_CR") from exc
        self._policy = adapter.load_specialist(str(checkpoint), device)
        self._log = log
        self.start_match(None)

    def start_match(self, now: Optional[float]) -> None:
        self.started = now
        self._state = self._policy.initial_state()
        self._history: list[tuple] = []
        self._towers = TowerMemory()
        self._last_tick: Optional[int] = None

    def _elapsed(self, now: float) -> float:
        return 0.0 if self.started is None else max(0.0, now - self.started)

    def played(self, card: str, tile, now: float) -> None:
        # shortcut: our plays only, the live view does not say when the enemy
        # played; add enemy entries once perception reports deployments.
        form = self.forms[self.deck.index(card)] if card in self.deck else 0
        tick = int(self._elapsed(now) * TICKS_PER_S)
        self._history = self._history + [(tick, 0, card, form, tile[0], tile[1])]

    def decide(self, state, now: float) -> Plan:
        elapsed = self._elapsed(now)
        tick = int(elapsed * TICKS_PER_S)
        # The runner loops faster than the model was trained to think.
        # shortcut: the runner does not call us during its 2 s play gap, so the
        # model's memory skips those frames; step it from `watch` if it matters.
        if self._last_tick is not None and tick - self._last_tick < DECISION_TICKS:
            return Plan(phase="wait", reason=self._reason)
        self._last_tick = tick
        hand = [state.cards[slot + 1].name for slot in range(4)]
        readings = {key: float(getattr(state.numbers, bar).number)
                    for key, bar in TOWER_BARS.items()}
        towers = {TOWER_KEYS[key]: value for key, value in self._towers.update(readings).items()}
        elixir = float(state.numbers.elixir.number)
        obs = self._obs.build_observation_v1(
            allies=state.allies, enemies=state.enemies, our_elixir=elixir, elapsed_s=elapsed,
            overtime=elapsed >= REGULAR_SECONDS, tower_hp=towers, hand=hand,
            next_card=state.cards[0].name, history=self._history, deck_names=self.deck,
            forms=self.forms)
        action, self._state, info = self._policy.act(obs, self._state)

        card = slot = tile = None
        verdict = "WAIT"
        if action is not None:
            slot, tile_x, tile_y = action
            card = hand[slot]
            if tile_y == RIVER_ROW and card not in SPELL_NAMES:
                tile_y = LAST_ALLY_ROW            # a troop cannot stand in the river
            tile = (tile_x, tile_y)
            verdict = f"PLAY {card} ({tile_x},{tile_y})"
            if card == "blank" or slot not in state.ready:
                verdict += " IGNORE: pas jouable"
                card = slot = tile = None
        self._reason = (
            f"FL2.6 t={elapsed:.1f}s p_act={info['p_act']:.2f} value={info['value']:+.2f} "
            f"card_id={info['card_id']} -> {verdict} | elixir={elixir:g} main={hand} "
            f"| vois ennemis=[{_units(state.enemies)}] allies=[{_units(state.allies)}]")
        self._log(self._reason)
        if card is None:
            return Plan(phase="wait", reason=self._reason)
        return Plan(phase=PHASE, card=card, slot=slot, tile=tile, reason=self._reason)
