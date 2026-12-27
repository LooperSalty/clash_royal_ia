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
import os
from typing import Optional

from beatdown_strategy import Plan
from enemy_elixir import card_cost
from native_rl import LAST_ALLY_ROW, RIVER_ROW, SPELL_NAMES, TOWER_BARS, TowerMemory

CHECKPOINT = "vendor/FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist2.pt"
TICKS_PER_S = 20
DECISION_TICKS = 5                    # the cadence the model was trained at (0.25 s)
REGULAR_SECONDS = 180
DECK = ("hog_rider", "musketeer", "cannon", "fireball", "barbarian_barrel", "ice_golem",
        "ice_spirit", "skeletons")
FORMS = {"skeletons": 1}      # the account's only evolution (deck page, 2026-12-26); 2 would be a hero
# native_rl's tower keys ("ally_left") as the observation's ("left_ally").
TOWER_KEYS = {key: "_".join(reversed(key.split("_"))) for key in TOWER_BARS}


def _units(group) -> str:
    return ",".join(f"{d.unit.name}@({d.position.tile_x:.0f},{d.position.tile_y:.0f})"
                    for d in group)


class FirstLight26Strategy:
    """`decide(state, now) -> Plan` from the Hog 2.6 specialist."""

    name = "firstlight26"
    handles_spells = True            # the model casts its own spells
    checkpoint = CHECKPOINT
    folder = "FirstLight_CR"         # under vendor/: the code this checkpoint belongs to
    play_delay = 0                   # ticks a card is known to be on its way, 0 = never told
    sample = False                   # draw from the model's own odds instead of the likeliest

    def __init__(self, checkpoint=None, deck_names=None, forms=None, device=None,
                 log=print):
        self.deck = list(deck_names or DECK)
        if sorted(self.deck) != sorted(DECK):
            raise ValueError(f"{self.name} only plays Hog 2.6 (--deck hog26), got {self.deck}")
        self.forms = list(forms) if forms else [FORMS.get(card, 0) for card in self.deck]
        os.environ["FIRSTLIGHT_DIR"] = self.folder      # read when the two modules load
        try:
            self._obs = importlib.import_module("brain.firstlight_obs")
            adapter = importlib.import_module("brain.firstlight_v4_adapter")
        except ImportError as exc:
            raise RuntimeError(
                f"FirstLight adapter unavailable ({exc}): it needs torch, royalesim and "
                "vendor/FirstLight_CR") from exc
        # On the CPU a decision took 16 cores for as long (2026-12-27: 607 ms of CPU, 32 on the GPU).
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._policy = adapter.load_specialist(str(checkpoint or self.checkpoint), device)
        self._policy.sample = self.sample or self._policy.sample
        self._log = log
        self.start_match(None)

    def start_match(self, now: Optional[float]) -> None:
        self.started = now
        self._state = self._policy.initial_state()
        self._history: list[tuple] = []
        self._towers = TowerMemory()
        self._last_tick: Optional[int] = None
        self._elixir = 0.0               # last believed reading
        self._spent = 0                  # cost of a card played since

    def _elapsed(self, now: float) -> float:
        return 0.0 if self.started is None else max(0.0, now - self.started)

    def _own_elixir(self, read: float) -> float:
        """The number shrinks as a card is paid and reads 0 for a frame (34 of the
        35 cards of 2026-12-26): count what is left instead."""
        if read == 0 and self._spent:
            read = max(0.0, self._elixir - self._spent)
        self._elixir, self._spent = read, 0
        return read

    def played(self, card: str, tile, now: float) -> None:
        form = self.forms[self.deck.index(card)] if card in self.deck else 0
        self._spent = card_cost(card)
        tick = int(self._elapsed(now) * TICKS_PER_S)
        self._history = self._history + [(tick, 0, card, form, tile[0], tile[1])]

    def enemy_played(self, name: str, tile, now: float) -> None:
        """A card the opponent was seen putting down (native_perception.enemy_plays)."""
        x, y = (min(top, max(0, int(value))) for value, top in zip(tile, (17, 31)))
        self._history = self._history + [(int(self._elapsed(now) * TICKS_PER_S), 1, name, 0, x, y)]

    def watch(self, state, now: float) -> None:
        """The runner is still playing our last card: keep the model's memory running."""
        self.decide(state, now)

    def decide(self, state, now: float) -> Plan:
        elapsed = self._elapsed(now)
        tick = int(elapsed * TICKS_PER_S)
        # The runner loops faster than the model was trained to think.
        if self._last_tick is not None and tick - self._last_tick < DECISION_TICKS:
            return Plan(phase="wait", reason=self._reason)
        self._last_tick = tick
        hand = [state.cards[slot + 1].name for slot in range(4)]
        readings = {key: float(getattr(state.numbers, bar).number)
                    for key, bar in TOWER_BARS.items()}
        towers = {TOWER_KEYS[key]: value for key, value in self._towers.update(readings).items()}
        elixir = self._own_elixir(float(state.numbers.elixir.number))
        obs = self._obs.build_observation_v1(
            allies=state.allies, enemies=state.enemies, our_elixir=elixir, elapsed_s=elapsed,
            overtime=elapsed >= REGULAR_SECONDS, tower_hp=towers, hand=hand,
            next_card=state.cards[0].name, history=self._history, deck_names=self.deck,
            forms=self.forms, play_delay=self.play_delay)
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
        return Plan(phase=self.name, card=card, slot=slot, tile=tile, reason=self._reason)


class EverlightStrategy(FirstLight26Strategy):
    """FirstLight's general model trained with the game's real 1 s play delay.

    With the live view's gaps in simulation (research/bench/firstlight_gap.py) it
    won 14 of 24 games, 21 without the 2 s pause after a play and 19 when it knew
    the enemy's cards; the Hog specialist won 1 of 10 (2026-12-25, sampled play).
    """

    name = "everlight"
    checkpoint = "vendor/FirstLight_CR_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt"
    folder = "FirstLight_CR_delay"
    play_delay = 20
    sample = True
    play_gap = 1.0                   # s before the next card: its own landing time, not the runner's 2 s
