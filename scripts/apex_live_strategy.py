"""Apex-18M as a strategy of the native runner (Hog 2.6).

Apex reads an engine's packet, with the simulated future of every card. The
detector's units, our hand and the opponent's cards seen are set up in its own
engine (arena/live/rebuild.py), which works that packet out; the published
decision rule draws the play. Every decision is logged as Everlight's are.
"""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
for folder in (str(ROOT), str(ROOT / "scripts")):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from beatdown_strategy import Plan  # noqa: E402
from enemy_elixir import (DOUBLE_ELIXIR_SECOND, MAX_ELIXIR, REGEN_SECONDS, TRIPLE_ELIXIR_SECOND,  # noqa: E402
                          card_cost)
from native_rl import LAST_ALLY_ROW, RIVER_ROW, SPELL_NAMES, TOWER_BARS, TowerMemory  # noqa: E402

TICKS_PER_S, DECISION_TICKS = 20, 5
DECK = {"hog_rider": "HogRider", "musketeer": "Musketeer", "cannon": "Cannon", "fireball": "Fireball",
        "barbarian_barrel": "BarbLog", "ice_golem": "IceGolemite", "ice_spirit": "IceSpirits", "skeletons": "Skeletons"}
# Names our detector and the engine do not share, and a card whose second unit has its own name.
NEW = {"berserker": "Berserker", "rune_giant": "GiantBuffer", "goblin_demolisher": "GoblinDemolisher",
       "goblin_machine": "GoblinMachine", "ronin": "Ronin", "suspicious_bush": "SuspiciousBush",
       "goblinstein": "Goblinstein", "spirit_empress": "MergeMaiden", "giant_snowball": "Snowball",
       "skeleton_army": "SkeletonArmy", "minion_horde": "MinionHorde", "goblin_gang": "GoblinGang"}
SECOND = {"rascal_girl"}


def _units(group) -> str:
    return ",".join(f"{d.unit.name}@({d.position.tile_x:.0f},{d.position.tile_y:.0f})" for d in group)


class Names:
    """BuildABot names -> the engine's cards and entity numbers."""

    def __init__(self):
        from arena.live.library import ENTITIES
        from brain.royalefish_adapter import NAME_MAP, UNIT_MAP
        self.library = json.loads(ENTITIES.read_text(encoding="utf-8"))
        self.cards = {**NAME_MAP, **{unit: card for unit, (card, _) in UNIT_MAP.items()}, **NEW}

    def card(self, name: str) -> Optional[str]:
        card = self.cards.get(name)
        return card if card in self.library else None

    def entity(self, name: str) -> Optional[tuple]:
        """(entity number, card number), None for what the engine lacks."""
        card = self.card(name)
        if card is None or not self.library[card]["entities"]:
            return None
        entities = sorted(self.library[card]["entities"].items(), key=lambda item: item[1]["first"])
        return int(entities[name in SECOND][0]), self.library[card]["id"]


class ApexLiveStrategy:
    name = "apex"
    handles_spells = True
    play_gap = 1.0

    def __init__(self, deck_names, checkpoint=None, device: str = "cuda", log=print, seed: int = 0):
        if sorted(deck_names) != sorted(DECK):
            raise ValueError(f"apex only plays Hog 2.6 (--deck hog26), got {deck_names}")
        from arena.engine import ACTOR, KIT
        from arena.live.rebuild import Board, load_engine
        from apex18m_decision import Settings
        from apex18m_torch import Apex18MActor
        self.actor = Apex18MActor(Path(checkpoint or ACTOR), device=device)
        self.settings = Settings(**json.loads((KIT / "weights" / "decision.json").read_text(encoding="utf-8"))["settings"])
        self.names, self._log, self.seed = Names(), log, seed
        self.new_board = partial(Board, load_engine(), list(DECK.values()))
        self.board = None
        self.enemy_elixir: Optional[float] = None       # the runner's estimate, set before each decision
        self.start_match(None)

    def start_match(self, now: Optional[float]) -> None:
        from apex18m_torch import init_seat_rng
        self.seed += 1
        self.started, self.rng = now, init_seat_rng(self.seed, 0)
        if self.board is not None:
            self.board.close()
        self.board = self.new_board()
        self._towers, self._events = TowerMemory(), []
        self._last_tick: Optional[int] = None
        self._elixir, self._spent, self._reason = 0, 0, "début"
        self._gained_at = now or 0.0                    # when our elixir last went up by one
        self._chosen, self._plays = None, []

    def _elapsed(self, now: float) -> float:
        return 0.0 if self.started is None else max(0.0, now - self.started)

    def played(self, card: str, tile, now: float) -> None:
        self._spent = card_cost(card)
        if card in DECK and self._chosen is not None:
            self._plays = self._plays + [(int(self._elapsed(now) * TICKS_PER_S), self._chosen, DECK[card], int(tile[0]), int(tile[1]))]

    def enemy_played(self, name: str, tile, now: float) -> None:
        card = self.names.card(name)
        if card is not None:
            x, y = min(18.0, max(0.0, tile[0] + 0.5)), min(32.0, max(0.0, tile[1] + 0.5))
            self._events = [(int(self._elapsed(now) * TICKS_PER_S), card, x, y)] + self._events

    def watch(self, state, now: float) -> None:
        """The frames between a play and the next decision still date our elixir."""
        self._read_elixir(state, now)

    def _own_elixir(self, read: int, now: float) -> float:
        """The number shown, plus the part of the next one that the time since the last gain tells.

        It reads 0 for a frame while a card is paid: count what is left.
        """
        left = max(0, self._elixir - self._spent)
        if read == 0 and self._spent:
            read = left
        if read > left or read >= MAX_ELIXIR:
            self._gained_at = now
        self._elixir, self._spent = read, 0
        elapsed = self._elapsed(now)
        rate = 3.0 if elapsed >= TRIPLE_ELIXIR_SECOND else 2.0 if elapsed >= DOUBLE_ELIXIR_SECOND else 1.0
        return min(MAX_ELIXIR, read + min(0.95, (now - self._gained_at) / REGEN_SECONDS[rate]))

    def _read_elixir(self, state, now: float) -> float:
        return self._own_elixir(int(state.numbers.elixir.number), now)

    def screen(self, state, now: float):
        from arena.live.rebuild import Piece, Seen
        pieces = []
        for group, mine in ((state.allies, True), (state.enemies, False)):
            for seen in group:
                known = self.names.entity(seen.unit.name)
                if known is None:
                    continue
                entity, card = known
                if mine and seen.unit.name == "barbarian":
                    card = self.names.library["BarbLog"]["id"]              # ours come out of the barrel
                pieces.append(Piece(entity, mine, seen.position.tile_x + 0.5, seen.position.tile_y + 0.5,
                                    float(getattr(seen, "hp_left", None) or 1.0), card=card))
        readings = {key: float(getattr(state.numbers, bar).number) for key, bar in TOWER_BARS.items()}
        shares = self._towers.update(readings)
        towers = {("mine" if key.startswith("ally") else "enemy", key.split("_")[1]): value for key, value in shares.items()}
        towers["mine", "king"] = towers["enemy", "king"] = 1.0         # its number only shows once it is hit
        return Seen(
            tick=int(self._elapsed(now) * TICKS_PER_S), elixir=self._read_elixir(state, now),
            hand=tuple(DECK.get(state.cards[slot + 1].name) for slot in range(4)), next_card=DECK.get(state.cards[0].name),
            towers=towers, pieces=tuple(pieces), events=tuple(self._events), enemy_elixir=self.enemy_elixir,
            plays=tuple(self._plays))

    def decide(self, state, now: float) -> Plan:
        from apex18m_decision import sample_action
        tick = int(self._elapsed(now) * TICKS_PER_S)
        if self._last_tick is not None and tick - self._last_tick < DECISION_TICKS:
            self._read_elixir(state, now)               # every frame dates the gains better
            return Plan(phase="wait", reason=self._reason)
        self._last_tick = tick
        view = self.screen(state, now)
        choice, cell, self.rng = sample_action(self.actor, *self.board.packet(view), self.rng, self.settings)
        card = slot = tile = None
        verdict = "WAIT"
        if 1 <= choice <= 4:
            slot = choice - 1
            card = state.cards[slot + 1].name
            tile_x, tile_y = cell % 18, cell // 18
            if tile_y == RIVER_ROW and card not in SPELL_NAMES:
                tile_y = LAST_ALLY_ROW
            tile = (tile_x, tile_y)
            verdict = f"PLAY {card} ({tile_x},{tile_y})"
            if card == "blank" or slot not in state.ready:
                verdict += " IGNORE: pas jouable"
                card = slot = tile = None
        self._chosen = slot
        self._reason = (f"APEX t={tick / TICKS_PER_S:.1f}s -> {verdict} | elixir={view.elixir:.1f} adverse={view.enemy_elixir} "
                        f"main={[state.cards[i + 1].name for i in range(4)]} "
                        f"| vois ennemis=[{_units(state.enemies)}] allies=[{_units(state.allies)}]")
        self._log(self._reason)
        if card is None:
            return Plan(phase="wait", reason=self._reason)
        return Plan(phase=self.name, card=card, slot=slot, tile=tile, reason=self._reason)
