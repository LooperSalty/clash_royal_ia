"""Apex playing from the screen through the rebuilt position, for arena.duel and the checks here."""
from __future__ import annotations

import sys
from dataclasses import replace
from hashlib import blake2b

import numpy as np

from arena.engine import HOG_BARREL, ROOT
from arena.live.mask import Errors, _features, unbf16
from arena.live.rebuild import Board, Piece, Seen, load_engine
from arena.players import COMMAND_DELAY, Apex

sys.path.insert(0, str(ROOT / "scripts"))


def _guess(engine, events, tick: int, luck, error: float) -> float:
    """The live bot's count of the opponent's elixir: a share of the cards missed, as many billed for nothing."""
    from enemy_elixir import EnemyElixir
    count, costs, numbers = EnemyElixir(), engine.raw.vocab["card_cost"], engine.raw.vocab["name_to_v2_card"]
    count.start(0.0)
    bills = [(e[0], costs[numbers[e[1]]]) for e in events if luck(e) >= error]
    bills += [(e[0] + 100, 3) for e in events if luck(("nothing", *e)) < error]
    for at, cost in sorted(bills):
        if at <= tick:
            count.value_at(at / 20)
            count.elixir = max(0.0, count.elixir - cost)
    return count.value_at(tick / 20)


def look(engine, words, match, seat: int, rng=None, errors: Errors = Errors()) -> Seen:
    """What the live bot would have noted of this packet; `rng` None: a perfect eye."""
    view, f, pieces = engine.view(words), unbf16(_features(np.asarray(words)[None])[0]), []
    for t in range(46, 88):
        if not words[t] >> 16 & 1 or not f[t, 9]:
            continue
        x, y, mine = (int(words[152 + t]) & 0xFFFF) / 1000, (int(words[152 + t]) >> 16) / 1000, bool(f[t, 0])
        if rng is not None:
            if rng.random() < errors.missed:
                continue
            x, y = x + rng.normal(0, errors.shift), y + rng.normal(0, errors.shift)
            mine = mine != (rng.random() < errors.flipped)
        pieces.append(Piece(int(words[t]) & 0xFFFF, mine, x, y, float(f[t, 5]), bool(f[t, 16]) and rng is None, round(f[t, 57] * 256)))
    elixir = float(f[0, 8]) * 10 if rng is None else None
    events = [(tick + COMMAND_DELAY, card, x + 0.5, y + 0.5) if side == seat else (tick + COMMAND_DELAY, card, 17.5 - x, 31.5 - y)
              for tick, side, card, x, y in reversed(match.plays) if side != seat and tick + COMMAND_DELAY <= view.tick]
    if rng is not None:
        luck = lambda event: int.from_bytes(blake2b(repr(event).encode(), digest_size=4).digest(), "little") / 2**32  # noqa: E731
        elixir = _guess(engine, events, view.tick, luck, errors.event)
        cards = engine.raw.vocab["card_names"]
        ghosts = [(e[0] + 100, cards[1 + int(luck(("card", *e)) * 100)], *e[2:]) for e in events if luck(("nothing", *e)) < errors.event]
        events = [e for e in events if luck(e) >= errors.event]
        events = sorted(events + [e for e in ghosts if e[0] <= view.tick], reverse=True)
    plays = tuple((tick, view.hand.index(card) if card in view.hand else 0, card, x, y) for tick, side, card, x, y in match.plays if side == seat)
    flying = {card for tick, _, card, _, _ in plays if view.tick - tick < COMMAND_DELAY}       # gone from the screen's hand
    return Seen(view.tick, view.elixir if rng is None else min(10.0, max(0.0, view.elixir + rng.normal(0, 0.15))), tuple(None if h in flying else h or None for h in view.hand), view.next_card,
                {k: share for k, (_, share) in view.towers.items()}, tuple(pieces), tuple(events), elixir, plays)


class ApexRebuilt(Apex):
    def __init__(self, noisy: bool = True, enemy_floor: float = 0.0, device: str = "cpu"):
        super().__init__(device)
        self.enemy_floor = enemy_floor          # an opponent thought richer: fewer plays
        self.noisy, self.engine, self.board = noisy, load_engine(), None

    def reset(self, seat, deck, seed):
        super().reset(seat, deck, seed)
        if list(deck[0] if isinstance(deck, tuple) else deck) != list(HOG_BARREL):
            raise ValueError("only wired for the account's Hog 2.6 (arena.duel --base)")
        if self.board is not None:
            self.board.close()
        self.seat, self.board = seat, Board(self.engine, HOG_BARREL)
        self.eye = np.random.default_rng(seed * 2 + seat) if self.noisy else None

    def act(self, match, words, effects, view):
        seen = look(self.engine, words, match, self.seat, self.eye)
        built, simulated = self.board.packet(replace(seen, enemy_elixir=max(seen.enemy_elixir, self.enemy_floor)))
        slot, tile = super().act(match, built, simulated, view)
        if 1 <= slot <= 4 and not (view.playable[slot - 1] and view.tiles[slot - 1, tile // 18, tile % 18]):
            return 0, 0
        return slot, tile
