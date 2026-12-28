"""One worker's games for stage 2: the Hog 2.6 learner on one seat, a rival on the other.

The process owns no network. Each quarter second it sends what every seat sees and
gets the actions back. A game that ends waits for the next multiple of `STEPS`
decisions, so that the sequences learned never hold two games.
"""
from __future__ import annotations

import json
import pickle
import random
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

STEPS = 32                      # decisions in a row the network learns from
FIRST_TICK = 90                 # the model decides from there
# Rewards: the result, the change of the tower lead, elixir wasted at the top of the bar.
TOWERS, WASTE, GRACE, FULL = 0.5, 0.002, 4, 9.9
# Who the rival is. "exam" is the untouched Everlight on decks drawn evenly: its score is the progress.
RIVALS = (("current", 0.65), ("exam", 0.35))
MIRROR = 0.15                   # of the games that are no exam
EVEN = 0.3                      # share of the deck draw that ignores how hard a deck is
# Mistakes of our vision, on the learner's side only.
MISS, FLIP, RENAME = 0.05, 0.02, 0.01


@dataclass
class Game:
    match: object
    seats: list                 # learner, rival
    rival: str
    deck: int                   # index of the rival's deck, -1 for the mirror
    lead: float = 0.0
    waited: int = 0
    seen: int = 0
    full: int = 0
    over: bool = False
    batches: list = field(default_factory=lambda: [None, None])
    views: list = field(default_factory=lambda: [None, None])


def lead_of(view) -> float:
    """Our share of tower life minus theirs, in [-1, 1], a fallen tower counting once more."""
    total = 0.0
    for sign, side in ((1, "mine"), (-1, "enemy")):
        shares = [view.towers[side, key][1] for key in ("left", "right", "king")]
        total += sign * sum(share + (share > 0) for share in shares) / 6
    return total


def draw_weights(scores) -> np.ndarray:
    """How often each deck is met: the more it beats us the more often."""
    hard = 1.05 - np.asarray(scores, float)
    return EVEN / len(hard) + (1 - EVEN) * hard / hard.sum()


def blurred(view, rng, names):
    """`view` as our vision would have read it."""
    units = []
    for unit in view.units:
        if rng.random() < MISS:
            continue
        if rng.random() < FLIP:
            unit = replace(unit, mine=not unit.mine)
        if rng.random() < RENAME:
            unit = replace(unit, card=rng.choice(names))
        units.append(unit)
    return replace(view, units=tuple(units))


class Table:
    def __init__(self, count: int, seed: int, chair=None):
        from arena import players
        from arena.engine import HOG_BARREL, ROOT, Engine
        from arena.everlight26.duel import _Seat
        self.chair = chair or _Seat(players.EVERLIGHT, sample=True, play_delay=players.COMMAND_DELAY)
        self.chair.policy = None                 # the network's process decides
        from brain import firstlight_v4_adapter
        self.adapter, self.engine, self.hog = firstlight_v4_adapter, Engine(), HOG_BARREL
        table = json.loads((ROOT / "data" / "top_decks.json").read_text(encoding="utf-8"))["decks"]
        self.decks = [d["cards"] for d in table if self.chair.covers(d["cards"])]
        self.names, self.rng = sorted(self.chair.slug), random.Random(seed)
        self.weights, self.serial = np.full(len(self.decks), 1 / len(self.decks)), seed * 1_000_000
        self.games = [self.deal() for _ in range(count)]

    def deal(self) -> Game:
        from arena.engine import Match
        rng, self.serial = self.rng, self.serial + 1
        rival = rng.choices([name for name, _ in RIVALS], [share for _, share in RIVALS])[0]
        if rival == "exam":
            deck = rng.randrange(len(self.decks))
        else:
            deck = -1 if rng.random() < MIRROR else rng.choices(range(len(self.decks)), self.weights)[0]
        cards = [self.hog, self.hog if deck < 0 else self.decks[deck]]
        learner = rng.randrange(2)
        order = (0, 1) if learner == 0 else (1, 0)
        match = Match(self.engine, *(self.engine.deck(cards[i]) for i in order), self.serial)
        seats = [self.chair.sit(learner if i == 0 else 1 - learner, cards[i], self.serial, "") for i in (0, 1)]
        game = Game(match, seats, rival, deck)
        while self.engine.view(match.packet(0)[0]).tick < FIRST_TICK:
            match.step()
        return game

    def look(self) -> tuple[list, list]:
        """(one-row batch, first look of its game) of every learner, then of every rival."""
        batches, starts = [], []
        for i in (0, 1):
            for game in self.games:
                seat, start = game.seats[i], False
                if not game.over:
                    words, effects = game.match.packet(seat.seat)
                    view = self.engine.view(words)
                    seat.policy.obs = None
                    seat.act(game.match, words, effects, blurred(view, self.rng, self.names) if i == 0 else view)
                    obs = seat.policy.obs
                    if seat.tensorizer is None:
                        start = True
                        me = next(p for p in obs.players if p.owner == 0)
                        seat.tensorizer = self.adapter._tensorizer(me.deck, tuple(me.metadata["form_availability"]))
                        seat.tensorizer.start_episode(obs)
                        if i == 0:
                            game.lead = lead_of(view)
                    game.batches[i], game.views[i] = seat.tensorizer.tensorize(obs, validate=False), view
                    # Keyed by objects made anew for every look, it never hits and would hold
                    # a whole game's looks: 2 GB a process.
                    seat.tensorizer._placement_tensor_cache.clear()
                batches.append(game.batches[i])
                starts.append(start)
        return batches, starts

    def play(self, actions) -> tuple[np.ndarray, np.ndarray, list]:
        """Do what the networks chose, one row a seat in look()'s order: (reward, game over, results)."""
        count = len(self.games)
        reward, done, results = np.zeros(count, np.float32), np.zeros(count, bool), []
        for row in range(2 * count):
            game, i = self.games[row % count], row // count
            if game.over:
                continue
            seat, action = game.seats[i], actions.narrow_batch(row, 1)
            tensorizer = seat.tensorizer
            decoded = self.adapter.decode_action_sequence_v4(
                action, game.batches[i].candidates, row=0, observation=seat.policy.obs, catalog=tensorizer.catalog,
                deck=tensorizer.deck, card_costs=tensorizer.card_costs,
                ability_id_by_vocab_id=tensorizer.ability_id_by_vocab_id, config=tensorizer.config)
            tensorizer.record_action(action, game.batches[i], validate=False)
            card = next((a for a in decoded.actions if a.kind == self.adapter.ActionKind.PLAY_CARD), None)
            if card is not None:
                slot, (x, y), view = card.hand_slot, card.target_grid, game.views[i]
                if view.playable[slot] and view.tiles[slot, y, x]:
                    game.match.play(seat.seat, (slot + 1, y * 18 + x), view)
        for k, game in enumerate(self.games):
            if game.over:
                continue
            full = game.views[0].elixir >= FULL
            game.seen, game.full = game.seen + 1, game.full + full
            game.waited = game.waited + 1 if full else 0
            game.match.step()
            lead = lead_of(self.engine.view(game.match.packet(game.seats[0].seat)[0]))
            reward[k] = TOWERS * (lead - game.lead) - WASTE * (game.waited > GRACE)
            game.lead = lead
            if game.match.over():
                winner, _ = game.match.result()
                won = winner if game.seats[0].seat == 0 else -winner
                # The towers' part is given back at the end: only the result is worth something in itself.
                reward[k] += won - TOWERS * lead
                done[k] = game.over = True
                cards = Counter(p[2] for p in game.match.plays if p[1] == game.seats[0].seat)
                results.append(dict(rival=game.rival, deck=game.deck, score=(won + 1) / 2, decisions=game.seen,
                                    full=game.full, plays=cards.total(), hogs=cards["HogRider"], fireballs=cards["Fireball"]))
                game.match.close()
        return reward, done, results

    def refill(self) -> None:
        self.games = [self.deal() if game.over else game for game in self.games]


def set_priority(level: int) -> None:
    """Windows priority class of this process: 0x4000 below normal, 0x8000 above."""
    import ctypes
    import sys
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), level)


def work(pipes, count: int, seed: int) -> None:
    """A table of `count` games behind every pipe: send looks, receive actions, until the other end closes."""
    from multiprocessing.connection import wait
    import torch
    torch.set_num_threads(1)
    set_priority(0x4000)                       # the network's process must never wait for a core
    tables, chair = {}, None
    for i, pipe in enumerate(pipes):
        tables[pipe] = Table(count, seed * 10 + i, chair)
        chair = tables[pipe].chair
    from native_runner.training.v4.tensors import concatenate_padded_tensor_records
    steps = dict.fromkeys(pipes, 0)

    def show(pipe, reward, done, results) -> None:
        table = tables[pipe]
        if steps[pipe] % STEPS == 0:
            table.refill()
        batches, starts = table.look()
        pipe.send_bytes(pickle.dumps(dict(
            batch=concatenate_padded_tensor_records(tuple(batches)).to_storage(), starts=np.array(starts),
            valid=np.array([not game.over for game in table.games]), rivals=[game.rival for game in table.games],
            reward=reward, done=done, results=results), protocol=5))

    try:
        for pipe in pipes:
            show(pipe, np.zeros(count, np.float32), np.zeros(count, bool), [])
        while True:
            for pipe in wait(pipes):
                answer = pickle.loads(pipe.recv_bytes())
                if answer.get("scores") is not None:
                    tables[pipe].weights = draw_weights(answer["scores"])
                played = tables[pipe].play(answer["actions"])
                steps[pipe] += 1
                show(pipe, *played)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return
