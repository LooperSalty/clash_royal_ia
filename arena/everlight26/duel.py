"""A Hog 2.6 player against Everlight, many games at once on the GPU.

    .venvs/buildabot/Scripts/python.exe -m arena.everlight26.duel tmp/rl/ev26/best.pt --games 200
    .venvs/buildabot/Scripts/python.exe -m arena.everlight26.duel everlight tmp/rl/ev26/best.pt --decks top --games 200

Every player named holds the account's Hog 2.6 and meets the untouched Everlight on
the same seeds, sides swapped: with the same deck (mirror), or with the most played
decks (top). Both see the board through the live bot's observation code.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from arena import players
from arena.engine import HOG_BARREL, ROOT, TICKS_PER_S, Engine, Match

EVERLIGHT = ROOT / "vendor" / players.EVERLIGHT
FULL = 9.9                      # elixir from which more is wasted


class _Ask:
    """Stands for the model in a player: keeps the observation, answers later."""

    def initial_state(self):
        return None

    def act(self, obs, _state):
        self.obs = obs
        return None, None, None


class _Seat(players.FirstLight):
    """The arena's FirstLight player with any deck its names cover, and no model of its own."""

    def sit(self, seat: int, deck, seed: int, model: str):
        mine = copy.copy(self)
        mine.policy, mine.model, mine.tensorizer = _Ask(), model, None
        mine.seat, mine.deck, mine.episode = seat, [self._ours(c) for c in deck], f"{seed}-{seat}"
        mine.forms, mine.state, mine.tracks, mine.next_id = [0] * 8, None, [], 1000
        mine.full = mine.seen = 0
        return mine

    def covers(self, deck) -> bool:
        names = [self._ours(c) for c in deck]
        return "blank" not in names and len(set(names)) == 8


def _play(job) -> list[dict]:
    """Games of `player` on `seeds`, both sides of each, all at once."""
    player, seeds, decks = job
    import torch
    torch.set_num_threads(1)
    chair = _Seat(players.EVERLIGHT, sample=True, play_delay=players.COMMAND_DELAY)
    from brain import firstlight_v4_adapter as adapter
    from native_runner.training.v4.tensors import concatenate_padded_tensor_records
    paths = {"everlight": EVERLIGHT, "player": EVERLIGHT if player == "everlight" else ROOT / player}
    models = {name: adapter.load_specialist(str(path), device="cuda").model for name, path in paths.items()}
    engine = Engine()
    rivals = [HOG_BARREL]
    if decks == "top":
        table = json.loads((ROOT / "data" / "top_decks.json").read_text(encoding="utf-8"))["decks"]
        rivals = [d["cards"] for d in table if chair.covers(d["cards"])]
    seats = []                                  # (game, seat's player), two rows a game
    for seed in seeds:
        torch.manual_seed(seed)
        rival = rivals[seed % len(rivals)]
        for swap in (0, 1):
            pair = [("player", HOG_BARREL), ("everlight", rival)][::-1 if swap else 1]
            game = dict(match=Match(engine, *(engine.deck(deck) for _, deck in pair), seed), seed=seed, swap=swap, rival=rival)
            seats += [(game, chair.sit(i, deck, seed, name)) for i, (name, deck) in enumerate(pair)]
    states = {name: model.initial_state(len(seats), device="cuda") for name, model in models.items()}
    results = []
    while seats:
        views, batches, starts = [], [], []
        for game, seat in seats:
            words, effects = game["match"].packet(seat.seat)
            view = engine.view(words)
            seat.policy.obs = None
            seat.act(game["match"], words, effects, view)
            seat.seen += 1
            seat.full += view.elixir >= FULL
            views.append(view)
        if all(seat.policy.obs is not None for _, seat in seats):
            for _, seat in seats:
                obs = seat.policy.obs
                starts.append(seat.tensorizer is None)
                if seat.tensorizer is None:
                    me = next(p for p in obs.players if p.owner == 0)
                    seat.tensorizer = adapter._tensorizer(me.deck, tuple(me.metadata["form_availability"]))
                    seat.tensorizer.start_episode(obs)
                batches.append(seat.tensorizer.tensorize(obs, validate=False))
            chosen = [None] * len(seats)
            with torch.inference_mode():
                whole = concatenate_padded_tensor_records(tuple(batches)).to_model_input("cuda")
                begin = torch.tensor(starts, device="cuda")
                for name, model in models.items():
                    rows = [i for i, (_, seat) in enumerate(seats) if seat.model == name]
                    at = torch.tensor(rows, device="cuda")
                    part = whole.index_select(at)
                    context = model.forward(part, states[name].index_select(at), episode_start=begin[at], validate=False)
                    actions = model._select_action(part, context, sample=True, validate=False).actions.to("cpu")
                    for j, i in enumerate(rows):
                        chosen[i] = actions.narrow_batch(j, 1)
                    for kept, new in ((states[name].hidden, context.next_state.hidden), (states[name].cell, context.next_state.cell)):
                        kept[at] = new.to(kept.dtype)
            for i, (game, seat) in enumerate(seats):
                tensorizer = seat.tensorizer
                decoded = adapter.decode_action_sequence_v4(
                    chosen[i], batches[i].candidates, row=0, observation=seat.policy.obs, catalog=tensorizer.catalog,
                    deck=tensorizer.deck, card_costs=tensorizer.card_costs,
                    ability_id_by_vocab_id=tensorizer.ability_id_by_vocab_id, config=tensorizer.config)
                tensorizer.record_action(chosen[i], batches[i], validate=False)
                card = next((a for a in decoded.actions if a.kind == adapter.ActionKind.PLAY_CARD), None)
                if card is not None:
                    slot, (x, y) = card.hand_slot, card.target_grid
                    if views[i].playable[slot] and views[i].tiles[slot, y, x]:
                        game["match"].play(seat.seat, (slot + 1, y * 18 + x), views[i])
        for game in {id(g): g for g, _ in seats}.values():
            game["match"].step()
        keep = []
        for i, (game, seat) in enumerate(seats):
            if not game["match"].over():
                keep.append(i)
            elif seat.model == "player":
                winner, lead = game["match"].result()
                sign, minutes = (-1 if game["swap"] else 1), engine.view(game["match"].packet(0)[0]).tick / TICKS_PER_S / 60
                plays = [p for p in game["match"].plays if p[1] == seat.seat]
                results.append(dict(player=player, seed=game["seed"], swap=game["swap"], score=(sign * winner + 1) / 2,
                                    lead=sign * lead, minutes=minutes, plays=len(plays), full=seat.full / seat.seen,
                                    cards=dict(Counter(p[2] for p in plays)), rival=game["rival"]))
        if len(keep) < len(seats):
            over = {id(g): g for i, (g, _) in enumerate(seats) if i not in set(keep)}
            seats = [seats[i] for i in keep]
            states = {name: state.index_select(torch.tensor(keep, device="cuda")) for name, state in states.items()}
            for game in over.values():
                game["match"].close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("players", nargs="+", help="everlight, or a checkpoint path from the project's root")
    parser.add_argument("--decks", choices=("mirror", "top"), default="mirror")
    parser.add_argument("--games", type=int, default=200, help="for each player")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=50_000)
    args = parser.parse_args()
    seeds, share = list(range(args.seed, args.seed + args.games // 2)), max(1, args.jobs // len(args.players))
    started = time.time()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for part in pool.map(_play, [(p, seeds[i::share], args.decks) for p in args.players for i in range(share)])
                for r in part]
    (ROOT / "tmp" / "rl" / f"duel_{args.decks}_{args.seed}.json").write_text(json.dumps(rows), encoding="utf-8")
    for name in args.players:
        mine = [r for r in rows if r["player"] == name]
        n, minutes = len(mine), sum(r["minutes"] for r in mine)
        score = sum(r["score"] for r in mine) / n
        cards = sum((Counter(r["cards"]) for r in mine), Counter())
        print(f"{name} against Everlight ({args.decks}): {100 * score:.1f}% +/- {100 * math.sqrt(score * (1 - score) / n):.1f} "
              f"over {n} games, tower lead {sum(r['lead'] for r in mine) / n:+.3f}, {sum(r['plays'] for r in mine) / minutes:.1f} "
              f"plays a minute, at 10 elixir {100 * sum(r['full'] for r in mine) / n:.1f}% of the time")
        print("   cards:", {c: f"{100 * k / cards.total():.0f}%" for c, k in cards.most_common()})
    print(f"{time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
