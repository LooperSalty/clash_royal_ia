"""Two AIs, the same Hog 2.6 deck, sides swapped on every seed.

    .venvs/buildabot/Scripts/python.exe -m arena.duel apex firstlight-hog --pairs 10 --jobs 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

from arena.engine import HOG, HOG_BARREL, HOG_EVO, HOG_HERO, WAIT, Engine, Match

_cache: dict = {}


def _load(name):
    import torch
    from arena.players import PLAYERS
    torch.set_num_threads(1)
    if name not in _cache:
        _cache[name] = Engine() if name == "engine" else PLAYERS[name[0]]()
    return _cache[name]


def fight(job) -> dict:
    """Hog 2.6 mirror. `first` sits on seat 0 when `swap` is false. Results are `first`'s."""
    first, second, seed, swap, base = job
    deck = (HOG_BARREL, (), ()) if base else (HOG, HOG_EVO, HOG_HERO)
    return battle(first, second, seed, swap, deck, deck)


def battle(first, second, seed, swap, first_deck, second_deck) -> dict:
    """A deck is (cards, evolved slots, hero slots)."""
    engine = _load("engine")
    # one instance per seat: the same AI on both sides keeps two memories
    seats, decks = [_load((first, 0)), _load((second, 1))], [first_deck, second_deck]
    if swap:
        seats, decks = seats[::-1], decks[::-1]
    match = Match(engine, *(engine.deck(*deck) for deck in decks), seed)
    refused = 0
    try:
        for seat, player in enumerate(seats):
            player.reset(seat, decks[seat][0], seed)
        while not match.over():
            packets = [match.packet(seat) for seat in (0, 1)]
            for seat, (words, effects) in enumerate(packets):
                view = engine.view(words)
                action = seats[seat].act(match, words, effects, view)
                if action != WAIT and not match.play(seat, action, view):
                    refused += 1
            match.step()
        winner, lead = match.result()
        seconds = engine.view(match.packet(0)[0]).tick / 20
        plays = [sum(p[1] == seat for p in match.plays) for seat in (0, 1)]
    finally:
        match.close()
    sign, mine = (-1, 1) if swap else (1, 0)
    return dict(score=(sign * winner + 1) / 2, lead=sign * lead, seconds=seconds, refused=refused,
                plays=(plays[mine], plays[1 - mine]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--base", action="store_true", help="no evolutions or hero, Barbarian Barrel for The Log")
    args = parser.parse_args()
    jobs = [(args.first, args.second, args.seed + i, swap, args.base)
            for i in range(args.pairs) for swap in (False, True)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(fight, jobs))
    n = len(rows)
    minutes = sum(r["seconds"] for r in rows) / 60
    print(f"{args.first} vs {args.second}: {100 * sum(r['score'] for r in rows) / n:.0f}% over {n} games "
          f"(wins {sum(r['score'] == 1 for r in rows)}, draws {sum(r['score'] == 0.5 for r in rows)}), "
          f"tower lead {sum(r['lead'] for r in rows) / n:+.2f}, plays/min "
          f"{sum(r['plays'][0] for r in rows) / minutes:.1f} vs {sum(r['plays'][1] for r in rows) / minutes:.1f}, "
          f"refused {sum(r['refused'] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
