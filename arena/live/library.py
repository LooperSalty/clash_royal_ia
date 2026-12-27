"""What each card puts on the field and where ours may go, asked of the engine once.

    .venvs/buildabot/Scripts/python.exe -m arena.live.library      -> data/apex_live.json, data/apex_live_tiles.npz

The live bot names units; Apex reads entity numbers. Every card is played here in a
real battle and what appears is written down. The tiles each card of our deck may go
to depend on the towers still standing: read off random games.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arena.engine import HOG_BARREL, ROOT, Engine, Match
from arena.live.mask import _features, unbf16

FILLERS = ["Skeletons", "IceSpirits", "Knight", "Archer", "Cannon", "Fireball", "Musketeer", "Giant", "Minions"]
ENTITIES, TILES = ROOT / "data" / "apex_live.json", ROOT / "data" / "apex_live_tiles.npz"
WATCH_SECONDS = 14


def card_entities(card: str) -> dict:
    engine = Engine()
    vocab, number = engine.raw.vocab, engine.raw.vocab["name_to_v2_card"][card]
    out = {"id": number, "cost": vocab["card_cost"][number], "spell": bool(vocab["card_is_spell"][number]), "entities": {}}
    deck = engine.deck([card] + [c for c in FILLERS if c != card][:7])
    for seed in range(40):
        match = Match(engine, deck, deck, seed)
        try:
            view = engine.view(match.packet(0)[0])
            if card not in view.hand:
                continue
            played = None
            for _ in range(4 * 60):
                words = np.array(match.packet(0)[0])
                view = engine.view(words)
                if played is None and card in view.hand:
                    slot = view.hand.index(card)
                    spots = np.argwhere(view.tiles[slot])
                    if view.playable[slot] and len(spots):
                        y, x = spots[np.abs(spots - [12, 4]).sum(1).argmin()]      # in front of our left tower
                        if match.play(0, (slot + 1, int(y * 18 + x)), view):
                            played = view.tick
                f = unbf16(_features(words[None])[0])
                for slot in range(46, 88):
                    if f[slot, 9] and f[slot, 0] and round(f[slot, 57] * 256) == number:
                        known = out["entities"].setdefault(str(int(words[slot]) & 0xFFFF), {
                            "building": bool(f[slot, 13]), "air": bool(f[slot, 14]), "most": 0,
                            "first": (view.tick - (played or 0)) / 20})
                        known["most"] = max(known["most"], sum(1 for s in range(46, 88) if f[s, 9] and f[s, 0]
                                                               and words[s] & 0xFFFF == words[slot] & 0xFFFF))
                if played is not None and view.tick - played > WATCH_SECONDS * 20:
                    break
                match.step()
            if out["entities"] or out["spell"]:
                return out
        finally:
            match.close()
    return out


def own_tiles(seed: int) -> dict:
    """(card, towers standing) -> tiles, over one random game of our deck."""
    engine, rng, found = Engine(), np.random.default_rng(seed), {}
    deck = engine.deck(HOG_BARREL)
    match = Match(engine, deck, deck, seed)
    try:
        while not match.over():
            for seat in (0, 1):
                view = engine.view(match.packet(seat)[0])
                state = "".join("1" if view.towers[side, k][0] > 0 else "0" for side in ("mine", "enemy") for k in ("left", "right"))
                for slot, card in enumerate(view.hand):
                    if card:
                        key = f"{card}|{state}"
                        found[key] = found.get(key, False) | view.tiles[slot]
                ready = [k for k in range(4) if view.playable[k]]
                if ready and rng.random() < (0.5 if seat == seed % 2 else 0.05):      # one side loses its towers
                    slot = int(rng.choice(ready))
                    y, x = rng.choice(np.argwhere(view.tiles[slot]))
                    match.play(seat, (slot + 1, int(y * 18 + x)), view)
            match.step()
    finally:
        match.close()
    return found


def main() -> int:
    names = Engine().raw.vocab["card_names"]
    cards = [n for n in names[1:125] if n and "_" not in n]
    with ProcessPoolExecutor(6) as pool:
        entities = dict(zip(cards, pool.map(card_entities, cards)))
        tiles: dict = {}
        for found in pool.map(own_tiles, range(60)):
            for key, mask in found.items():
                tiles[key] = tiles.get(key, False) | mask
    ENTITIES.write_text(json.dumps(entities, indent=1), encoding="utf-8")
    np.savez_compressed(TILES, **tiles)
    print(len(entities), "cards;", [c for c, e in entities.items() if not e["entities"] and not e["spell"]], "put nothing down")
    print(len(tiles), "tile maps, states", sorted({k.split("|")[1] for k in tiles}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
