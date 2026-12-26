"""An Apex on the user's Hog 2.6 against the general Apex piloting the most played ranked decks.

    .venvs/buildabot/Scripts/python.exe -m arena.matchups [--actor tmp/rl/apex26/best.npz] --games 1024

The deck is the account's: Barbarian Barrel for The Log, no evolution or hero, and the
opponents get none either, all at level 11. Games run together on the GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from arena.engine import ACTOR, HOG_BARREL, ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--actor", type=Path, default=ACTOR)
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--at-once", type=int, default=256)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=70000)
    args = parser.parse_args()
    from arena.specialise.net import ApexNet
    from arena.specialise.train import evaluate
    torch.set_float32_matmul_precision("high")
    ours, rival = ApexNet(args.actor).requires_grad_(False), ApexNet().requires_grad_(False)
    scores, decks = [], []
    for part in range(max(1, args.games // args.at_once)):
        score, deck = evaluate(ours, rival, args.at_once, args.threads, args.seed + part,
                               own=((1.0, (HOG_BARREL, (), ())),))
        scores.append(score)
        decks.append(deck)
        print(f"{(part + 1) * args.at_once} games: {100 * np.concatenate(scores).mean():.1f}%", flush=True)
    score, deck = np.concatenate(scores), np.concatenate(decks)
    margin = 196 * score.std() / len(score) ** 0.5
    print(f"{args.actor.stem} on Hog 2.6: {100 * score.mean():.1f}% +/- {margin:.1f} over {len(score)} games")
    table = json.loads((ROOT / "data" / "top_decks.json").read_text(encoding="utf-8"))["decks"]
    rows = [(score[deck == i].mean(), (deck == i).sum(), table[i]["slugs"]) for i in np.unique(deck)]
    for won, met, cards in sorted(rows, key=lambda row: row[0]):
        print(f"{100 * won:4.0f}% ({met:3d})  {', '.join(cards)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
