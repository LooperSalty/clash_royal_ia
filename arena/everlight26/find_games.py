"""List the recorded games where a side plays the exact Hog 2.6 -> tmp/hog26_index.pkl.

    python tools/il_replay_download.py                 # IL_Replay, 825 MB in data/il_replay
    python -m arena.everlight26.find_games
"""
from __future__ import annotations

import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOG = frozenset({"hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log"})


def base(card: str) -> str:
    """A card without its evolution or hero form."""
    return re.sub(r"-(ev\d|hero)$", "", card)


def sides(tag: str, file: str, kind: str, battle: dict) -> list[dict]:
    """The sides of one game that hold the 2.6: result, levels, elixir wasted."""
    found = []
    for side, other in (("team", "opponent"), ("opponent", "team")):
        players = battle[side]["players"]
        if len(players) != 1 or {base(c["card_key"]) for c in players[0]["deck"]} != HOG:
            continue
        found.append(dict(tag=tag, file=file, side=side, type=kind, won=battle[side]["crowns"] > battle[other]["crowns"],
                          lv=[c["level"] for c in players[0]["deck"]], leak=players[0].get("elixir_leaked")))
    return found


def _read(file: str) -> list[dict]:
    import pyarrow.parquet as pq
    found = []
    for row in pq.read_table(file, columns=["payload_json", "battle_type", "replay_tag"]).to_pylist():
        if "hog-rider" in row["payload_json"]:
            found += sides(row["replay_tag"], file, row["battle_type"], json.loads(row["payload_json"])["battle"])
    return found


def main() -> int:
    files = sorted((ROOT / "data" / "il_replay" / "replays").glob("*.parquet"))
    if not files:
        print("no replays: run tools/il_replay_download.py first")
        return 1
    with ProcessPoolExecutor(12) as pool:
        rows = [row for part in pool.map(_read, [str(f) for f in files]) for row in part]
    (ROOT / "tmp" / "hog26_index.pkl").write_bytes(pickle.dumps(rows))
    print(f"{len(rows)} Hog 2.6 sides, {sum(r['won'] for r in rows)} won")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
