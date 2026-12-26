"""data/top_decks.json: the most played decks of IL_Replay's ranked matches, as engine card names.

    .venvs/buildabot/Scripts/python.exe -m arena.build_top_decks
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from arena.engine import ROOT, Engine

REPLAYS = ROOT / "vendor" / "datasets" / "IL_Replay" / "replays"
OUT = ROOT / "data" / "top_decks.json"
KEPT = 60
# recent cards the bot's name table lacks and whose engine name is not their English one
RECENT = {"void": "DarkMagic", "rune-giant": "GiantBuffer", "spirit-empress": "MergeMaiden"}


def base_slug(card_key: str) -> str:
    return re.sub(r"-(ev\d+|hero)$", "", card_key)


def engine_name(slug: str, names: dict, known) -> str | None:
    spelled = {re.sub(r"[^a-z]", "", card.lower()): card for card in known}
    for card in (names.get(slug.replace("-", "_")), RECENT.get(slug), spelled.get(slug.replace("-", ""))):
        if card in known:
            return card
    return None


def count(path) -> tuple[Counter, int]:
    import pyarrow.parquet as pq
    decks, matches = Counter(), 0
    for batch in pq.ParquetFile(path).iter_batches(1000, columns=["game_mode", "payload_json"]):
        for mode, payload in zip(batch["game_mode"].to_pylist(), batch["payload_json"].to_pylist()):
            if not mode.startswith("Ranked"):
                continue
            matches += 1
            battle = json.loads(payload)["battle"]
            for side in ("team", "opponent"):
                deck = {base_slug(card["card_key"]) for card in battle[side]["players"][0]["deck"]}
                if len(deck) == 8:
                    decks[tuple(sorted(deck))] += 1
    return decks, matches


def main() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    from brain.royalefish_adapter import NAME_MAP
    known = Engine().raw.vocab["name_to_v2_card"]
    total, matches = Counter(), 0
    with ProcessPoolExecutor(5) as pool:
        for decks, seen in pool.map(count, sorted(REPLAYS.glob("*.parquet"))):
            total += decks
            matches += seen
    rows, unknown = [], Counter()
    for deck, times in total.most_common(KEPT * 2):
        cards = [engine_name(slug, NAME_MAP, known) for slug in deck]
        missing = [slug for slug, card in zip(deck, cards) if card is None]
        unknown.update(missing)
        if not missing and len(rows) < KEPT:
            rows.append({"cards": cards, "slugs": list(deck), "played": times})
    OUT.write_text(json.dumps({"matches": matches, "decks": rows}, indent=1), encoding="utf-8")
    print(f"{matches} ranked matches, {len(total)} decks; kept {len(rows)}; unknown cards {dict(unknown)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
