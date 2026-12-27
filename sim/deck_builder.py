"""Which cards are public, and which of them the battles can play."""

from __future__ import annotations

import json
from pathlib import Path


PARTY_MODE = {"goblin_party_rocket"}      # in the catalogue and the engine, never in a ladder deck


def ladder_cards() -> set[str]:
    """Cards observed in real Path of Legends battle logs.

    Written by `scripts/sync_meta_decks.py` with its source and retrieval time.
    Absent or unreadable, this is empty and the published catalogue is the only
    gate - the behaviour before the deck pool existed.
    """
    path = Path(__file__).resolve().parents[1] / "data" / "meta_decks.json"
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {str(name) for name in blob.get("ladder_cards", ())}


def playable_public_cards() -> list[str]:
    """Client keys of the public cards the Rust battles can play.

    Public is what RoyaleAPI's catalogue lists, or what was seen in real ladder
    play: the catalogue is stale and has none of the 2026 additions.
    """
    from sim.card_catalog_audit import report as catalogue_report
    from sim.fastenv import engine_card

    candidates = set(catalogue_report()["mapped"].values()) | ladder_cards()
    return sorted(card for card in candidates - PARTY_MODE if engine_card(card) is not None)
