"""Feed a RoyaleFish 12.67M model (NetB) from the live bot's state.

The encoding itself is RoyaleFish's (`prepare_dataset.encode`), loaded through
`research/bench/compare_rf.py`. This module only rebuilds its input from what
the live bot can see. Needs the bench venv (royalesim + torch).

The live view is already ours (team 0, our side at y=0): nothing is mirrored.

What the game screen does not give, and the neutral value used instead:
  unit HP          enemies: `hp_left` when estimated; otherwise full
  unit max HP      the card at level 16, as in the training battles
  deploying, attacking, stun, knockback, shield, charge, buffs, abilities   0
  spells in flight                                                          none
  evolution cycle and ability buttons                                       empty
  king tower HP    full
  enemy elixir     not an input of the V4 features, `enemy_elixir` is ignored
"""
from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("RF_TABLE", "client160635007_20261103")  # read at import by prepare_dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "bench"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import compare_rf as C  # noqa: E402  (also puts vendor/RoyaleFish on sys.path)

P, rl_env = C.P, C.rl_env

LEVEL = 16                 # training level (rl_env.Battle default)
TICKS_PER_S = 20
SPELL_KINDS = (2, 4, 5)    # catalogue kinds that may target the enemy half (league.py)

# BuildABot unit name -> (card vocab name, royalesim unit type), where they differ from the card's own.
UNIT_MAP = {
    "archer": ("Archer", "Archer"), "barbarian": ("Barbarians", "Barbarian"), "bat": ("Bats", "Bat"),
    "skeleton": ("Skeletons", "Skeleton"), "goblin": ("Goblins", "Goblin_Stab"),
    "spear_goblin": ("SpearGoblins", "SpearGoblin"), "minion": ("Minions", "Minion"),
    "guard": ("SkeletonWarriors", "SkeletonWarrior"), "elite_barbarian": ("AngryBarbarians", "AngryBarbarian"),
    "elixir_golem_large": ("ElixirGolem", "ElixirGolem1"), "elixir_golem_medium": ("ElixirGolem", "ElixirGolem2"),
    "elixir_golem_small": ("ElixirGolem", "ElixirGolem4"), "golemite": ("Golem", "Golemite"),
    "lava_pup": ("LavaHound", "LavaPups"), "hog": ("WitchMother", "VoodooHog"),
    "brawler": ("GoblinCage", "GoblinBrawler"), "goblin_brawler": ("GoblinCage", "GoblinBrawler"),
    "rascal_boy": ("Rascals", "RascalBoy"), "rascal_girl": ("Rascals", "RascalGirl"),
    "royal_hog": ("RoyalHogs", "RoyalHog"), "royal_recruit": ("RoyalRecruits", "Recruit"),
    "royal_guardian": ("LittlePrince", "ChampionGuard"), "skeleton_dragon": ("SkeletonDragons", "SkeletonDragon"),
    "zappy": ("MiniSparkys", "MiniZapMachine"), "wall_breaker": ("Wallbreakers", "Wallbreaker"), "phoenix_large": ("Phoenix", "Phoenix"),
    "phoenix_egg": ("Phoenix", "PhoenixEgg"), "phoenix_small": ("Phoenix", "PhoenixNoRespawn"),
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _name_map() -> dict:
    cards = json.loads((ROOT / "scripts" / "gamestate" / "card_map.json").read_text(encoding="utf-8"))["cards"]
    out = {c["slug"].replace("-", "_"): c["royalesim"] for c in cards.values()}
    # not in card_map.json, or spelled differently by BuildABot
    out.update({"minion_giant": "MinionGiant", "minipekka": "MiniPekka", "x_bow": "Xbow", "the_log": "Log"})
    out.update({unit: card for unit, (card, _) in UNIT_MAP.items()})
    return out


NAME_MAP = _name_map()
_BY_NORM = {_norm(n): n for n in P.VOCAB[4:]} | {_norm(k): v for k, v in NAME_MAP.items()}


def map_name(buildabot_name: str) -> str | None:
    """BuildABot card or unit name -> royalesim vocab name, None when unknown."""
    name = _BY_NORM.get(_norm(buildabot_name or ""))
    return name if name in P.VID else None


def load_model(path: str, device: str = "cpu"):
    """A published checkpoint (file path, or name under vendor/RoyaleFish/models) as an RLB in eval."""
    file = Path(path)
    name = str(file.resolve().with_suffix("")) if file.exists() else path
    return C.load_rlb(name, device)


@lru_cache(maxsize=1)
def _sim():
    """The full catalogue (unit types, hitpoints) and a level-16 battle's starting towers."""
    battle = rl_env.Battle(0)
    # every card, so that a catalogue index is VID - 4 (the battle's own only knows its deck)
    sim = C.royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2, calibration_overrides=rl_env.TABLE_OV)
    units = {n: i for i, n in enumerate(json.loads(sim.unit_types_json()))}
    towers = [dict(zip(C.royalesim.ENTITY_FIELDS, e)) for e in battle.state["entities"]]
    return sim, units, towers


@lru_cache(maxsize=None)
def _unit_info(card: str, unit: str | None) -> tuple:
    """(unit type index or None, max hp) of `unit` (default: the card's own) as put down by `card`."""
    sim, units, _ = _sim()
    rows = sim.unit_hitpoints(P.VID[card] - 4, LEVEL)
    row = next((r for r in rows if r[1] == unit), rows[0] if rows else None)
    if row is None:
        return units.get(unit), 1
    return units.get(unit or row[1]), row[2]


def _tower_entities(tower_hp: dict) -> tuple:
    """Entity tuples of the standing towers and both sides' (king, left, right) hp."""
    # shortcut: full princess HP = the highest one on screen (live levels differ from 16);
    # if all four are damaged the fractions read high. Pass the real max when the bot reads levels.
    full = max((v for v in tower_hp.values() if v), default=None)
    ents, hp_by_team = [], []
    for team, side in ((0, "ally"), (1, "enemy")):
        hps = {}
        for t in (t for t in _sim()[2] if t["team"] == team):
            x, y = t["x"] // C.SUB, t["y"] // C.SUB
            frac = 1.0
            if t["kind"] == 3:
                value = tower_hp.get(f"{'left' if x < 9000 else 'right'}_{side}")
                if value is not None:
                    frac = min(1.0, max(0.0, value / full)) if full else 0.0
            hp = int(round(frac * t["max_hp"]))
            hps[t["tower_slot"]] = hp
            if hp > 0:
                ents.append((len(ents) + 1, team, t["kind"], -1, x, y, hp, t["max_hp"], False,
                             0, 0, 0, 0, 0, t["unit_type"], 0, 0, 0))
        hp_by_team.append((hps[0], hps[1], hps[2]))
    return ents, hp_by_team


def _unit_entity(uid: int, team: int, det, deck: set) -> tuple:
    raw = det.unit.name
    card, unit = map_name(raw), UNIT_MAP.get(raw, (None, None))[1]
    # our barbarian comes out of the barrel: training files it under BarbLog
    if team == 0 and raw == "barbarian" and "BarbLog" in deck and "Barbarians" not in deck:
        card = "BarbLog"
    flying = str(getattr(det.unit, "transport", "")) == "air"
    ut, max_hp = _unit_info(card, unit) if card else (None, 1)
    left = getattr(det, "hp_left", None)
    hp = int(round(max_hp * min(1.0, max(0.0, 1.0 if left is None else left))))
    x = min(18000, max(0, int(det.position.tile_x * 1000) + 500))
    y = min(32000, max(0, int(det.position.tile_y * 1000) + 500))
    return (uid, team, 0, P.VID[card or "<unknown>"], x, y, hp, max_hp, flying,
            0, 0, 0, 0, 0, ut, 0, 0, 0)


def build_v4_obs(*, allies, enemies, our_elixir, elapsed_s, overtime, tower_hp, hand, next_card,
                 history, deck_names, forms, enemy_elixir=None, device="cpu") -> dict:
    """The N=1 batch `league_common._act` takes. Names are BuildABot's; `history` is
    (tick, team, name, form, tile_x, tile_y) from our side, tick = elapsed_s * 20.
    `device` is unused: `act` moves the arrays."""
    deck = [map_name(n) for n in deck_names]
    unknown = [n for n, m in zip(deck_names, deck) if m is None]
    if unknown or len(deck) != len(forms):
        raise ValueError(f"deck not understood: unknown cards {unknown}, {len(forms)} forms for {len(deck)} cards")
    form_of = dict(zip(deck, forms))
    ents, tower_values = _tower_entities(tower_hp)
    for team, detections in ((0, allies), (1, enemies)):
        for det in detections:
            ents.append(_unit_entity(len(ents) + 1, team, det, set(deck)))

    cards = [map_name(n) for n in list(hand)[:4]]
    cards += [None] * (4 - len(cards))
    ids = tuple(P.VID[c] if c else -1 for c in cards)
    nxt = map_name(next_card) if next_card else None
    elixir = int(our_elixir * 1000)
    players = [(elixir, ids, P.VID[nxt] if nxt else -1, tower_values[0], (), ()),
               (0, (), -1, tower_values[1], (), ())]
    now = int(elapsed_s * TICKS_PER_S) + C.LAND
    rate = 1 if elapsed_s < 120 else 2 if elapsed_s < 240 else 3
    E, G, in_hand, _buttons, ready = P.encode(
        {"tick": now, "ents": ents, "spells": [], "players": players, "overtime": overtime, "rate": rate}, P.VOCAB)

    H = np.zeros((8, 3), np.int16)
    for k, h in enumerate(in_hand):
        nm = P.VOCAB[h[0]] if h[0] else None
        H[k] = [h[0], h[1] if h[1] is not None else (2 if form_of.get(nm) == 2 else 0), h[2]]

    rows = []
    for tick, team, name, form, x, y in list(history)[-160:]:
        land = tick + C.LAND
        if team != 0 and land > now - C.LAND:
            continue
        rows.append((P.VID[map_name(name) or "<unknown>"], form, 1.0 if team == 0 else 0.0,
                     (x * 1000 + 500) / 18000, (y * 1000 + 500) / 32000, (now - land) / 600, 1.0))
    M = np.array(rows, np.float16).reshape(-1, 7)

    info = [C._CAT[c] if c else None for c in cards]
    A = [bool(r) and r[2] * 1000 <= elixir for r in info]
    S = [bool(r) and r[1] in SPELL_KINDS for r in info]
    batch = C._batch((E, G, H, M, ready, A, S))
    batch["X"] = np.array([False])
    return batch


def act(model, obs, device="cpu") -> tuple[int, int]:
    """(hand slot, cell = y * 18 + x); slot -1 means wait."""
    slot, cell, _, _ = C._act(model, obs, np.array([0]), device, torch.float32)
    return (int(slot[0]), int(cell[0])) if 0 <= slot[0] < 4 else (-1, 0)
