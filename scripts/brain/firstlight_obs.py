"""Live bot state -> FirstLight ObservationV1, for `firstlight_v4_adapter.V4Policy.act`.

We are owner 0, our side at y=0 (same frame as BuildABot's live view).

BARBARIAN BARREL IS SHOWN TO THE MODEL AS THE LOG: the Hog 2.6 specialist was
trained with The Log. Same cost (2) and placement zone, but the barrel rolls
much less far than the Log, so long shots the model aims will fall short.

What the screen does not give, and the neutral value used instead:
  unit HP            level 11; enemies use `hp_left` when estimated, else full
  entity ids         detection order (units are not tracked between frames)
  buffs, attacks, shields, velocity, abilities, projectiles, events   absent
  evolutions         never ready (form 0); hero forms are passed through
  tower levels       level 11; king tower full (activated once a princess falls)
  enemy elixir       not observable in a fair observation, `enemy_elixir` ignored
  enemy cards        only those the caller puts in `history` (team 1)
  building blockers  only towers restrict placement masks

MinionGiant is not in FirstLight's catalogue: such units are not shown.
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from .royalefish_adapter import NAME_MAP, UNIT_MAP

ROOT = Path(__file__).resolve().parents[2]
# FirstLight_CR_delay is the `yes-delay` branch (Everlight). One of the two per process.
sys.path.insert(0, str(ROOT / "vendor" / os.environ.get("FIRSTLIGHT_DIR", "FirstLight_CR")))

from native_runner import arena  # noqa: E402
from native_runner.battle_env import TOWER_LAYOUT  # noqa: E402
from native_runner.card_names import CARD_NAMES  # noqa: E402
from native_runner.contracts import (  # noqa: E402
    ActionKind, ActionMaskV1, ActionV1, EntityStateV1, ObservationV1, PendingActionV1, PlayerStateV1, TargetKind,
    TimeStateV1, TowerStateV1, content_hash,
)
from native_runner.training.v4 import factory  # noqa: E402

TICKS_PER_S, GAME_TICKS, TICK_MS = 20, 6000, 50
LEVEL_11 = 2.56                       # FirstLight card specs are level 1
PRINCESS_HP, KING_HP = 3052.0, 4824.0
TOWER_PRINCESS_ID = 159_000_000
LOG_ID, KNIGHT_ID = 28_000_011, 26_000_000


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_ID_BY_NAME = {_norm(english): card_id for card_id, (_, english) in CARD_NAMES.items()}
# royalesim card name -> FirstLight id, through the BuildABot slugs both know
_ID_BY_SIM = {sim: _ID_BY_NAME[_norm(slug)] for slug, sim in NAME_MAP.items()
              if slug not in UNIT_MAP and _norm(slug) in _ID_BY_NAME}


def card_id(buildabot_name: str) -> int | None:
    """BuildABot card or unit name -> FirstLight card id (the real card, no Log swap)."""
    name = buildabot_name or ""
    if name in UNIT_MAP:
        sim = UNIT_MAP[name][0]
        return _ID_BY_SIM.get(sim) or _ID_BY_NAME.get(_norm(sim))
    return _ID_BY_NAME.get(_norm(name)) or _ID_BY_SIM.get(NAME_MAP.get(name))


def model_card_id(buildabot_name: str) -> int | None:
    """Id of one of OUR cards as the model sees it."""
    return LOG_ID if buildabot_name == "barbarian_barrel" else card_id(buildabot_name)


@lru_cache(maxsize=1)
def _character_ids() -> dict:
    catalog = factory.production_semantic_bundle().entity_archetype_catalog
    return {form: global_id for global_id, form in catalog.character_global_ids}


@lru_cache(maxsize=None)
def _mask(card: int, lanes: tuple, towers: tuple) -> arena.PlacementMaskV1:
    specs = factory.production_semantic_bundle().card_specs
    # FirstLight's mask lets the Log go anywhere; the barrel we really hold is own side only
    if card == LOG_ID:
        card, towers = KNIGHT_ID, ()
    spec = specs[card]
    footprints = tuple(arena.OccupiedFootprintV1(x, y, size, size, f"tower:{i}") for i, x, y, size in towers)
    return arena.card_placement_mask(spec, 0, ruleset_id=content_hash("live"),
                                     destroyed_enemy_princess_lanes=lanes, active_tower_footprints=footprints)


def _towers(tower_hp: dict) -> tuple:
    """`tower_hp` values: fractions 0..1 (BuildABot bars) or absolute hp; None = full."""
    values = [v for v in tower_hp.values() if v is not None]
    full = 1.0 if all(v <= 1.0 for v in values) else max(PRINCESS_HP, *values)
    fractions = {}
    for entity_id, owner, kind, _x, _y in TOWER_LAYOUT:
        key = f"{kind.removeprefix('princess_')}_{('ally', 'enemy')[owner]}"
        value = None if kind == "king" else tower_hp.get(key)
        fractions[entity_id] = 1.0 if value is None else min(1.0, max(0.0, value / full))
    hurt = {owner for i, owner, _, _, _ in TOWER_LAYOUT if fractions[i] == 0.0}
    out = []
    for entity_id, owner, kind, x, y in TOWER_LAYOUT:
        king = kind == "king"
        max_hp = KING_HP if king else PRINCESS_HP
        out.append(TowerStateV1(
            entity_id=entity_id, owner=owner, tower_kind=kind, position=(x, y),
            hitpoints=fractions[entity_id] * max_hp, max_hitpoints=max_hp,
            tower_troop_id=None if king else TOWER_PRINCESS_ID, active=fractions[entity_id] > 0,
            status=("activated",) if king and owner in hurt else (),
        ))
    return tuple(out)


def _entity(entity_id: int, owner: int, detection, hero_ids: set) -> EntityStateV1 | None:
    """None for a unit FirstLight has no card for."""
    raw = detection.unit.name
    card = card_id(raw)
    if card is None:
        return None
    specs = factory.production_semantic_bundle().card_specs
    spec = specs[card]
    forms = _character_ids()
    form = UNIT_MAP.get(raw, (None, None))[1]
    if form not in forms:
        form = next((f for f in spec.summoned_forms if f in forms), None)
    max_hp = None if spec.hitpoints is None else float(round(spec.hitpoints * LEVEL_11))
    left = getattr(detection, "hp_left", None)
    hp = None if max_hp is None else max_hp * min(1.0, max(0.0, 1.0 if left is None else left))
    if owner == 0 and raw == "barbarian":           # ours come out of the barrel
        card = card_id("barbarian_barrel")
    kind = "building" if spec.kind.value == "building" else "hero" if owner == 0 and card in hero_ids else "troop"
    position = (min(18000.0, max(0.0, detection.position.tile_x * 1000.0 + 500)),
                min(32000.0, max(0.0, detection.position.tile_y * 1000.0 + 500)))
    return EntityStateV1(
        entity_id=entity_id, owner=owner, card_id=card, entity_kind=kind, position=position,
        hitpoints=hp, max_hitpoints=max_hp, native_data_global_id=forms.get(form),
    )


def _in_flight(history, tick: int, delay: int) -> tuple:
    """Our cards played less than `delay` ticks ago: touched, not on the board yet."""
    return tuple(
        PendingActionV1(
            action=ActionV1(owner=0, kind=ActionKind.PLAY_CARD, hand_slot=0, card_id=model_card_id(name),
                            target_kind=TargetKind.GRID, target_grid=(int(x), int(y))),
            requested_tick=played, expected_execution_tick=played + delay)
        for played, team, name, _form, x, y in history if team == 0 and tick < played + delay)


def build_observation_v1(*, allies, enemies, our_elixir, elapsed_s, overtime, tower_hp, hand, next_card,
                         history, deck_names, forms, enemy_elixir=None, episode_id="live",
                         play_delay=0) -> ObservationV1:
    """Names are BuildABot's; `history` is (tick, team, name, form, tile_x, tile_y), oldest first.
    `forms` aligns on `deck_names` (0 base, 1 evo, 2 hero). Pass a new `episode_id` per match, or
    call `V4Policy.initial_state()` per match. `play_delay`: ticks a card takes to land, for models
    trained to know their own cards on the way (Everlight: 20)."""
    deck = tuple(model_card_id(n) for n in deck_names)
    if None in deck or len(set(deck)) != 8 or len(forms) != 8:
        raise ValueError(f"deck not understood: {list(deck_names)} -> {deck}, {len(forms)} forms")
    form_of = dict(zip(deck, (int(f) for f in forms)))
    specs = factory.production_semantic_bundle().card_specs
    elixir = min(10.0, max(0.0, float(our_elixir)))
    tick = max(0, int(elapsed_s * TICKS_PER_S))
    towers = _towers(tower_hp)
    lanes = tuple(t.tower_kind.removeprefix("princess_") for t in towers
                  if t.owner == 1 and t.tower_kind != "king" and not t.active)
    footprints = tuple((t.entity_id, *t.position, 4 if t.tower_kind == "king" else 3) for t in towers if t.active)

    # hand slot = position on screen; unreadable or out-of-deck cards are left out
    slots = {}
    for slot, name in enumerate(list(hand)[:4]):
        card = model_card_id(name)
        if card in form_of and card not in slots:
            slots[card] = slot
    cards = tuple(slots)
    nxt = model_card_id(next_card) if next_card else None
    nxt = nxt if nxt in form_of and nxt not in slots else None
    played = [model_card_id(name) for _, team, name, *_ in history if team == 0]
    last = {card: i for i, card in enumerate(played)}
    cycle = tuple(sorted((c for c in deck if c not in slots), key=lambda c: (c != nxt, last.get(c, -1))))

    hand_forms = {card: 2 if form_of[card] == 2 else 0 for card in cards}
    legal = [False] * 4
    masks = {}
    for card, slot in slots.items():
        cost = float(specs[card].elixir_cost)
        if cost > elixir:
            continue
        mask = _mask(card, lanes, footprints)
        legal[slot] = True
        masks[str(slot)] = {
            "card_id": card, "effective_cost": cost, "form_code": hand_forms[card],
            "shape": [32, 18], "row_major": mask.rows,
            "footprint_width_tiles": mask.footprint_width_tiles,
            "footprint_height_tiles": mask.footprint_height_tiles,
            "model_subcell_offset": mask.model_subcell_offset,
        }

    revealed = []
    for _, team, name, *_ in history:
        card = card_id(name)
        if team == 1 and card is not None and card not in revealed:
            revealed.append(card)

    hero_ids = {card for card, form in form_of.items() if form == 2}
    entities = []
    for owner, detections in ((0, allies), (1, enemies)):
        for detection in detections:
            entity = _entity(len(TOWER_LAYOUT) + len(entities), owner, detection, hero_ids)
            if entity is not None:
                entities.append(entity)

    crowns = [sum(t.owner != owner and t.tower_kind != "king" and not t.active for t in towers) for owner in (0, 1)]
    me = PlayerStateV1(
        owner=0, crowns=crowns[0], private_state_visible=True, elixir_exact=elixir, elixir_visible=elixir,
        deck=deck, hand=cards, next_card=nxt, cycle=cycle,
        metadata={
            "hand_slot_by_card": {str(card): slot for card, slot in slots.items()},
            "hand_runtime_by_slot": {str(slot): {"form_code": hand_forms[card]} for card, slot in slots.items()},
            "form_availability": tuple(int(f) for f in forms),
        },
    )
    return ObservationV1(
        tier="fair", owner=0, tick=tick, episode_id=episode_id,
        phase="overtime" if overtime else "regulation",
        time=TimeStateV1(elapsed_ms=tick * TICK_MS, remaining_ms=max(0, GAME_TICKS - tick) * TICK_MS,
                         elixir_multiplier=1.0 if elapsed_s < 120 else 2.0 if elapsed_s < 240 else 3.0,
                         tick_ms=TICK_MS),
        players=(me, PlayerStateV1(owner=1, crowns=crowns[1], revealed_cards=tuple(revealed[:8]))),
        towers=towers,
        entities=tuple(entities),
        pending_actions=_in_flight(history, tick, play_delay),
        action_mask=ActionMaskV1(
            kinds={"wait": True, "play_card": any(legal)}, hand_slots=tuple(legal), placement_masks=masks,
            reasons={"effective_elixir": elixir, "reserved_elixir": 0.0},
        ),
    )
