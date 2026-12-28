"""Human Hog 2.6 games replayed in RoyaleSim, seen as the live bot sees them.

Each recorded game (IL_Replay, data/il_replay) is played again in the engine with
the Hog 2.6 player at the bottom. Every 0.25 s gives the observation built by the
live bot's own code (scripts/brain/firstlight_obs.py), with the mistakes our vision
makes, and what the human touched in the next quarter of a second.

A play the engine or the model's legality refuses is not learned: its frame stays
in the sequence, for the memory, with `valid` false.
"""
from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]
os.environ["FIRSTLIGHT_DIR"] = "FirstLight_CR_delay"
for _folder in (ROOT, ROOT / "scripts"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from tools.royalesim_redrive import base_key, deal_order  # noqa: E402

DELAY = 20                          # ticks between a touch and the card landing
FIRST_TICK, STEP_TICKS = 90, 5      # when the model decides
# Share of the units our vision misses, gives to the wrong side or names wrong.
MISS, FLIP, RENAME = 0.08, 0.04, 0.03
OWN_FORMS_SHARE = 0.5               # of the games keep the human's evolutions and hero; the account has none


@dataclass
class Frame:
    batch: object                   # UniversalSemanticBatchV4, one row
    action: object                  # ActionSequenceV4, one row
    valid: bool                     # the label can be learned


@cache
def _tools():
    import royalesim
    from brain import firstlight_obs as obs, firstlight_v4_adapter as adapter
    from brain.royalefish_adapter import NAME_MAP, UNIT_MAP
    from native_runner.contracts import ActionKind, ActionV1, TargetKind
    from native_runner.perspective import PerspectiveTransformV1
    from native_runner.training.v4 import expert
    battle = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]])
    names = [row[0] for row in json.loads(battle.catalogue_json())]
    slug = {sim: name for name, sim in NAME_MAP.items() if name not in UNIT_MAP and obs.card_id(name) is not None}
    specs = obs.factory.production_semantic_bundle().card_specs
    return NS(sim=royalesim, obs=obs, adapter=adapter, expert=expert, names=names, ids={n: i for i, n in enumerate(names)},
              cards=json.loads((ROOT / "data" / "replay_cards.json").read_text(encoding="utf-8")), slug=slug,
              cost=lambda card: float(specs[card].elixir_cost), kind=ActionKind.PLAY_CARD, grid=TargetKind.GRID,
              action=ActionV1, seat=PerspectiveTransformV1(actor_owner=0))


def ours(card: str) -> str:
    """The bot's name of one of our cards: its account holds the barrel, shown to the model as The Log."""
    return "barbarian_barrel" if card in ("Log", "BarbLog") else _tools().slug[card]


@dataclass(frozen=True)
class Game:
    """A recorded game, the Hog 2.6 player as side 0 at the bottom."""
    decks: tuple                    # (card names, dealt order) per side
    forms: tuple
    levels: tuple
    plays: tuple                    # (tick, side, card, x, y), world units seen from side 0


def read_game(payload: dict, side: str) -> Game | None:
    """`side` ("team" or "opponent") plays the 2.6. None when the engine cannot hold the game."""
    t, battle = _tools(), payload["battle"]
    order = (side, "opponent" if side == "team" else "team")
    plays: tuple[list, list] = ([], [])
    for e in sorted((e for e in payload["events"] if e["kind"] == "play_card"),
                    key=lambda e: (e["replay_tick_20hz"], e["source_index"])):
        where = e["coordinates"]["native_world_units"]
        name = t.cards.get(base_key(e["card_key"])[0])
        plays[order.index(e["side"])].append((int(e["replay_tick_20hz"]), name, int(where["x"]), int(where["y"])))
    if not plays[0]:
        return None
    ys = sorted(y for *_, y in plays[0])
    turned = ys[len(ys) // 2] >= 16_000
    decks, forms, levels, merged = [], [], [], []
    for seat, who in enumerate(order):
        cards = [(t.cards.get(base_key(c["card_key"])[0]), base_key(c["card_key"])[1], int(c.get("level") or 11))
                 for c in battle[who]["players"][0]["deck"]]
        if any(name not in t.ids for name, *_ in cards):
            return None
        dealt = deal_order([c[0] for c in cards], [p[1] for p in plays[seat]])
        if dealt is None:
            return None
        cards.sort(key=lambda c: dealt.index(c[0]))
        decks.append(tuple(c[0] for c in cards))
        forms.append(tuple(c[1] for c in cards))
        levels.append(tuple(c[2] for c in cards))
        merged += [(tick, seat, name, 18_000 - x if turned else x, 32_000 - y if turned else y)
                   for tick, name, x, y in plays[seat]]
    return Game(tuple(decks), tuple(forms), tuple(levels), tuple(sorted(merged, key=lambda p: p[:2])))


def _start(game: Game):
    t = _tools()
    battle = t.sim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]])
    battle.set_command_delay_ticks(DELAY, DELAY)
    tower = [max(1, min(16, sorted(levels)[4])) for levels in game.levels]
    battle.reset(seed=0, decks=[[t.ids[c] for c in deck] for deck in game.decks], shuffle=0, start_tick=0,
                 elixir_milli=[6000, 6000], tower_hp=None, spawns=[], forms=[list(f) for f in game.forms],
                 levels=[list(v) for v in game.levels], tower_levels=tower)
    return battle


def _units(state, rng) -> tuple[list, list]:
    """The units of both sides, with our vision's mistakes."""
    t, sides = _tools(), ([], [])
    unit = t.sim.SUBTILE_PER_MILLITILE
    for e in state["entities"]:
        team, kind, card, x, y, hp, full = e[1], e[2], e[3], e[5], e[6], e[7], e[8]
        if kind in (2, 3) or not 0 <= card < len(t.names) or t.names[card] not in t.slug or rng.random() < MISS:
            continue
        name = t.slug[t.names[card]]
        name = rng.choice(list(t.slug.values())) if rng.random() < RENAME else name
        name = {"skeletons": "skeleton"}.get(name, name)
        team = 1 - team if rng.random() < FLIP else team
        sides[team].append(NS(unit=NS(name=name), hp_left=hp / max(1, full),
                              position=NS(tile_x=(x / unit - 500) / 1000, tile_y=(y / unit - 500) / 1000)))
    return sides


def _observe(state, game: Game, forms, history, elixir: float, rng, episode: str):
    t = _tools()
    allies, enemies = _units(state, rng)
    me, foe = state["players"]
    towers = {f"{side}_{who}": p["tower_hp"][i] / p["tower_max_hp"][i]
              for who, p in (("ally", me), ("enemy", foe)) for i, side in ((1, "left"), (2, "right"))}
    following = me["next_card"]
    return t.obs.build_observation_v1(
        allies=allies, enemies=enemies, our_elixir=elixir, elapsed_s=state["tick"] / 20, overtime=state["overtime"],
        tower_hp=towers, hand=[ours(t.names[c]) if c is not None and c >= 0 else "blank" for c in me["hand"]],
        next_card=ours(t.names[following]) if following is not None and following >= 0 else None, history=history,
        deck_names=[ours(c) for c in game.decks[0]], forms=forms, episode_id=episode, play_delay=DELAY)


def _label(batch, touched, hand, decision: int):
    """(action, valid) for the human's touches of this quarter second."""
    t = _tools()
    wait = t.expert.build_expert_action_batch(batch, [()], decision_ticks_by_row=[decision], perspectives=[t.seat])
    timed = []
    for index, (tick, _side, card, x, y) in enumerate(touched):
        if card not in hand:
            return wait, False
        timed.append(t.expert.TimedExpertActionV4(tick, t.action(
            owner=0, kind=t.kind, hand_slot=hand.index(card), card_id=t.obs.model_card_id(ours(card)), target_kind=t.grid,
            target_grid=(min(17, max(0, x // 1000)), min(31, max(0, y // 1000)))), index))
    if not timed:
        return wait, True
    try:
        return t.expert.build_expert_action_batch(batch, [timed], decision_ticks_by_row=[decision], perspectives=[t.seat]), True
    except (t.expert.ExpertActionAlignmentError, ValueError):
        return wait, False


def frames(game: Game, seed: int, episode: str = "demo"):
    """Every decision of the 2.6 player, in order."""
    t, rng = _tools(), random.Random(seed)
    battle, history = _start(game), []
    own_forms = rng.random() < OWN_FORMS_SHARE
    forms = list(game.forms[0]) if own_forms else [0] * 8
    tensorizer, tick = None, 0
    unit = t.sim.SUBTILE_PER_MILLITILE
    plays, at = game.plays, 0
    last = plays[-1][0] + DELAY
    while tick <= last:
        state = json.loads(battle.state_json())
        if state["game_over"]:
            return
        until = tick + STEP_TICKS if tick >= FIRST_TICK else FIRST_TICK
        window = [p for p in plays[at:] if p[0] < until]
        at += len(window)
        if tick >= FIRST_TICK:
            hand = [t.names[c] if c is not None and c >= 0 else None for c in state["players"][0]["hand"]]
            touched = [p for p in window if p[1] == 0]
            exact = state["players"][0]["elixir_milli"] / 1000
            # The bot reads whole elixir; a human touching at 3.9 is one it could not follow.
            price = sum(t.cost(t.obs.model_card_id(ours(p[2]))) for p in touched)
            shown = exact if touched and int(exact) < price else int(exact)
            known = [h[:6] for h in history if h[1] == 0 or h[0] + DELAY <= tick]
            obs = _observe(state, game, forms, known, shown, rng, episode)
            if tensorizer is None:
                me = next(p for p in obs.players if p.owner == 0)
                tensorizer = t.adapter._tensorizer(me.deck, tuple(me.metadata["form_availability"]))
                tensorizer.start_episode(obs)
            batch = tensorizer.tensorize(obs, validate=False)
            action, valid = _label(batch, touched, hand, tick)
            tensorizer.record_action(action, batch, validate=False)
            yield Frame(batch, action, valid)
        while tick < until:
            now = [p for p in window if p[0] <= tick] if window else []
            window = window[len(now):]
            commands = []
            if now:
                hands = [p["hand"] for p in json.loads(battle.state_json())["players"]]
                for touch, side, card, x, y in now:
                    if t.ids[card] in hands[side]:
                        commands.append((side, hands[side].index(t.ids[card]), x * unit, y * unit))
                        history.append((touch, side, ours(card) if side == 0 else t.slug.get(card, "blank"), 0, x // 1000, y // 1000))
            step = 1 if now else min([until] + [p[0] for p in window]) - tick
            battle.step(commands, step)
            tick += step


def index() -> list[dict]:
    """The demonstrations: ranked, won, high level, little elixir wasted (find_games.py)."""
    import pickle
    rows = pickle.loads((ROOT / "tmp" / "hog26_index.pkl").read_bytes())
    return [r for r in rows if r["type"] == "pathOfLegend" and r["won"] and min(r["lv"]) >= 15
            and r["leak"] is not None and r["leak"] <= 3]
