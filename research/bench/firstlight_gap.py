"""Which part of the live view hurts the FirstLight Hog 2.6 specialist?

FirstLight (team 0) plays RoyaleFish's B-general in RoyaleSim, Hog 2.6 mirror,
through the very observation code of the live bot. Each condition removes or
spoils what the live bot does not see; `ideal` keeps everything that code can carry.

    .venvs/buildabot/Scripts/python.exe research/bench/firstlight_gap.py --games 8 --jobs 10
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.setdefault("RF_TABLE", "client160635007_20261103")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "research" / "bench")]

SLUG = {"HogRider": "hog_rider", "Musketeer": "musketeer", "Cannon": "cannon", "IceGolemite": "ice_golem",
        "IceSpirits": "ice_spirit", "Skeletons": "skeletons", "Fireball": "fireball", "Log": "barbarian_barrel"}
UNIT = {**SLUG, "Skeletons": "skeleton"}
IDEAL = dict(sample=False, ids=True, hp=True, history=True, delay=0, miss=0.0, flip=0.0, gap=0, base_forms=False)
LIVE = dict(ids=False, hp=False, history=False, delay=20, miss=0.24, flip=0.07, gap=40, base_forms=True)
# the live bot of 2026-12-26: enemy cards seen, 1 s between plays, the vision measured on set1-3
NOW = dict(sample=True, ids=False, hp=False, history=True, delay=20, miss=0.10, flip=0.05, gap=20, base_forms=True)
CONDITIONS = {
    "now": NOW, "now+ids": dict(NOW, ids=True), "now+hp": dict(NOW, hp=True), "now+ids+hp": dict(NOW, ids=True, hp=True),
    "ideal": {}, "ideal+sample": dict(sample=True),
    "live": LIVE, "live+sample": dict(LIVE, sample=True), "live+nogap": dict(LIVE, gap=0),
    # what could be repaired in the live bot, one by one, on the sampled mode Everlight plays best
    "sample+nogap": dict(LIVE, sample=True, gap=0), "sample+history": dict(LIVE, sample=True, history=True),
    "sample+vision": dict(LIVE, sample=True, miss=0.10, flip=0.03),
    "sample+all": dict(LIVE, sample=True, gap=0, history=True, miss=0.10, flip=0.03),
    **{f"ideal-{key}": {key: LIVE[key]} for key in LIVE},
}
FL_TICKS, RF_TICKS = 5, 10          # one decision every 0.25 s / 0.5 s
OPPONENT = "B-general-12m-424k"
# --model: folder under vendor/, checkpoint, ticks its own cards are known to be on the way
MODELS = {"hog": ("FirstLight_CR", "checkpoints/2_6hog_expert/hog26-specialist2.pt", 0),
          "everlight": ("FirstLight_CR_delay", "checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt", 20)}
_models = {}


def _setup(model):
    folder, checkpoint, _ = MODELS[model]
    os.environ["FIRSTLIGHT_DIR"] = folder
    import torch
    torch.set_num_threads(1)
    import compare_rf as C
    from brain import firstlight_obs as O, firstlight_v4_adapter as V
    C.rl_env.DECISION_TICKS = FL_TICKS
    _models.update(C=C, O=O, torch=torch, fl=V.load_specialist(str(ROOT / "vendor" / folder / checkpoint)), rf=C.load_rlb(OPPONENT))


def observe(battle, cond, history, forms, rng, episode, play_delay):
    O, sub = _models["O"], _models["C"].SUB
    st = battle.state
    sides, uids = ([], []), ([], [])
    for e in st["entities"]:
        uid, team, kind, cid, x, y, hp, max_hp = e[0], e[1], e[2], e[3], e[5], e[6], e[7], e[8]
        if kind in (2, 3) or not 0 <= cid < len(battle.names) or rng.random() < cond["miss"]:
            continue
        team = 1 - team if rng.random() < cond["flip"] else team
        sides[team].append(NS(unit=NS(name=UNIT[battle.names[cid]]), hp_left=hp / max_hp if cond["hp"] else None,
                              position=NS(tile_x=(x / sub - 500) / 1000, tile_y=(y / sub - 500) / 1000)))
        uids[team].append(uid)
    me, foe = st["players"]
    towers = {f"{side}_{who}": p["tower_hp"][i] / p["tower_max_hp"][i]
              for who, p in (("ally", me), ("enemy", foe)) for i, side in ((1, "left"), (2, "right"))}
    obs = O.build_observation_v1(
        allies=sides[0], enemies=sides[1], our_elixir=me["elixir_milli"] // 1000, elapsed_s=st["tick"] / 20,
        overtime=st["overtime"], tower_hp=towers, hand=[SLUG[battle.names[c]] for c in me["hand"]],
        next_card=SLUG[battle.names[me["next_card"]]],
        history=[h for h in history if cond["history"] or h[1] == 0],
        deck_names=[SLUG[c] for c in battle.decks[0]], forms=forms, episode_id=episode,
        play_delay=play_delay)
    if cond["ids"]:
        ids = [1000 + u for u in uids[0] + uids[1]]
        if len(ids) != len(obs.entities):
            raise RuntimeError("an entity was dropped, ids no longer line up")
        obs = replace(obs, entities=tuple(replace(e, entity_id=i) for e, i in zip(obs.entities, ids)))
    return obs


def play(job):
    name, seed, model = job
    if not _models:
        _setup(model)
    play_delay = MODELS[model][2]
    C, policy, torch = _models["C"], _models["fl"], _models["torch"]
    cond = {**IDEAL, **CONDITIONS[name]}
    rng = random.Random(seed)
    torch.manual_seed(seed)
    policy.sample = cond["sample"]
    env = C.rl_env
    shown = env.FORMS
    battle = env.Battle(seed, forms0=[0] * 8 if cond["base_forms"] else shown)
    battle.b.set_command_delay_ticks(cond["delay"], env.COMMAND_DELAY)
    form_of = dict(zip(env.HOG, shown))
    forms = [form_of[c] for c in battle.decks[0]]
    state, history, seen = policy.initial_state(), [], 0
    p_acts, plays, full, decisions, quiet_until = [], 0, 0, 0, 0
    first = None
    while not battle.done:
        for tick, team, card, form, x, y in battle.history[seen:]:
            slug = "the_log" if team == 1 and card == "Log" else SLUG[card]
            history.append((tick, team, slug, form, int(x // 1000), int(y // 1000)))
            if team == 0:
                plays += 1
                first = tick / 20 if first is None else first
                quiet_until = tick + cond["gap"]
        seen = len(battle.history)
        actions = {}
        if battle.tick >= 90 and battle.tick >= quiet_until:
            action, state, info = policy.act(observe(battle, cond, history, forms, rng, f"{name}{seed}",
                                                             play_delay), state)
            p_acts.append(info["p_act"])
            decisions += 1
            full += battle.state["players"][0]["elixir_milli"] >= 9500
            if action is not None and not battle.state["players"][0]["pending"]:
                actions[0] = action
        if battle.tick % RF_TICKS == 0 and battle.can_play(1):
            answer = C.decide(_models["rf"], battle, 1, "cpu")
            if answer is not None:
                actions[1] = answer
        battle.step(actions)
    hp = [sum(p["tower_hp"][1:]) / sum(p["tower_max_hp"][1:]) for p in battle.state["players"]]
    return name, dict(win=1.0 if battle.winner == 0 else 0.5 if battle.winner < 0 else 0.0, plays=plays,
                      seconds=battle.tick / 20, p_act=sum(p_acts) / max(1, len(p_acts)),
                      full=full / max(1, decisions), first=first or battle.tick / 20, hp=hp[0] - hp[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--only", nargs="*", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--model", choices=list(MODELS), default="hog")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    # the same seeds for every condition: paired comparisons
    jobs = [(name, args.seed + g, args.model) for g in range(args.games) for name in args.only]
    rows = defaultdict(list)
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, row in pool.map(play, jobs):
            rows[name].append(row)
    print(f"{'condition':18s} {'win%':>5s} {'towers':>7s} {'plays/min':>9s} {'p_act':>6s} {'full%':>6s} {'1st play':>8s}")
    for name in args.only:
        r = rows[name]
        mean = lambda key: sum(x[key] for x in r) / len(r)  # noqa: E731
        per_min = sum(x["plays"] for x in r) / sum(x["seconds"] for x in r) * 60
        print(f"{name:18s} {100 * mean('win'):5.0f} {mean('hp'):+7.2f} {per_min:9.1f} {mean('p_act'):6.3f} "
              f"{100 * mean('full'):6.0f} {mean('first'):8.0f}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
