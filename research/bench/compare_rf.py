"""Faithful offline head-to-head for RoyaleFish 12.67M models in RoyaleSim.

Reuses RoyaleFish's own code verbatim (Apache-2.0, see vendor/RoyaleFish/LICENSE+NOTICE):
  - rl_env.Battle            (match engine, COMMAND_DELAY, step/winner/tower_hp)
  - prepare_dataset.encode   (state -> V4 features, royalesim-only, no native_runner)
  - league_common.RLB/_act   (policy wrapper + action sampler)

The per-decision encode is lifted from training/league.py:worker.encode (nested, not
importable) with C.SUB/C.EF replaced by royalesim constants so native_runner is not needed.

Same deck on both sides => fair comparison (no deck confound). Mirror A-vs-A must sit near 50%.

Usage:
  RF_TABLE=client160635007_20261103 PYTHONPATH=vendor/RoyaleFish \
    .venvs/bench/Scripts/python.exe research/bench/compare_rf.py A-hog26-v995 B-general-v275 --games 20 --deck hog
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import torch

RF = Path(__file__).resolve().parents[2] / "vendor" / "RoyaleFish"
sys.path[:0] = [str(RF), str(RF / "conversion"), str(RF / "training")]

import royalesim  # noqa: E402
import rl_env  # noqa: E402
import prepare_dataset as P  # noqa: E402
from league_common import RLB, _act  # noqa: E402

SUB = royalesim.SUBTILE_PER_MILLITILE
EF = {n: i for i, n in enumerate(royalesim.ENTITY_FIELDS)}
LAND = rl_env.COMMAND_DELAY
META = json.loads((RF / "royalefish12m" / "meta.json").read_text())
_CAT = {r[0]: r for r in json.loads(
    royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2).catalogue_json())}


def load_rlb(name, device="cpu"):
    """Load a published 12.67M checkpoint as an RLB (policy + value + tau)."""
    ckpt = torch.load(RF / "models" / f"{name}.pt", map_location=device, weights_only=True)
    tau = float(ckpt["tau"])
    m = RLB(len(META["vocab"]), META["units"], META["g_w"], tau).to(device)
    m.net.load_state_dict({k[4:]: v.float() for k, v in ckpt.items() if k.startswith("net.")})
    if any(k.startswith("value.") for k in ckpt):
        m.value.load_state_dict({k[6:]: v.float() for k, v in ckpt.items() if k.startswith("value.")})
    return m.eval()


def encode(b, team):
    """Lifted from training/league.py:worker.encode (native_runner-free variant)."""
    st = b.state
    ents = []
    for e in st["entities"]:
        x, y = e[EF["x"]] // SUB, e[EF["y"]] // SUB
        tm = e[EF["team"]]
        if team == 1:
            x, y, tm = 18000 - x, 32000 - y, 1 - tm
        ents.append((e[EF["uid"]], tm, e[EF["kind"]], e[EF["card_id"]], x, y, e[EF["hp"]],
                     e[EF["max_hp"]], e[EF["flying"]], e[EF["deploy_ticks"]], e[EF["stun_ticks"]],
                     e[EF["knockback_ticks"]], e[EF["attack_phase"]], e[EF["status_flags"]] or 0,
                     e[EF["unit_type"]], e[EF["shield"]] or 0, e[EF["charge"]] or 0,
                     len(e[EF["buffs"]] or ())))
    spells = []
    for s in st["spells"]:
        ax, ay, tm = s[5] // SUB, s[6] // SUB, s[0]
        if team == 1:
            ax, ay, tm = 18000 - ax, 32000 - ay, 1 - tm
        spells.append((tm, s[1], ax, ay, s[7]))
    pl = [(p["elixir_milli"], tuple(p["hand"]), p["next_card"], tuple(p["tower_hp"]),
           tuple(map(tuple, p["evo"])), tuple(map(tuple, p["abilities"]))) for p in st["players"]]
    if team == 1:
        pl = pl[::-1]
    now = st["tick"] + LAND
    E, G, hand, buttons, ready = P.encode(
        {"tick": now, "ents": ents, "spells": spells, "players": pl,
         "overtime": st["overtime"], "rate": st["elixir_rate"]}, b.names)
    fm = dict(zip(b.decks[team], b.forms[team]))
    H = np.zeros((8, 3), np.int16)
    for k, h in enumerate(hand):
        nm = P.VOCAB[h[0]] if h[0] else None
        H[k] = [h[0], h[1] if h[1] is not None else (2 if fm.get(nm) == 2 else 0), h[2]]
    for k, x in enumerate(buttons):
        H[5 + k] = [x[0], x[1], 0]
    rows = []
    for (tk, tm, nm, f, x, y) in b.history[-160:]:
        land = tk + LAND
        mine = tm == team
        if not mine and land > now - LAND:
            continue
        mx, my = (18000 - x, 32000 - y) if team == 1 else (x, y)
        rows.append((P.VID.get(nm, 3), f, 1.0 if mine else 0.0, mx / 18000, my / 32000,
                     (now - land) / 600, 1.0))
    M = np.array(rows, np.float16).reshape(-1, 7)
    me = pl[0]
    idx = list(me[1])[:4]
    cost = st["players"][team]["hand_costs"]
    A = [(k < len(cost) and cost[k] * 1000 <= me[0]) for k in range(4)]
    S = [(k < len(idx) and _CAT[b.names[idx[k]]][1] in (2, 4, 5)) for k in range(4)]
    return E, G, H, M, ready, A, S


def _batch(enc):
    """Pack a single decision into the batch dict _act expects (N=1)."""
    E, G, H, M, R, A, S = enc
    ne, nh = max(1, len(E)), max(1, len(M))
    Eb = np.zeros((1, ne, P.ENT_W), np.float16); Eb[0, :len(E)] = E
    Mb = np.zeros((1, nh, 7), np.float16); Mb[0, :len(M)] = M
    return {"E": Eb, "N": np.array([len(E)], np.int16), "G": G[None], "H": H[None].astype(np.int16),
            "M": Mb, "R": np.array([R], np.int8), "A": np.array([A], bool),
            "S": np.array([S], bool)}


def decide(model, b, team, device):
    enc = encode(b, team)
    bt = _batch(enc)
    # X: first card forced at full elixir (match league.py:prepare)
    forced = any(enc[5]) and b.state["players"][team]["elixir_milli"] >= 10000 \
        and not any(h[1] == team for h in b.history)
    bt["X"] = np.array([forced], bool)
    c, cell, _lp, _v = _act(model, bt, np.array([0]), device, torch.float32)
    c = int(c[0]); cell = int(cell[0])
    if c < 0:
        return None
    return (c, cell % 18, cell // 18) if c < 4 else (c, 0, 0)


DECKS = {"hog": (rl_env.HOG, rl_env.FORMS)}


def play(mA, mB, seed, deck, device):
    """One game: model mA is team 0, mB is team 1. Returns winner (0/1/-1)."""
    d, f = DECKS[deck]
    b = rl_env.Battle(seed, deck0=d, deck1=d, forms0=f, forms1=f)
    models = {0: mA, 1: mB}
    while not b.done:
        acts = {}
        for team in (0, 1):
            if b.can_play(team):
                a = decide(models[team], b, team, device)
                if a is not None:
                    acts[team] = a
        b.step(acts)
    return b.winner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_a")
    ap.add_argument("model_b")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--deck", default="hog", choices=list(DECKS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if not os.environ.get("RF_TABLE"):
        print("WARN: RF_TABLE not set; card table defaults may differ from training.", file=sys.stderr)
    dev = args.device
    mA, mB = load_rlb(args.model_a, dev), load_rlb(args.model_b, dev)
    wa = wb = draw = 0
    for g in range(args.games):
        # swap sides each game to cancel first-move / side bias
        if g % 2 == 0:
            w = play(mA, mB, args.seed + g, args.deck, dev)
            res = "A" if w == 0 else "B" if w == 1 else "="
        else:
            w = play(mB, mA, args.seed + g, args.deck, dev)
            res = "A" if w == 1 else "B" if w == 0 else "="
        wa += res == "A"; wb += res == "B"; draw += res == "="
        print(f"game {g + 1}/{args.games} deck={args.deck} -> {res}  (A={wa} B={wb} draw={draw})", flush=True)
    n = max(1, wa + wb)
    print(json.dumps({"model_a": args.model_a, "model_b": args.model_b, "deck": args.deck,
                      "games": args.games, "A_wins": wa, "B_wins": wb, "draws": draw,
                      "A_winrate_decisive": round(wa / n, 3)}))


if __name__ == "__main__":
    main()
