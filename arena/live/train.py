"""Teaches a copy of Apex to play from the screen what Apex plays from the full packet.

    .venvs/buildabot/Scripts/python.exe -m arena.live.train --name apex_live --hours 2

Imitation, corrected as it goes (DAgger): the copy plays Hog 2.6 games behind
arena/live/gpu.Screen - no simulated future, no projectiles, our vision's errors -
against the general Apex on the most played decks, and is taught at every moment
what the general Apex, seeing everything, would do there. Every --eval-every
updates it plays --eval-games games from fixed seeds; `best.npz` is the best of
them. Stop it any time; the same command resumes from tmp/rl/<name>.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from arena.engine import ROOT
from arena.live.gpu import Screen
from arena.specialise.games import Games
from arena.specialise.net import ApexNet
from arena.specialise.policy import calibrate, draw
from arena.specialise.train import distance, evaluate

TEACHER_PLAYS = 0.5             # share of the first games' moves made by the teacher...
TEACHER_FADES = 30              # ...gone after this many updates


@torch.no_grad()
def collect(student: Screen, teacher, games: Games, steps: int, teacher_share: float) -> dict:
    n, kept, results = games.count, {k: [] for k in ("words", "effects")}, []
    for _ in range(steps):
        words, effects = games.words, games.effects
        t_act, t_tile, _ = teacher(words, effects)               # both seats at once: labels, and the rival
        act, tile, _ = student(words[:n], effects[:n])
        lead = torch.rand(n, device=words.device) < teacher_share
        act = torch.where(lead[:, None], t_act[:n], act)
        tile = torch.where(lead[:, None, None], t_tile[:n], tile)
        slot, cell = draw(*calibrate(torch.cat((act, t_act[n:])), torch.cat((tile, t_tile[n:])), words))
        free = (words[:n, 176] & 63) != 0
        kept["words"].append(words[:n][free].cpu())
        kept["effects"].append(effects[:n][free].cpu())
        step = games.step(slot.cpu().numpy(), cell.cpu().numpy())
        results += step.won[step.done].tolist()
    return {**{k: torch.cat(v) for k, v in kept.items()}, "results": results}


def learn(student: Screen, teacher, optimiser, data: dict, batch: int, gather: int, rng) -> dict:
    order, losses, agree = rng.permutation(len(data["words"])), [], []
    if len(order) < batch * gather:                  # the first seconds of a game: nothing to play yet
        return {"loss": float("nan"), "agree": float("nan"), "moments": len(order)}
    parts = np.array_split(order, len(order) // batch // gather * gather)
    optimiser.zero_grad(set_to_none=True)
    for number, part in enumerate(parts, 1):
        index = torch.from_numpy(part)
        words, effects = (data[k][index].to("cuda", non_blocking=True) for k in ("words", "effects"))
        with torch.no_grad():
            t_act, t_tile, _ = teacher(words, effects)
        act, tile, _ = student(words, effects)
        loss = distance(act, tile, t_act, t_tile).mean()
        if not math.isfinite(float(loss.detach())):
            raise RuntimeError("the loss is not finite: stopping before the weights are touched")
        (loss / gather).backward()
        if number % gather == 0:
            torch.nn.utils.clip_grad_norm_(student.net.weights, 1.0)
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        agree.append(float((act.argmax(1) == t_act.argmax(1)).float().mean()))
    return {"loss": float(np.mean(losses)), "agree": float(np.mean(agree)), "moments": len(order)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="apex_live")
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--games", type=int, default=192)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--gather", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-games", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    folder: Path = ROOT / "tmp" / "rl" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    student, teacher = Screen(ApexNet()), ApexNet().requires_grad_(False)
    optimiser = torch.optim.AdamW(list(student.net.weights), lr=args.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0)
    state = {"update": 0, "best": None}
    resume = folder / "last.state"
    if resume.exists():
        saved = torch.load(resume, map_location="cuda", weights_only=False)
        student.net.load_state_dict(saved["net"])
        optimiser.load_state_dict(saved["optimiser"])
        state = saved["state"]
        print(f"resumed at update {state['update']}", flush=True)
    for group in optimiser.param_groups:
        group["lr"] = args.lr
    rng = np.random.default_rng([args.seed, state["update"]])

    def log(row: dict) -> None:
        with (folder / "log.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    def check() -> None:
        started = time.time()
        torch.manual_seed(1)
        scores, _ = evaluate(student, teacher, args.eval_games, args.threads, seed=9000)
        log({"update": state["update"], "eval": float(scores.mean()),
             "margin": float(1.96 * scores.std() / math.sqrt(len(scores))), "seconds": round(time.time() - started)})
        if state["best"] is None or scores.mean() > state["best"]:
            state["best"] = float(scores.mean())
            student.net.export(folder / "best.npz", f"screen only, Hog 2.6, update {state['update']}, eval {scores.mean():.3f}")
        part = resume.with_suffix(".part")
        torch.save({"net": student.net.state_dict(), "optimiser": optimiser.state_dict(), "state": state}, part)
        part.replace(resume)

    deadline = time.time() + args.hours * 3600
    if not state["update"]:
        check()
    games = Games(args.games, args.threads, args.seed + 1000 * (state["update"] + 1))
    try:
        while time.time() < deadline:
            started = time.time()
            share = TEACHER_PLAYS * max(0.0, 1 - state["update"] / TEACHER_FADES)
            data = collect(student, teacher, games, args.steps, share)
            collected = time.time()
            stats = learn(student, teacher, optimiser, data, args.batch, args.gather, rng)
            state["update"] += 1
            results = data["results"]
            log({"update": state["update"], "won": float(np.mean(results)) if results else float("nan"),
                 "ended": len(results), **stats, "collect_s": round(collected - started, 1),
                 "learn_s": round(time.time() - collected, 1)})
            if state["update"] % args.eval_every == 0:
                check()
    finally:
        games.close()
    check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
