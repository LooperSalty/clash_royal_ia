"""Specialises a copy of Apex-18M on Hog 2.6, against the general Apex on the most played decks.

    .venvs/buildabot/Scripts/python.exe -m arena.specialise.train --name apex26 --hours 10

PPO from the published weights, in a few large steps per update and held near the
general model by a KL penalty: a night here is a hundredth of Apex's own training,
and small noisy steps only wear its skill away. Every --eval-every updates the copy
plays the general model's seat against it, with the same seeds as the untouched
general did at the start. `best.npz` is only written when it beats that by the
paired margin; a copy that falls behind by it goes back to its last good weights
with half the step and twice the hold. Stop it any time; the same command resumes
from tmp/rl/<name>.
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
from arena.specialise.games import GAMMA, OWN_DECKS, Games
from arena.specialise.net import ApexNet
from arena.specialise.policy import calibrate, draw, log_prob

LAMBDA = 0.95
CLIP, KL_STOP = 0.15, 0.02
VALUE_WEIGHT, ENTROPY = 0.5, 0.002
HL_SIGMA = 0.045                # width of the value target, as in Apex's own training
WARMUP = 6                      # updates that only teach the new value head
FORCED_SHARE = 0.25             # of the moments with nothing to play, kept for the value head


def returns(rewards, dones, values, last):
    """GAE over [T, N]: advantages and value targets."""
    advantage, out = np.zeros_like(last), np.empty_like(rewards)
    following = last
    for t in reversed(range(len(rewards))):
        alive = 1.0 - dones[t]
        delta = rewards[t] + GAMMA * following * alive - values[t]
        advantage = delta + GAMMA * LAMBDA * alive * advantage
        out[t], following = advantage, values[t]
    return out, out + values


def value_loss(logits, target, centres):
    near = (-0.5 * ((centres - target[:, None]) / HL_SIGMA) ** 2).softmax(-1)
    return -(near * logits.float().log_softmax(-1)).sum(-1)


@torch.no_grad()
def collect(net, rival, games: Games, steps: int) -> dict:
    """Both sides play calibrated, as they are judged: with raw odds the copy trained at a
    way of playing that won 37% and never moved the 54% it was measured on (2026-12-25)."""
    n = games.count
    kept = {k: [] for k in ("words", "effects", "slot", "cell", "logp")}
    values, rewards, dones, played = [], [], [], []
    for _ in range(steps):
        words, effects = games.words, games.effects
        act, tile, value = net(words[:n], effects[:n])
        act, tile = calibrate(act, tile, words[:n])
        slot, cell = draw(act, tile)
        r_act, r_tile, _ = rival(words[n:], effects[n:])
        r_slot, r_cell = draw(*calibrate(r_act, r_tile, words[n:]))
        for key, item in zip(kept, (words[:n], effects[:n], slot, cell, log_prob(act, tile, slot, cell))):
            kept[key].append(item.cpu())
        values.append(net.expected(value).cpu().numpy())
        step = games.step(torch.cat((slot, r_slot)).cpu().numpy(), torch.cat((cell, r_cell)).cpu().numpy())
        rewards.append(step.reward)
        dones.append(step.done.astype(np.float32))
        played += step.won[step.done].tolist()
    last = net.expected(net(games.words[:n], games.effects[:n])[2]).cpu().numpy()
    advantage, target = returns(np.stack(rewards), np.stack(dones), np.stack(values), last)
    data = {k: torch.cat(v) for k, v in kept.items()}
    data["advantage"] = torch.from_numpy(advantage.reshape(-1))
    data["target"] = torch.from_numpy(target.reshape(-1).clip(-1.4, 1.4))
    data["free"] = (data["words"][:, 176] & 63) != 0            # something could be played
    spread = target.var()
    data["explained"] = 1 - (target - np.stack(values)).var() / max(spread, 1e-6)
    data["results"] = played
    return data


def distance(act, tile, g_act, g_tile) -> torch.Tensor:
    """KL from the general model's play to ours: its option, and the tile of each card it would play."""
    def kl(theirs, ours):
        a, b = theirs.float().log_softmax(-1), ours.float().log_softmax(-1)
        return (a.exp() * (a - b).clamp(-50, 50)).sum(-1)
    return kl(g_act, act) + (g_act.float().softmax(-1)[:, 1:5] * kl(g_tile, tile)).sum(-1)


def learn(net, rival, optimiser, data: dict, batch: int, gather: int, epochs: int, hold: float, warmup: bool,
          rng) -> dict:
    """Steps on `gather` batches at a time."""
    free = data["free"].numpy()
    pick = np.flatnonzero(free | (rng.random(len(free)) < FORCED_SHARE))
    chosen = data["advantage"][torch.from_numpy(np.flatnonzero(free))]
    mean, std = chosen.mean(), chosen.std().clamp_min(1e-4)
    stats, stop, steps = [], False, 0
    optimiser.zero_grad(set_to_none=True)
    for _ in range(1 if warmup else epochs):
        parts = np.array_split(rng.permutation(pick), max(gather, len(pick) // batch // gather * gather))
        for number, part in enumerate(parts, 1):
            index = torch.from_numpy(part)
            row = {k: data[k][index].to("cuda", non_blocking=True)
                   for k in ("words", "effects", "slot", "cell", "logp", "advantage", "target", "free")}
            act, tile, value = net(row["words"], row["effects"])
            act, tile = calibrate(act, tile, row["words"])
            weight = row["free"].float() / row["free"].float().sum().clamp_min(1)
            change = log_prob(act, tile, row["slot"], row["cell"]) - row["logp"]
            ratio, gain = change.exp(), (row["advantage"] - mean.item()) / std.item()
            surrogate = torch.minimum(ratio * gain, ratio.clamp(1 - CLIP, 1 + CLIP) * gain)
            odds = act.float().log_softmax(-1)
            entropy = -(odds.exp() * odds.clamp_min(-30)).sum(-1)
            fit = value_loss(value, row["target"], net.centres).mean()
            with torch.no_grad():
                g_act, g_tile, _ = rival(row["words"], row["effects"])
                g_act, g_tile = calibrate(g_act, g_tile, row["words"])
            away = (distance(act, tile, g_act, g_tile) * weight).sum()
            policy = -((surrogate + ENTROPY * entropy) * weight).sum() + hold * away
            loss = VALUE_WEIGHT * fit if warmup else policy + VALUE_WEIGHT * fit
            kl = float((((ratio - 1) - change) * weight).sum().detach())
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError("the loss is not finite: stopping before the weights are touched")
            if not warmup and kl > KL_STOP:
                stop = True
                break
            (loss / gather).backward()
            if number % gather == 0:
                torch.nn.utils.clip_grad_norm_(net.weights, 0.5)
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
                steps += 1
            stats.append((kl, float(fit.detach()), float((entropy * weight).sum().detach()), float(away.detach())))
        if stop:
            optimiser.zero_grad(set_to_none=True)
            break
    kl, fit, entropy, away = np.mean(stats, axis=0) if stats else (kl, *[float("nan")] * 3)
    return {"kl": kl, "value_loss": fit, "entropy": entropy, "from_general": away, "steps": steps, "stopped": stop}


@torch.no_grad()
def evaluate(net, rival, count: int, threads: int, seed: int, own=OWN_DECKS) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated play on both seats, one game per slot from fixed seeds: (1 / 0.5 / 0, rival deck) each."""
    games = Games(count, threads, seed, own)
    try:
        result, deck, n = np.full(count, np.nan), games.playing.copy(), count
        while np.isnan(result).any():
            a, b, _ = net(games.words[:n], games.effects[:n])
            c, d, _ = rival(games.words[n:], games.effects[n:])
            slot, cell = draw(*calibrate(torch.cat((a, c)), torch.cat((b, d)), games.words))
            step = games.step(slot.cpu().numpy(), cell.cpu().numpy())
            fresh = step.done & np.isnan(result)
            result[fresh] = step.won[fresh]
        return result, deck
    finally:
        games.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="apex26")
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--games", type=int, default=192)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--gather", type=int, default=5, help="batches per optimiser step")
    parser.add_argument("--hold", type=float, default=0.1, help="weight of the KL to the general model")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--eval-games", type=int, default=512)
    parser.add_argument("--seed", type=int, default=26)
    args = parser.parse_args()
    folder: Path = ROOT / "tmp" / "rl" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    net, rival = ApexNet(), ApexNet().requires_grad_(False)
    optimiser = torch.optim.AdamW(
        [{"params": list(net.weights), "lr": args.lr}, {"params": [net.value], "lr": 1e-3}],
        betas=(0.9, 0.99), eps=1e-5, weight_decay=0)
    state = {"update": 0, "best": None, "general": None, "lr": args.lr, "hold": args.hold, "good": None}
    resume = folder / "last.state"          # not .pt: tools take the newest .pt of tmp/rl for a policy of ours
    if resume.exists():
        saved = torch.load(resume, map_location="cuda", weights_only=False)
        net.load_state_dict(saved["net"])
        optimiser.load_state_dict(saved["optimiser"])
        state = saved["state"]
        print(f"resumed at update {state['update']}", flush=True)
    rng = np.random.default_rng([args.seed, state["update"]])

    def log(row: dict) -> None:
        with (folder / "log.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    def save() -> None:
        part = resume.with_suffix(".part")
        torch.save({"net": net.state_dict(), "optimiser": optimiser.state_dict(), "state": state}, part)
        part.replace(resume)

    def check() -> None:
        started = time.time()
        scores, _ = evaluate(net, rival, args.eval_games, args.threads, seed=9000)
        if state["general"] is None:
            state["general"] = scores           # the untouched copy: the bar to clear
        gap = scores - state["general"]
        margin = 1.96 * gap.std() / math.sqrt(len(gap))
        log({"update": state["update"], "eval": float(scores.mean()), "general": float(state["general"].mean()),
             "gain": float(gap.mean()), "margin": float(margin), "seconds": round(time.time() - started)})
        if state["update"] and gap.mean() > margin and (state["best"] is None or scores.mean() > state["best"]):
            state["best"] = float(scores.mean())
            net.export(folder / "best.npz", f"Hog 2.6, update {state['update']}, eval {scores.mean():.3f}")
        if gap.mean() < -margin:
            state["lr"], state["hold"] = state["lr"] / 2, state["hold"] * 2
            log({"update": state["update"], "back_to_good": True, "lr": state["lr"], "hold": state["hold"]})
            net.load_state_dict(state["good"])
            optimiser.state.clear()
            optimiser.param_groups[0]["lr"] = state["lr"]
        else:
            state["good"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        save()

    deadline = time.time() + args.hours * 3600
    if state["general"] is None:
        check()
    games = Games(args.games, args.threads, args.seed + 1000 * (state["update"] + 1))
    try:
        while time.time() < deadline:
            started = time.time()
            data = collect(net, rival, games, args.steps)
            collected = time.time()
            stats = learn(net, rival, optimiser, data, args.batch, args.gather, args.epochs, state["hold"],
                          state["update"] < WARMUP, rng)
            state["update"] += 1
            results = data["results"]
            log({"update": state["update"], "won": float(np.mean(results)) if results else float("nan"),
                 "ended": len(results), "explained": float(data["explained"]), **stats,
                 "collect_s": round(collected - started, 1), "learn_s": round(time.time() - collected, 1)})
            if state["update"] % args.eval_every == 0:
                check()
            elif state["update"] % 10 == 0:
                save()
    finally:
        games.close()
    check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
