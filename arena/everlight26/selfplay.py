"""Stage 2: the Hog 2.6 copy of Everlight improves by playing.

    .venvs/buildabot/Scripts/python.exe -W ignore -m arena.everlight26.selfplay --name sp26 --hours 9

Two games in three are against itself on the most played decks, the others against
the untouched Everlight on decks drawn evenly (the "exam", whose score is the progress). Decks that beat it come back more often. PPO with
the settings Everlight was trained with, held near the start (tmp/rl/ev26/blend_15.pt).
If the exam falls well under its best, the best weights come back with a smaller step.
Run again to resume (tmp/rl/<name>/last.pt).
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from collections import deque
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

from arena.engine import ROOT
from arena.everlight26 import demos
from arena.everlight26.duel import EVERLIGHT
from arena.everlight26.table import RIVALS, STEPS, set_priority, work

START = ROOT / "tmp" / "rl" / "ev26" / "blend_15.pt"
GAMES = 16                      # at a table, played side by side and learned together
TABLES = 2                      # of a worker process: it plays one while the network looks at the other
CHUNKS = 4                      # sequences of STEPS decisions a game gives to each update
GAMMA, LAMBDA = 0.9997, 0.98
CLIP, VALUE, ENTROPY, ANCHOR, NORM = 0.1, 0.5, 0.0005, 0.05, 0.5
JOIN = 4                        # sequences of a worker's games in one step of the optimiser
TARGET_KL = 0.01
EXAM = 400                      # last exam games that make the score
FALL = 0.08                     # below the best score by this much: back to the best
READY = 14                      # tables answered together
# shortcut: no older versions among the rivals, a third network made every answer a third slower;
# add them back if it starts to beat itself and no longer Everlight.


def advantages(reward, value, done, valid, last_value):
    """Generalised advantages [steps, games]; a step that is not valid belongs to no game."""
    out, gain = np.zeros_like(reward), np.zeros_like(last_value)
    following = last_value
    for t in reversed(range(len(reward))):
        alive = valid[t] & ~done[t]
        delta = reward[t] + GAMMA * following * alive - value[t]
        gain = np.where(valid[t], delta + GAMMA * LAMBDA * gain * alive, 0.0)
        out[t], following = gain, np.where(valid[t], value[t], 0.0)
    return out


def parts(components) -> torch.Tensor:
    """[..., 5] log-probabilities: gate, cards, tiles, nothing (the delay is no choice), a second card."""
    return torch.stack([components.gate_log_prob, components.candidate_log_prob.sum(-1), components.target_log_prob.sum(-1),
                        torch.zeros_like(components.gate_log_prob), components.continue_log_prob], -1).float()


class Trainer:
    def __init__(self, args):
        demos._tools()                                  # puts the right FirstLight branch on the path
        self.args, self.folder = args, ROOT / "tmp" / "rl" / args.name
        self.folder.mkdir(parents=True, exist_ok=True)
        load = lambda path: demos._tools().adapter.load_specialist(str(path), device="cuda").model  # noqa: E731
        last = self.folder / "last.pt"
        self.models = {"current": load(last if last.exists() else START), "exam": load(EVERLIGHT)}
        self.anchor = load(START)
        self.optimizer = torch.optim.Adam(self.models["current"].parameters(), lr=args.lr, eps=1e-5)
        from native_runner.training.v4.checkpoint import read_actor_critic_checkpoint
        self.extra = dict(read_actor_critic_checkpoint(EVERLIGHT, map_location="cpu")["extra"])
        self.done = dict(update=0, lr=args.lr, best=None, scores=None, exam=[], games=0, decisions=0)
        if last.exists():
            payload = read_actor_critic_checkpoint(last, map_location="cuda")
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            self.done = payload["extra"]["progress"]
        self.exam = deque(self.done["exam"], maxlen=EXAM)
        count = args.workers * TABLES
        rows = 2 * GAMES * count
        state = self.models["current"].initial_state(rows, device="cuda")
        self.hidden, self.cell = state.hidden, state.cell
        self.anchor_state = [self.anchor.initial_state(GAMES, device="cuda") for _ in range(count)]
        context = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        for i in range(args.workers):
            ends = [context.Pipe() for _ in range(TABLES)]
            process = context.Process(target=work, daemon=True,
                                      args=([theirs for _, theirs in ends], GAMES, 1000 * (self.done["update"] + 1) + i))
            process.start()
            for ours, theirs in ends:
                theirs.close()
                self.pipes.append(ours)
            self.processes.append(process)
        set_priority(0x8000)
        self.held: dict[int, dict] = {}

    # ------------------------------------------------------------- playing

    def rows(self, worker: int) -> torch.Tensor:
        return torch.arange(2 * GAMES * worker, 2 * GAMES * (worker + 1), device="cuda")

    def state(self, at):
        from native_runner.training.v4.tensors import RecurrentPolicyStateV4
        return RecurrentPolicyStateV4(hidden=self.hidden[at], cell=self.cell[at])

    @torch.inference_mode()
    def answer(self, looks: dict[int, dict], keep: list) -> dict:
        """Choose every seat's action; the learners' steps go to `keep`."""
        from native_runner.training.v4.tensors import concatenate_padded_tensor_records, concatenate_tensor_records
        workers = list(looks)
        batch = concatenate_padded_tensor_records(tuple(looks[w]["batch"] for w in workers)).to_model_input("cuda")
        at = torch.cat([self.rows(w) for w in workers])
        starts = torch.from_numpy(np.concatenate([looks[w]["starts"] for w in workers])).cuda()
        player = np.concatenate([["current"] * GAMES + looks[w]["rivals"] for w in workers])
        before = self.state(at)
        chosen, order, value, parts_ = [], [], torch.zeros(len(at), device="cuda"), torch.zeros(len(at), 5, device="cuda")
        for name, model in self.models.items():
            mine = torch.from_numpy(np.flatnonzero(player == name)).cuda()
            if not len(mine):
                continue
            with torch.autocast("cuda", torch.bfloat16):
                out = model.sample_for_ppo_rollout(batch.index_select(mine), before.index_select(mine),
                                                   episode_start=starts[mine], validate=False)
            self.hidden[at[mine]] = out.next_state.hidden.to(self.hidden.dtype)
            self.cell[at[mine]] = out.next_state.cell.to(self.cell.dtype)
            value[mine], parts_[mine] = out.value.float(), parts(out.action_components)
            chosen.append(out.actions)
            order.append(mine)
        back = torch.argsort(torch.cat(order))
        actions = concatenate_tensor_records(tuple(chosen)).index_select(back).to("cpu")
        value, parts_ = value.cpu().numpy(), parts_.cpu()
        learners = torch.arange(GAMES)
        for i, worker in enumerate(workers):
            first, look = 2 * GAMES * i, looks[worker]
            # Copied: a view would be sent with every table's actions behind it, more than a
            # pipe holds, and both ends would wait for each other.
            mine = actions.index_select(torch.arange(first, first + 2 * GAMES))
            learner = slice(first, first + GAMES)
            keep[worker].append(dict(
                batch=look["batch"].index_select(learners), actions=mine.index_select(learners), valid=look["valid"],
                starts=torch.from_numpy(look["starts"][:GAMES]), value=value[learner], parts=parts_[learner].clone(),
                state=before.narrow_batch(first, GAMES).detach().to("cpu") if len(keep[worker]) % STEPS == 0 else None))
            self.pipes[worker].send_bytes(pickle.dumps(dict(actions=mine, scores=self.done["scores"]), protocol=5))
        return actions

    @torch.inference_mode()
    def value_of(self, worker: int) -> np.ndarray:
        """What the learners of a held look are worth, without playing it."""
        look = self.held[worker]
        batch = look["batch"].narrow_batch(0, GAMES).to_model_input("cuda")
        with torch.autocast("cuda", torch.bfloat16):
            context = self.models["current"].forward(batch, self.state(self.rows(worker)[:GAMES]), validate=False,
                                                     episode_start=torch.from_numpy(look["starts"][:GAMES]).cuda())
        return np.where(look["valid"], context.value.float().cpu().numpy(), 0.0)

    def collect(self) -> tuple[list, list]:
        """STEPS * CHUNKS decisions of every game: the steps of each worker, and the games that ended."""
        length = STEPS * CHUNKS
        steps, results, looks = [[] for _ in self.pipes], [], self.held
        self.held = {}
        while len(self.held) < len(self.pipes):
            missing = [p for i, p in enumerate(self.pipes) if i not in looks and i not in self.held]
            enough = min(READY, len(looks) + len(missing))
            while len(looks) < enough:
                for pipe in wait([p for i, p in enumerate(self.pipes) if i not in looks and i not in self.held], timeout=300):
                    worker, look = self.pipes.index(pipe), pickle.loads(pipe.recv_bytes())
                    results += look["results"]
                    if steps[worker]:
                        steps[worker][-1].update(reward=look["reward"], done=look["done"])
                    if len(steps[worker]) == length:
                        self.held[worker] = look
                    else:
                        looks[worker] = look
                left = sum(i not in looks and i not in self.held for i in range(len(self.pipes)))
                enough = min(enough, len(looks) + left)
            if looks:
                self.answer(looks, steps)
                looks = {}
        return steps, results

    # ------------------------------------------------------------ learning

    def sequences(self, steps):
        """One item for every worker and STEPS decisions: tensors on the CPU, ready to learn from."""
        items = []
        for worker, rows in enumerate(steps):
            table = {k: np.stack([r[k] for r in rows]) for k in ("reward", "value", "done", "valid")}
            gain = advantages(table["reward"], table["value"], table["done"], table["valid"], self.value_of(worker))
            for first in range(0, len(rows), STEPS):
                part, cut = rows[first:first + STEPS], slice(first, first + STEPS)
                items.append(dict(worker=worker, state=part[0]["state"], batches=[r["batch"] for r in part],
                                  actions=[r["actions"] for r in part], starts=torch.stack([r["starts"] for r in part]),
                                  parts=torch.stack([r["parts"] for r in part]), valid=torch.from_numpy(table["valid"][cut]),
                                  value=torch.from_numpy(table["value"][cut]), gain=torch.from_numpy(gain[cut])))
        return items

    def read(self, model, item, state):
        from native_runner.training.v4.learning import evaluate_recurrent_sequence
        from native_runner.training.v4.tensors import concatenate_padded_tensor_records
        whole = concatenate_padded_tensor_records(tuple(item["batches"])).to_model_input("cuda")
        with torch.autocast("cuda", torch.bfloat16):
            return evaluate_recurrent_sequence(
                model, tuple(whole.narrow_batch(t * GAMES, GAMES) for t in range(STEPS)), tuple(a.to("cuda") for a in item["actions"]),
                item["starts"].cuda(), initial_state=state, validate=False, preencode_observations=True, fused=True,
                mid_chunk_reset=False)

    def learn(self, items) -> dict:
        from native_runner.training.v4.ppo_anchor import anchor_kl_terms, value_only_parameter_names
        model, notes = self.models["current"], {}
        with torch.inference_mode():                    # the start's opinion of the same moves, with its own memory
            for item in items:
                out = self.read(self.anchor, item, self.anchor_state[item["worker"]])
                self.anchor_state[item["worker"]] = out.final_state
                item["anchor"] = parts(out.components).cpu()
        valid = torch.cat([i["valid"].reshape(-1) for i in items])
        gains = torch.cat([i["gain"].reshape(-1) for i in items])[valid]
        value = torch.cat([i["value"].reshape(-1) for i in items])[valid]
        target = gains + value
        notes["value explains"] = float(1 - (target - value).var() / target.var())
        mean, spread = gains.mean(), gains.std() + 1e-8
        only_value = self.done["update"] < self.args.warm
        names = set(value_only_parameter_names(model))
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(not only_value or name in names)
        for group in self.optimizer.param_groups:
            group["lr"] = self.args.lr * 10 if only_value else self.done["lr"]
        model.train()                                   # cuDNN wants it for the backward pass; there is no dropout
        sums, steps, stop = np.zeros(6), 0, False
        for _ in range(self.args.passes):
            order = random.sample(items, len(items))
            for first in range(0, len(order), JOIN):
                self.optimizer.zero_grad(set_to_none=True)
                now = np.zeros(6)
                for item in order[first:first + JOIN]:
                    seen = item["valid"].cuda()
                    count = seen.sum().clamp_min(1)
                    share = lambda x: (x * seen).sum() / count  # noqa: E731
                    out = self.read(model, item, item["state"].to("cuda"))
                    new, old = parts(out.components), item["parts"].cuda()
                    change = new.sum(-1) - old.sum(-1)
                    ratio, gain = change.exp(), (item["gain"].cuda() - mean) / spread
                    policy = -share(torch.minimum(ratio * gain, ratio.clamp(1 - CLIP, 1 + CLIP) * gain))
                    before, goal = item["value"].cuda(), (item["gain"] + item["value"]).cuda()
                    near = before + (out.value.float() - before).clamp(-0.2, 0.2)
                    value_loss = 0.5 * share(torch.maximum((out.value.float() - goal) ** 2, (near - goal) ** 2))
                    first_action = item["actions"]
                    kl = anchor_kl_terms(new, item["anchor"].cuda(), gate=torch.stack([a.gate for a in first_action]).cuda(),
                                         micro_action_count=torch.stack([a.micro_action_count for a in first_action]).cuda())
                    hold = share(kl["gate"] + kl["candidate"] + kl["target"] + kl["continue"])
                    loss = VALUE * value_loss
                    if not only_value:
                        loss = loss + policy - ENTROPY * share(out.entropy.float()) + ANCHOR * hold
                    (loss / JOIN).backward()
                    with torch.no_grad():
                        now += np.array([float(v) for v in (policy, value_loss, share(ratio - 1 - change), share((ratio - 1).abs() > CLIP),
                                                            hold, share(out.entropy.float()))]) / JOIN
                if not steps:
                    notes["kl before learning"] = float(now[2])
                sums, steps = sums + now, steps + 1
                if not only_value and now[2] > 1.5 * TARGET_KL:
                    stop = True
                    break
                norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], NORM))
                if norm != norm:
                    raise RuntimeError("the gradient is not a number")
                self.optimizer.step()
            if stop:
                break
        model.eval()
        return {**notes, **dict(zip(("policy", "value", "kl", "clipped", "from start", "entropy"), (sums / steps).tolist())),
                "steps": steps}

    # ------------------------------------------------------------- the run

    def save(self, path: Path) -> None:
        from native_runner.training.v4.checkpoint import save_actor_critic_checkpoint
        self.done["exam"] = list(self.exam)
        save_actor_critic_checkpoint(path, self.models["current"], optimizer=self.optimizer, update_step=self.done["update"],
                                     training_stage="v4-ppo", gamma_per_decision=GAMMA, gae_lambda=LAMBDA,
                                     extra={**self.extra, "progress": dict(self.done)})

    def log(self, row: dict) -> None:
        text = json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        print(text, flush=True)
        with (self.folder / "log.jsonl").open("a", encoding="utf-8") as file:
            file.write(text + "\n")

    def count(self, results) -> dict:
        """Deck scores and the exam, from the games that ended."""
        if self.done["scores"] is None:
            self.done["scores"] = [0.3] * self.decks()
        for r in results:
            if r["deck"] >= 0:
                self.done["scores"][r["deck"]] += 0.1 * (r["score"] - self.done["scores"][r["deck"]])
            if r["rival"] == "exam":
                self.exam.append(r["score"])
        self.done["games"] += len(results)
        row = {f"won {name}": [round(sum(s) / len(s), 3), len(s)] for name, _ in RIVALS
               if (s := [r["score"] for r in results if r["rival"] == name])}
        plays, seen = sum(r["plays"] for r in results), sum(r["decisions"] for r in results)
        if plays:
            row.update(plays_a_minute=240 * plays / seen, at_10=sum(r["full"] for r in results) / seen,
                       hogs=sum(r["hogs"] for r in results) / plays, fireballs=sum(r["fireballs"] for r in results) / plays)
        return row

    def decks(self) -> int:
        if not hasattr(self, "_decks"):
            table = json.loads((ROOT / "data" / "top_decks.json").read_text(encoding="utf-8"))["decks"]
            chair = _names()
            self._decks = sum(chair(d["cards"]) for d in table)
        return self._decks

    def judge(self) -> dict:
        """Keep the best exam score's weights, and go back to them after a fall."""
        if len(self.exam) < EXAM:
            return {}
        score, best = sum(self.exam) / len(self.exam), self.done["best"]
        if best is None or score > best:
            self.done["best"] = score
            self.save(self.folder / "best.pt")
        elif score < best - FALL:
            from native_runner.training.v4.checkpoint import read_actor_critic_checkpoint
            payload = read_actor_critic_checkpoint(self.folder / "best.pt", map_location="cuda")
            self.models["current"].load_state_dict(payload["model_state_dict"])
            self.optimizer.state.clear()
            self.done["lr"] /= 2
            self.exam.clear()
            return {"back to the best, step now": self.done["lr"]}
        return {}

    def run(self) -> None:
        end = time.time() + 3600 * self.args.hours
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no sleep while this runs
        for model in self.models.values():
            model.set_ppo_rollout_sampling(True)
        while time.time() < end and (not self.args.updates or self.done["update"] < self.args.updates):
            started = time.time()
            steps, results = self.collect()
            played = time.time()
            notes = self.learn(self.sequences(steps))
            decisions = sum(int(r["valid"].sum()) for rows in steps for r in rows)
            del steps                            # several GB, or the next games would be held beside them
            self.done["update"] += 1
            self.done["decisions"] += decisions
            row = dict(update=self.done["update"], games=self.done["games"] + len(results), **self.count(results), **notes)
            row.update(self.judge())
            row.update(exam=[round(sum(self.exam) / max(1, len(self.exam)), 3), len(self.exam)], play_s=played - started,
                       learn_s=time.time() - played, decisions=decisions, memory=torch.cuda.max_memory_allocated() / 1e9)
            self.log(row)
            if self.done["update"] % 5 == 0:
                self.save(self.folder / "last.pt")
        self.save(self.folder / "last.pt")

    def stop(self) -> None:
        for pipe in self.pipes:
            pipe.close()
        for process in self.processes:
            process.join(5)
            if process.is_alive():
                process.terminate()


def _names():
    """Whether Everlight knows every card of a deck, as Table does, without loading a model."""
    tools = demos._tools()
    slug = lambda c: "barbarian_barrel" if c in ("Log", "BarbLog") else tools.slug.get(c, "blank")  # noqa: E731
    return lambda cards: "blank" not in (names := [slug(c) for c in cards]) and len(set(names)) == 8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="sp26")
    parser.add_argument("--hours", type=float, default=9.0)
    parser.add_argument("--updates", type=int, default=0, help="stop after this many (trial run)")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--warm", type=int, default=6, help="first updates that teach the value head alone")
    args = parser.parse_args()
    trainer = Trainer(args)
    try:
        trainer.run()
    finally:
        trainer.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
