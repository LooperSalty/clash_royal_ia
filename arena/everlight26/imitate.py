"""Stage 1: a copy of Everlight learns the moves of the best Hog 2.6 games.

    .venvs/buildabot/Scripts/python.exe -m arena.everlight26.imitate --name ev26 --epochs 2

Worker processes replay the games (demos.py), the GPU learns 32 decisions of 16
games at a time and carries each game's memory to the next 32. The author's losses
and learning rate, except for the value head, which won games alone would only teach
to say "won". Games never trained on are scored before the first step and every
`--check` steps; tmp/rl/<name>/best.pt is the best of them. Run again to resume.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import time
import zlib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
import torch.multiprocessing as mp

from arena.everlight26 import demos

EVERLIGHT = demos.ROOT / "vendor" / "FirstLight_CR_delay" / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
RUNS = demos.ROOT / "tmp" / "rl"
STEPS = 32                      # decisions in a row, 8 s of play
GROUP = 4                       # games one worker plays side by side
GROUPS = 4                      # workers' pieces learned together: 16 games
HELD_OUT = 20                   # one game in this many is never trained on
CHECK_GAMES = 48
WARMUP = 100


def held_out(tag: str) -> bool:
    return zlib.crc32(tag.encode()) % HELD_OUT == 0


# ------------------------------------------------------------------ workers

def _games(rows, seed: int):
    """(frames, seed) of each recorded game of `rows`; games the engine cannot hold are skipped."""
    import pyarrow.parquet as pq
    for row in rows:
        group, index = row["at"]
        table = pq.ParquetFile(row["file"]).read_row_group(group, columns=["replay_tag", "payload_json"])
        payload = json.loads(table["payload_json"][index].as_py())
        game = demos.read_game(payload, row["side"])
        if game is not None:
            yield demos.frames(game, zlib.crc32(row["tag"].encode()) + seed, row["tag"])


def _chunks(rows, seed: int):
    """[STEPS] frames of one game after another; the last one is filled up with frames that teach nothing."""
    for game in _games(rows, seed):
        first, held = True, []
        for frame in game:
            held.append(frame)
            if len(held) == STEPS:
                yield first, held
                first, held = False, []
        if held:
            yield first, held + [replace(held[-1], valid=False)] * (STEPS - len(held))


def _piece(chunks) -> bytes:
    """GROUP chunks as one time-major record."""
    from native_runner.training.v4.tensors import concatenate_padded_tensor_records, concatenate_tensor_records
    frames = [chunk[step] for step in range(STEPS) for _first, chunk in chunks]
    shape = (STEPS, len(chunks))
    start = torch.zeros(shape, dtype=torch.bool)
    start[0] = torch.tensor([first for first, _chunk in chunks])
    return pickle.dumps((concatenate_padded_tensor_records(tuple(f.batch for f in frames)).to_storage(),
                         concatenate_tensor_records(tuple(f.action for f in frames)),
                         torch.tensor([f.valid for f in frames]).reshape(shape), start), protocol=5)


def _work(rows, seed: int, queue) -> None:
    """Pieces of GROUP games side by side until `rows` run out, then None."""
    torch.set_num_threads(1)
    lanes = [_chunks(rows[lane::GROUP], seed) for lane in range(GROUP)]
    try:
        while True:
            chunks = [next(lane, None) for lane in lanes]
            if None in chunks:
                break
            queue.put(_piece(chunks))
    finally:
        queue.put(None)


class Supply:
    """(worker, piece) from every worker in turn."""

    def __init__(self, rows, seed: int, workers: int):
        context = mp.get_context("spawn")
        self.queues = [context.Queue(3) for _ in range(workers)]
        self.processes = [context.Process(target=_work, args=(rows[i::workers], seed, q), daemon=True)
                          for i, q in enumerate(self.queues)]
        for process in self.processes:
            process.start()

    def __iter__(self):
        alive = list(range(len(self.queues)))
        while len(alive) >= GROUPS:
            for worker in list(alive):
                piece = self.queues[worker].get(timeout=600)
                if piece is None:
                    alive.remove(worker)
                else:
                    yield worker, pickle.loads(piece)

    def stop(self) -> None:
        for process in self.processes:
            process.terminate()


# ----------------------------------------------------------------- learning

def _join(pieces, device):
    """Pieces of [STEPS, GROUP] rows as one time-major batch on the GPU."""
    from native_runner.training.v4.tensors import concatenate_padded_tensor_records, concatenate_tensor_records
    batch = concatenate_padded_tensor_records(tuple(p[0] for p in pieces))
    actions = concatenate_tensor_records(tuple(p[1] for p in pieces))
    lanes = GROUP * len(pieces)
    order = torch.arange(len(pieces) * STEPS * GROUP).reshape(len(pieces), STEPS, GROUP).permute(1, 0, 2).reshape(-1)
    batch, actions = batch.index_select(order).to_model_input(device), actions.index_select(order).to(device)
    valid, start = (torch.cat([p[i] for p in pieces], 1).to(device) for i in (2, 3))
    return (tuple(batch.narrow_batch(t * lanes, lanes) for t in range(STEPS)),
            tuple(actions.narrow_batch(t * lanes, lanes) for t in range(STEPS)), valid, start)


def evaluate(model, pieces, state, argmax: bool = False):
    from native_runner.training.v4.imitation import ILLossWeightsV4, ILSequenceV4, imitation_loss
    from native_runner.training.v4.learning import evaluate_recurrent_sequence
    observations, actions, valid, start = _join(pieces, state.hidden.device)
    with torch.autocast("cuda", torch.bfloat16):
        read = evaluate_recurrent_sequence(model, observations, actions, start, initial_state=state, validate=False,
                                           preencode_observations=True, fused=True, collect_argmax=argmax,
                                           mid_chunk_reset=False)
    sequence = ILSequenceV4(observations, actions, start, valid, torch.zeros_like(read.value))
    # Humans play on about one decision in twenty: weighing those more, as the author's first
    # stage does, would teach to play more often than they do.
    loss = imitation_loss(sequence, read, weights=ILLossWeightsV4(value=0.0), gate_act_weight=1.0)
    return loss, read, actions, valid


class Memory:
    """The LSTM state of every worker's games."""

    def __init__(self, model):
        self.model, self.kept = model, {}

    def of(self, workers):
        from native_runner.training.v4.tensors import RecurrentPolicyStateV4
        fresh = lambda: self.model.initial_state(GROUP, device="cuda")  # noqa: E731
        states = [self.kept.get(w) or fresh() for w in workers]
        return RecurrentPolicyStateV4(hidden=torch.cat([s.hidden for s in states], self.axis(states[0].hidden)),
                                      cell=torch.cat([s.cell for s in states], self.axis(states[0].cell)))

    @staticmethod
    def axis(tensor) -> int:
        return tensor.dim() - 2                  # [batch, hidden] or [layers, batch, hidden]

    def keep(self, workers, state) -> None:
        from native_runner.training.v4.tensors import RecurrentPolicyStateV4
        axis = self.axis(state.hidden)
        for i, worker in enumerate(workers):
            part = [t.detach().narrow(axis, i * GROUP, GROUP) for t in (state.hidden, state.cell)]
            self.kept[worker] = RecurrentPolicyStateV4(hidden=part[0], cell=part[1])


def batches(supply):
    """GROUPS pieces at a time, of as many workers: Supply goes round them and stops below that."""
    held = []
    for item in supply:
        held.append(item)
        if len(held) == GROUPS:
            yield held
            held = []


@torch.no_grad()
def check(model, pieces) -> dict[str, float]:
    """How well the held-out humans' moves are foreseen: lower losses, higher shares."""
    model.eval()
    memory, sums, counts = Memory(model), defaultdict(float), defaultdict(float)
    for held in pieces:
        workers = [w for w, _ in held]
        loss, read, actions, valid = evaluate(model, [p for _, p in held], memory.of(workers), argmax=True)
        memory.keep(workers, read.final_state)
        for head in ("gate", "candidate", "target"):
            n = float(getattr(loss, f"{head}_count"))
            sums[head] += float(getattr(loss, head)) * n
            counts[head] += n
        gate = torch.stack([a.gate for a in actions]) == 1
        played, frames = gate & valid, valid
        right = torch.stack([a.candidate_index[:, 0] for a in actions])
        seen = read.argmax.candidate_argmax[..., 0]
        sums["same card"] += float(((seen == right) & played).sum())
        counts["same card"] += float(played.sum())
        p_act = torch.where(gate, read.components.gate_log_prob.exp(), 1 - read.components.gate_log_prob.exp())
        for name, where in (("p play when they play", played), ("p play when they wait", frames & ~gate)):
            sums[name] += float((p_act * where).sum())
            counts[name] += float(where.sum())
    model.train()
    return {k: round(sums[k] / max(1.0, counts[k]), 4) for k in sums}


def rows_with_place() -> list[dict]:
    """demos.index() with each game's place in its file (cached: finding them takes a minute)."""
    import pyarrow.parquet as pq
    cache = demos.ROOT / "tmp" / "hog26_places.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    wanted = {r["tag"]: r for r in demos.index()}
    for path in sorted({r["file"] for r in wanted.values()}):
        file = pq.ParquetFile(path)
        for group in range(file.num_row_groups):
            for i, tag in enumerate(file.read_row_group(group, columns=["replay_tag"])["replay_tag"].to_pylist()):
                if tag in wanted:
                    wanted[tag]["at"] = (group, i)
    rows = [{k: r[k] for k in ("tag", "file", "side", "at")} for r in wanted.values()]
    cache.write_bytes(pickle.dumps(rows))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="ev26")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--check", type=int, default=600, help="steps between two scores on the held-out games")
    parser.add_argument("--max-steps", type=int, default=0, help="stop early (trial run)")
    args = parser.parse_args()
    demos._tools()                               # puts FirstLight on the path
    from native_runner.training.v4.checkpoint import read_actor_critic_checkpoint, save_actor_critic_checkpoint
    folder = RUNS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    last, best = folder / "last.pt", folder / "best.pt"
    model = demos._tools().adapter.load_specialist(str(last if last.exists() else EVERLIGHT), device="cuda").model
    extra = dict(read_actor_critic_checkpoint(EVERLIGHT, map_location="cpu")["extra"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    done = {"step": 0, "epoch": 0, "in_epoch": 0, "best": None}
    if last.exists():
        payload = read_actor_critic_checkpoint(last, map_location="cuda")
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        done = payload["extra"]["progress"]
        del payload

    def log(**row) -> None:
        print(json.dumps(row), flush=True)
        with (folder / "log.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")

    def save(path: Path) -> None:
        save_actor_critic_checkpoint(path, model, optimizer=optimizer, update_step=done["step"], training_stage="v4-il", gamma_per_decision=1.0,
                                     extra={**extra, "progress": dict(done)})

    rows = rows_with_place()
    kept = sorted((r for r in rows if held_out(r["tag"])), key=lambda r: r["tag"])[:CHECK_GAMES]
    train = [r for r in rows if not held_out(r["tag"])]
    # Four workers, all their games side by side, held in memory.
    reader = Supply(kept, 0, GROUPS)
    tests = list(batches(reader))
    reader.stop()                                # the longest games' workers still hold pieces
    log(games=len(train), held_out=len(kept), check_batches=len(tests))
    if done["best"] is None:
        scores = check(model, tests)
        done["best"] = scores["gate"] * 1.0 + 0.05 * (scores["candidate"] + scores["target"])
        log(step=0, everlight=scores)

    def score() -> float:
        scores = check(model, tests)
        # Per decision: the gate counts on all of them, card and tile on the one in twenty that plays.
        value = scores["gate"] + 0.05 * (scores["candidate"] + scores["target"])
        log(step=done["step"], epoch=done["epoch"], total=round(value, 5), **scores)
        if value < done["best"]:
            done["best"] = value
            save(best)
        return value

    # cuDNN trains an LSTM in training mode only; the model has no dropout.
    model.train()
    per_epoch = len(train) * 28 // (GROUP * GROUPS)          # about 28 chunks a game
    planned = max(1, args.epochs * per_epoch)
    for epoch in range(done["epoch"], args.epochs):
        order = random.Random(epoch).sample(train, len(train))
        skipped = done["in_epoch"] * GROUP * GROUPS // 28     # games already learned before a stop
        supply, memory = Supply(order[skipped:], epoch + 1, args.workers), Memory(model)
        started, since, losses = time.time(), done["step"], defaultdict(float)
        try:
            for held in batches(supply):
                workers = [w for w, _ in held]
                rate = args.lr * min(1.0, (done["step"] + 1) / WARMUP) * max(0.1, 1 - done["step"] / planned)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                loss, read, _actions, _valid = evaluate(model, [p for _, p in held], memory.of(workers))
                optimizer.zero_grad(set_to_none=True)
                loss.total.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if norm != norm:
                    raise RuntimeError(f"loss is not a number at step {done['step']}")
                optimizer.step()
                memory.keep(workers, read.final_state)
                done["step"] += 1
                done["in_epoch"] += 1
                for head in ("gate", "candidate", "target"):
                    losses[head] += float(getattr(loss, head).detach())
                if done["step"] % 50 == 0:
                    n = done["step"] - since
                    log(step=done["step"], of=planned, **{k: round(v / 50, 4) for k, v in losses.items()}, norm=round(norm, 2),
                        decisions_per_s=round(n * STEPS * GROUP * GROUPS / (time.time() - started)))
                    losses.clear()
                if done["step"] % args.check == 0:
                    paused = time.time()
                    score()
                    save(last)
                    started += time.time() - paused
                if args.max_steps and done["step"] >= args.max_steps:
                    return 0
        finally:
            supply.stop()
        done.update(epoch=epoch + 1, in_epoch=0)
        score()
        save(last)
    log(finished=True, best=done["best"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
