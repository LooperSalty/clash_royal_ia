# clash_sim

The training battles in Rust: `sim/env.py`'s environment (same observations, actions, mask
and rewards) on the [RoyaleSim](https://github.com/RoyaleGym/RoyaleSim) engine (MIT), many
battles at once. `sim/fastenv.py` is its Python side.

Why not a port of `sim/engine.py`: RoyaleSim is measured tick by tick against recorded
battles, ours has 62 known gaps. A port would have been fast and wrong in the same places.

## Build

RoyaleSim 0.1.74 goes in `vendor/RoyaleSim` (not in git). Its `data/derived/arena.json` is
not in its repository either; the published package holds the same text:

```powershell
pip install royalesim==0.1.74 "maturin>=1.5,<2"
python -c "import royalesim; open('vendor/RoyaleSim/data/derived/arena.json', 'w', newline='').write(royalesim.EMBEDDED_ARENA_JSON)"
cd rust/sim
maturin build --release
pip install --force-reinstall --no-deps (Get-Item target/wheels/*.whl)
```

`cargo test --release` needs `PYO3_PYTHON` set to the virtualenv's `python.exe`.

## Train

```powershell
python -m sim.train_ppo --engine rust --opponent live --eval-opponent live,meta --envs 64 --deck hog_rider,musketeer,cannon,fireball,barb_log,ice_golem,ice_spirit,skeletons
```

Measured 2026-12-27 (RTX 4070 SUPER, 8 threads): 18,300 random decisions a second against 565
for one process of the Python simulator; 3,250 training steps a second against 1,300 with
`--engine python --envs 16`. Learning on the GPU is now the slow part.

## What our live matches changed

| Seen live | Here |
|---|---|
| A policy that won 96% at equal levels won 52% against stronger units, its live record | Real card levels on both sides, the opponent's drawn for each battle (`--opponent-levels`) |
| The hand was renumbered in the simulator, the first cause of the sim/live gap | The next card takes the slot of the one played; checkpoints say `"hand": "slots"` |
| The bot sees nothing for a while after each card (1.3 s) | The next decision waits `after_play_ms` (1 s by default) |
| The scripted opponent threw its spells anywhere | It wants three units together, or a tower when it has nothing else and 9 elixir |

## Not there yet

- Self-play (`--league`), the rule brain as an opponent, `elixir_traded` rewards: `--engine python`.
- Champion and hero abilities: their 16 actions are never legal.
- What the vision misses or misnames.
- The card values are of client 16.635 (2026-11-03), the ones the engine is calibrated with.
