# clash_sim

Rust port of the simulator core (`sim/`). **Scaffold only: nothing is simulated yet.**
ML, vision and ADB stay in Python (see `docs/adapter_and_rust_plan.md`).

## Build

```sh
cd rust/sim
pip install maturin
maturin develop --release   # needs an active virtualenv
cargo test
```

## API

| `clash_sim.Battle` | `sim/env.py` `ClashEnv` |
|---|---|
| `Battle(seed=0)` | `ClashEnv(seed=0)` |
| `reset(seed=None)` | `reset(seed)`, returns `(obs, info)` |
| `step(action) -> (reward, done)` | returns `(obs, reward, terminated, truncated, info)` |
| `observation() -> (planes, scalars)` | `obs["planes"]`, `obs["scalars"]`; flat lists here |

Still missing before `sim/train_ppo.py` can use it: action mask, `terminated` versus
`truncated`, `info`, opponent choice, deck, reward weights, numpy arrays.

## Parity, required before removing any Python

1. Record traces from the Python sim: seed, action sequence, then reward, done and
   observation at each step, and the final result.
2. Replay them in Rust: same seed and actions must give the same outcome.
3. The Python sim draws from `random.Random(seed)`. Either reproduce that generator
   in Rust or remove randomness from the traced scenarios.
4. Switch training behind a flag once parity holds.
5. Only then remove the Python sim.
