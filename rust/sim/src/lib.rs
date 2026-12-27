//! Many training battles side by side, for `sim/fastenv.py`.
//!
//! The battles are RoyaleSim's (vendor/RoyaleSim, MIT); this crate is what turns
//! them into the environment `sim/train_ppo.py` learns in.

pub mod board;
pub mod env;
pub mod opponent;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use royalesim::card::CardDb;
use royalesim::state::{BattleConfig, Calib};

use env::{Env, Rewards, Settings, Step, ACTIONS, NUM_PLANES, NUM_SCALARS, PLANES};
use opponent::Style;

const TICK_MS: u32 = 50;

type Look<'py> = (Bound<'py, PyByteArray>, Bound<'py, PyByteArray>, Bound<'py, PyByteArray>);

/// `values` as the bytes numpy reads back with `np.frombuffer(..., np.float32)`.
fn floats<'py>(py: Python<'py>, values: &[f32]) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_bound_with(py, values.len() * 4, |bytes| {
        bytes.chunks_exact_mut(4).zip(values).for_each(|(out, v)| out.copy_from_slice(&v.to_ne_bytes()));
        Ok(())
    })
}

struct Lane<'a> {
    env: &'a mut Env,
    planes: &'a mut [f32],
    scalars: &'a mut [f32],
    mask: &'a mut [u8],
    action: Option<i64>,
    out: Step,
    broken: bool,
}

impl Lane<'_> {
    /// Play the action, open a new battle if this one ended, and look at the board.
    fn run(&mut self) -> Result<(), String> {
        if let Some(action) = self.action {
            // The engine checks itself with panics: a battle it gives up on is dropped, and counted.
            match catch_unwind(AssertUnwindSafe(|| self.env.step(action.clamp(0, ACTIONS as i64 - 1) as usize))) {
                Ok(out) => self.out = out,
                Err(_) => {
                    self.broken = true;
                    self.out = Step { done: true, ..Step::default() };
                }
            }
            if self.out.done {
                self.env.reset()?;
            }
        }
        self.env.observe(self.planes, self.scalars);
        self.env.mask(self.mask);
        Ok(())
    }
}

#[pyclass]
struct VecBattle {
    envs: Vec<Env>,
    threads: usize,
    planes: Vec<f32>,
    scalars: Vec<f32>,
    masks: Vec<u8>,
    #[pyo3(get)]
    dropped: u64,
}

#[pymethods]
impl VecBattle {
    /// `pool`: (style, eight cards) the opponents are drawn from. Times in milliseconds.
    #[new]
    #[pyo3(signature = (num_envs, seed, deck, deck_levels, tower_level, pool, opponent_levels, rewards,
                        decide_ms = 500, after_play_ms = 1300, play_delay_ms = 0, max_ms = 310_000, threads = 8))]
    #[allow(clippy::too_many_arguments)]
    fn new(num_envs: usize, seed: u64, deck: Vec<String>, deck_levels: Vec<i32>, tower_level: i32,
           pool: Vec<(String, Vec<String>)>, opponent_levels: (i32, i32), rewards: (f32, f32, f32, f32),
           decide_ms: u32, after_play_ms: u32, play_delay_ms: u32, max_ms: u32, threads: usize) -> PyResult<Self> {
        let refuse = |what: &str| Err(PyValueError::new_err(what.to_string()));
        if num_envs == 0 || threads == 0 || pool.is_empty() || decide_ms < TICK_MS {
            return refuse("at least one battle, one thread, one opponent deck and one tick a decision");
        }
        if deck.len() != env::DECK_SIZE || deck_levels.len() != env::DECK_SIZE || pool.iter().any(|(_, d)| d.len() != env::DECK_SIZE) {
            return refuse("a deck is eight cards, each with its level");
        }
        if !(1 <= opponent_levels.0 && opponent_levels.0 <= opponent_levels.1 && opponent_levels.1 <= 16) {
            return refuse("opponent_levels: lowest then highest, within 1..=16");
        }
        let pool = pool.into_iter()
            .map(|(style, cards)| Style::from_name(&style).map(|s| (s, cards)).ok_or(style))
            .collect::<Result<_, _>>()
            .map_err(|style| PyValueError::new_err(format!("no style {style}")))?;
        let settings = Arc::new(Settings {
            deck, deck_levels, tower_level, pool, opponent_levels,
            decide_ticks: decide_ms / TICK_MS, after_play_ticks: after_play_ms / TICK_MS,
            play_delay_ticks: play_delay_ms / TICK_MS, max_ticks: max_ms / TICK_MS,
            rewards: Rewards { tower: rewards.0, crown: rewards.1, win: rewards.2, illegal: rewards.3 },
        });
        let base = Arc::new(BattleConfig::with_cards(cards().map_err(PyValueError::new_err)?));
        let envs: Vec<Env> = (0..num_envs as u64)
            .map(|i| Env::new(settings.clone(), base.clone(), seed.wrapping_add(i.wrapping_mul(0x9E37_79B9))))
            .collect::<Result<_, _>>()
            .map_err(PyValueError::new_err)?;
        Ok(VecBattle {
            envs, threads, dropped: 0,
            planes: vec![0.0; num_envs * PLANES], scalars: vec![0.0; num_envs * NUM_SCALARS], masks: vec![0; num_envs * ACTIONS],
        })
    }

    /// (planes, scalars, masks) of every battle, one after the other.
    fn observe<'py>(&mut self, py: Python<'py>) -> PyResult<Look<'py>> {
        self.run(py, None)?;
        self.look(py)
    }

    /// Play `actions`. A battle that ends starts over, and the look is at the new one.
    /// Also the rewards, and (battle, 1 won / -1 lost / 0 drawn, our crowns, theirs) of those that ended.
    fn step<'py>(&mut self, py: Python<'py>, actions: Vec<i64>) -> PyResult<(Look<'py>, Vec<f32>, Vec<(usize, i8, u8, u8)>)> {
        if actions.len() != self.envs.len() {
            return Err(PyValueError::new_err(format!("{} actions, not {}", self.envs.len(), actions.len())));
        }
        let steps = self.run(py, Some(&actions))?;
        let ended = steps.iter().enumerate().filter(|(_, s)| s.done).map(|(i, s)| (i, s.result, s.crowns[0], s.crowns[1]));
        Ok((self.look(py)?, steps.iter().map(|s| s.reward).collect(), ended.collect()))
    }
}

impl VecBattle {
    fn look<'py>(&self, py: Python<'py>) -> PyResult<Look<'py>> {
        Ok((floats(py, &self.planes)?, floats(py, &self.scalars)?, PyByteArray::new_bound(py, &self.masks)))
    }

    fn run(&mut self, py: Python<'_>, actions: Option<&[i64]>) -> PyResult<Vec<Step>> {
        let mut lanes: Vec<Lane> = self.envs.iter_mut()
            .zip(self.planes.chunks_exact_mut(PLANES))
            .zip(self.scalars.chunks_exact_mut(NUM_SCALARS))
            .zip(self.masks.chunks_exact_mut(ACTIONS))
            .enumerate()
            .map(|(i, (((env, planes), scalars), mask))| Lane {
                env, planes, scalars, mask, action: actions.map(|a| a[i]), out: Step::default(), broken: false,
            })
            .collect();
        let share = lanes.len().div_ceil(self.threads);
        py.allow_threads(|| {
            std::thread::scope(|scope| {
                let work: Vec<_> = lanes.chunks_mut(share)
                    .map(|chunk| scope.spawn(move || chunk.iter_mut().try_for_each(Lane::run)))
                    .collect();
                work.into_iter().try_for_each(|w| w.join().unwrap_or_else(|_| Err("a battle thread died".into())))
            })
        })
        .map_err(PyValueError::new_err)?;
        self.dropped += lanes.iter().filter(|lane| lane.broken).count() as u64;
        Ok(lanes.iter().map(|lane| lane.out).collect())
    }
}

/// The card values the engine is measured with (0.1.74: client 16.635, 2026-11-03).
pub fn cards() -> Result<CardDb, String> {
    CardDb::load_table(Calib::shipped().card_table)
}

/// (name, elixir) of every card a deck may hold.
#[pyfunction]
fn catalogue() -> PyResult<Vec<(String, i32)>> {
    let cards = cards().map_err(PyValueError::new_err)?;
    Ok(cards.cards.iter().filter(|c| !c.summon_only && c.elixir > 0).map(|c| (c.name.clone(), c.elixir)).collect())
}

#[pymodule]
fn clash_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecBattle>()?;
    m.add_function(wrap_pyfunction!(catalogue, m)?)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("NUM_SCALARS", NUM_SCALARS)?;
    m.add("ACTIONS", ACTIONS)?;
    Ok(())
}
