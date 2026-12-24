//! Rust port of the simulator core. SCAFFOLD: the API mirrors `sim/env.py`
//! (`ClashEnv`), but no combat is simulated yet.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// Must stay equal to the constants of the same name in sim/env.py.
pub const GRID_W: usize = 18;
pub const GRID_H: usize = 32;
pub const TILES: usize = GRID_W * GRID_H;
pub const NUM_SLOTS: usize = 4;
pub const DECK_SIZE: usize = 8;
pub const CARD_ACTIONS: usize = 1 + NUM_SLOTS * TILES; // 0 is "hold elixir"
pub const ABILITY_SLOTS: usize = 16;
pub const ACTIONS: usize = CARD_ACTIONS + ABILITY_SLOTS;
pub const NUM_PLANES: usize = 8;
pub const NUM_SCALARS: usize = 3 + 2 * 2 + NUM_SLOTS * DECK_SIZE + DECK_SIZE;

#[pyclass]
pub struct Battle {
    seed: u64,
}

#[pymethods]
impl Battle {
    #[new]
    #[pyo3(signature = (seed = 0))]
    pub fn new(seed: u64) -> Self {
        Battle { seed }
    }

    /// As `ClashEnv.reset`: take the given seed, else advance by one.
    #[pyo3(signature = (seed = None))]
    pub fn reset(&mut self, seed: Option<u64>) {
        self.seed = seed.unwrap_or(self.seed.wrapping_add(1));
        // TODO: rebuild the match (decks, towers, opponent) from the seed.
    }

    /// Returns `(reward, done)`. STUB: validates the action, simulates nothing.
    pub fn step(&mut self, action: usize) -> PyResult<(f32, bool)> {
        if action >= ACTIONS {
            return Err(PyValueError::new_err(format!(
                "action {action} out of range 0..{ACTIONS}"
            )));
        }
        // TODO: play the card, run 500 ms of ticks, shape the reward.
        Ok((0.0, false))
    }

    /// Returns `(planes, scalars)`, planes flattened in (plane, y, x) order.
    /// STUB: all zeros, as `observe(None)` does.
    // shortcut: Vec becomes a Python list, switch to the `numpy` crate before training on it.
    pub fn observation(&self) -> (Vec<f32>, Vec<f32>) {
        (
            vec![0.0; NUM_PLANES * GRID_H * GRID_W],
            vec![0.0; NUM_SCALARS],
        )
    }

    #[getter]
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

#[pymodule]
fn clash_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Battle>()?;
    m.add("GRID_W", GRID_W)?;
    m.add("GRID_H", GRID_H)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("NUM_SCALARS", NUM_SCALARS)?;
    m.add("ACTIONS", ACTIONS)?;
    Ok(())
}
