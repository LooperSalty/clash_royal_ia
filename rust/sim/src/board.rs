//! The 18x32 grid of the policy, its two seats, and the random numbers.
//!
//! A seat sees itself at the bottom: row 31 is behind its own king. Blue plays
//! up the engine's y axis, so its rows are reversed; Red's columns are.

use royalesim::fixed::{Vec2, SUBTILE};
use royalesim::Team;

pub const GRID_W: usize = 18;
pub const GRID_H: usize = 32;
pub const TILES: usize = GRID_W * GRID_H;

/// The engine's point at the middle of cell (x, y) of `team`'s view.
pub fn cell_centre(team: Team, x: i32, y: i32) -> Vec2 {
    let (x, y) = match team {
        Team::Blue => (x, GRID_H as i32 - 1 - y),
        Team::Red => (GRID_W as i32 - 1 - x, y),
    };
    Vec2 { x: x * SUBTILE + SUBTILE / 2, y: y * SUBTILE + SUBTILE / 2 }
}

/// Where `pos` is on `team`'s grid, in tiles.
pub fn seat_tile(team: Team, pos: Vec2) -> (f64, f64) {
    let (x, y) = (f64::from(pos.x) / f64::from(SUBTILE), f64::from(pos.y) / f64::from(SUBTILE));
    match team {
        Team::Blue => (x, GRID_H as f64 - y),
        Team::Red => (GRID_W as f64 - x, y),
    }
}

/// The cell of `team`'s grid that holds `pos`.
pub fn seat_cell(team: Team, pos: Vec2) -> usize {
    let column = (pos.x / SUBTILE).clamp(0, GRID_W as i32 - 1) as usize;
    let row = (pos.y / SUBTILE).clamp(0, GRID_H as i32 - 1) as usize;
    match team {
        Team::Blue => (GRID_H - 1 - row) * GRID_W + column,
        Team::Red => row * GRID_W + GRID_W - 1 - column,
    }
}

/// SplitMix64: enough for shuffling opponents, and the same on every machine.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u32) -> u32 {
        ((self.next() >> 32) * u64::from(n) >> 32) as u32
    }

    pub fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `value` moved by up to `spread`, inside low..=high.
    pub fn near(&mut self, value: i32, spread: i32, low: i32, high: i32) -> i32 {
        (value + self.below(2 * spread as u32 + 1) as i32 - spread).clamp(low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_holds_its_own_centre_in_both_seats() {
        for team in [Team::Blue, Team::Red] {
            for cell in 0..TILES {
                let centre = cell_centre(team, (cell % GRID_W) as i32, (cell / GRID_W) as i32);
                assert_eq!(seat_cell(team, centre), cell);
            }
        }
    }

    #[test]
    fn the_seats_see_the_board_turned_half_way_round() {
        let point = cell_centre(Team::Blue, 3, 20);
        assert_eq!(seat_cell(Team::Red, point), 11 * GRID_W + 14);
    }
}
