//! The scripted opponent of `sim/opponents.py`: a real deck, a plausible plan,
//! a human reaction time. One thing differs: it casts a spell on units standing
//! together, or on a tower when its bar is nearly full, never at an empty spot.

use royalesim::card::CardKind;
use royalesim::state::{BattleState, HAND_SIZE};
use royalesim::Team;

use crate::board::{cell_centre, seat_tile, Rng};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Cycle,
    Control,
    Beatdown,
}

impl Style {
    pub fn from_name(name: &str) -> Option<Style> {
        match name {
            "cycle" => Some(Style::Cycle),
            "control" => Some(Style::Control),
            "beatdown" => Some(Style::Beatdown),
            _ => None,
        }
    }

    /// Elixir banked before attacking, and milliseconds before answering a threat.
    fn plan(self) -> (i32, f64) {
        match self {
            Style::Cycle => (5, 600.0),
            Style::Control => (7, 900.0),
            Style::Beatdown => (9, 1100.0),
        }
    }
}

const BETWEEN_PUSHES_MS: i64 = 1200;
const SPELL_REACH: f64 = 2.5;           // tiles around a spell's target
const SPELL_WORTH: usize = 3;           // units together that are worth a spell
const TOWER_SPELL_ELIXIR: i32 = 9;

pub struct Scripted {
    pub team: Team,
    style: Style,
    reaction_ms: f64,
    threat_since: Option<i64>,
    last_play: i64,
}

impl Scripted {
    pub fn new(team: Team, style: Style, rng: &mut Rng) -> Scripted {
        let reaction_ms = style.plan().1 * rng.between(0.6, 1.6);
        Scripted { team, style, reaction_ms, threat_since: None, last_play: -9999 }
    }

    /// Play a card if the plan calls for one. Tiles are as this seat sees them: own king at y 31.
    pub fn act(&mut self, battle: &mut BattleState, rng: &mut Rng) {
        let now = battle.time_ms();
        let elixir = battle.elixir(self.team);
        let costs = battle.hand_costs(self.team);
        let (mut units, mut spells) = (Vec::new(), Vec::new());
        for slot in 0..HAND_SIZE {
            let Ok(card) = battle.hand_card(self.team, slot) else { continue };
            if costs[slot] > 0 && costs[slot] * 1000 <= elixir_milli(battle, self.team) {
                let spell = battle.cards().get(card).kind == CardKind::Spell;
                (if spell { &mut spells } else { &mut units }).push((slot, costs[slot]));
            }
        }
        let foes: Vec<(f64, f64)> = battle
            .entities()
            .filter(|e| e.team != self.team && !e.kind.is_crown_tower())
            .map(|e| seat_tile(self.team, e.pos))
            .collect();

        if let Some(&(slot, _)) = spells.first() {
            let crowd = foes
                .iter()
                .map(|a| (foes.iter().filter(|b| (a.0 - b.0).hypot(a.1 - b.1) <= SPELL_REACH).count(), *a))
                .max_by(|a, b| a.0.cmp(&b.0));
            match crowd {
                Some((count, (x, y))) if count >= SPELL_WORTH => return self.play(battle, slot, x as i32, y as i32, now),
                _ if elixir >= TOWER_SPELL_ELIXIR && units.is_empty() => {
                    let lane = if rng.below(2) == 0 { 3 } else { 14 };
                    return self.play(battle, slot, lane, 6, now);
                }
                _ => {}
            }
        }
        if units.is_empty() {
            return;
        }

        // The deepest one in our half is what has to be answered.
        let threat = foes.iter().filter(|(_, y)| *y > 16.0).max_by(|a, b| a.1.total_cmp(&b.1)).copied();
        if let Some((x, y)) = threat {
            let since = *self.threat_since.get_or_insert(now);
            if (now - since) as f64 >= self.reaction_ms {
                let slot = pick(&units, true, rng);
                let (x, y) = (rng.near(x as i32, 2, 1, 16), rng.near(y as i32 - 1, 1, 18, 28));
                self.play(battle, slot, x, y, now);
            }
            return;
        }
        self.threat_since = None;
        if elixir < self.style.plan().0 || now - self.last_play < BETWEEN_PUSHES_MS {
            return;
        }
        let lane = if rng.below(2) == 0 { 3 } else { 14 };
        let x = rng.near(lane, 2, 1, 16);
        let y = if self.style == Style::Beatdown { rng.near(27, 1, 24, 29) } else { rng.near(17, 2, 16, 22) };
        let slot = pick(&units, self.style == Style::Cycle, rng);
        self.play(battle, slot, x, y, now);
    }

    fn play(&mut self, battle: &mut BattleState, slot: usize, x: i32, y: i32, now: i64) {
        if battle.deploy_slot(self.team, slot, cell_centre(self.team, x.clamp(0, 17), y.clamp(0, 31))).is_ok() {
            self.last_play = now;
        }
    }
}

pub fn elixir_milli(battle: &BattleState, team: Team) -> i32 {
    let (have, unit) = battle.elixir_raw(team);
    (have * 1000 / unit) as i32
}

/// A slot, the cheap (or the dear) end twice as likely as the next one, and so on.
fn pick(options: &[(usize, i32)], cheap: bool, rng: &mut Rng) -> usize {
    let mut ranked = options.to_vec();
    ranked.sort_by_key(|&(_, cost)| if cheap { cost } else { -cost });
    let total = (1u32 << ranked.len()) - 1;
    let mut left = rng.below(total);
    for (i, &(slot, _)) in ranked.iter().enumerate() {
        let weight = 1u32 << (ranked.len() - 1 - i);
        if left < weight {
            return slot;
        }
        left -= weight;
    }
    ranked[0].0
}
