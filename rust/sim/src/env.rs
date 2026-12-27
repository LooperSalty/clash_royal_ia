//! One training battle: `sim/env.py`'s ClashEnv on the RoyaleSim engine.
//!
//! Same planes, scalars, actions, mask and rewards. What our live logs asked for
//! (2026-12-27) is in `Settings`: real card levels on both sides, the wait after
//! each of our cards, the delay of a deploy.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use royalesim::state::{BattleConfig, BattleState, Outcome, HAND_SIZE};
use royalesim::Team;

use crate::board::{cell_centre, seat_cell, Rng, GRID_H, GRID_W, TILES};
use crate::opponent::{elixir_milli, Scripted, Style};

// Must stay equal to the constants of the same name in sim/env.py.
pub const DECK_SIZE: usize = 8;
pub const CARD_ACTIONS: usize = 1 + HAND_SIZE * TILES; // 0 is "hold elixir"
pub const ABILITY_SLOTS: usize = 16; // shortcut: never legal here, wire press_ability_button when our deck has a hero
pub const ACTIONS: usize = CARD_ACTIONS + ABILITY_SLOTS;
pub const NUM_PLANES: usize = 8;
pub const PLANES: usize = NUM_PLANES * TILES;
pub const NUM_SCALARS: usize = 3 + 2 * 2 + HAND_SIZE * DECK_SIZE + DECK_SIZE;

const US: Team = Team::Blue;
const THEM: Team = Team::Red;
const OPPONENT_THINKS_EVERY: u32 = 10; // ticks
const MASKS_KEPT: usize = 128;

#[derive(Clone)]
pub struct Rewards {
    pub tower: f32,
    pub crown: f32,
    pub win: f32,
    pub illegal: f32,
}

#[derive(Clone)]
pub struct Settings {
    pub deck: Vec<String>,
    pub deck_levels: Vec<i32>,
    pub tower_level: i32,
    /// (style, eight cards) the opponent is drawn from; repeats weigh more.
    pub pool: Vec<(Style, Vec<String>)>,
    /// Lowest and highest level the opponent's cards and towers are drawn at.
    pub opponent_levels: (i32, i32),
    pub decide_ticks: u32,
    /// Ticks before the next decision once we have played a card.
    pub after_play_ticks: u32,
    /// Ticks between our tap and the card leaving the hand.
    pub play_delay_ticks: u32,
    pub max_ticks: u32,
    pub rewards: Rewards,
}

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Step {
    pub reward: f32,
    pub done: bool,
    /// 1 won, -1 lost, 0 a draw or still going.
    pub result: i8,
    pub crowns: [u8; 2],
}

pub struct Env {
    settings: Arc<Settings>,
    base: Arc<BattleConfig>,
    battle: BattleState,
    opponent: Scripted,
    rng: Rng,
    deck: Vec<u16>,
    towers: [[(usize, i32); 2]; 2], // [team][left, right of our view] -> (index in tower_hp, full hit points)
    kings: [i32; 2],
    standing: [f32; 2],
    masks: HashMap<(u16, u64), Box<[bool; TILES]>>,
}

impl Env {
    pub fn new(settings: Arc<Settings>, base: Arc<BattleConfig>, seed: u64) -> Result<Env, String> {
        let mut rng = Rng::new(seed);
        let (battle, opponent) = open(&settings, &base, &mut rng)?;
        let mut env = Env {
            deck: Vec::new(), towers: [[(0, 1); 2]; 2], kings: [1; 2], standing: [0.0; 2],
            settings, base, battle, opponent, rng, masks: HashMap::new(),
        };
        env.settle()?;
        Ok(env)
    }

    pub fn reset(&mut self) -> Result<(), String> {
        (self.battle, self.opponent) = open(&self.settings, &self.base, &mut self.rng)?;
        self.settle()
    }

    /// What stays true for the whole battle, read once at its start.
    fn settle(&mut self) -> Result<(), String> {
        let cards = self.battle.cards();
        self.deck = self.settings.deck.iter()
            .map(|name| cards.index(name).ok_or_else(|| format!("no card {name}")))
            .collect::<Result<_, _>>()?;
        for team in [US, THEM] {
            let (full, ids) = (self.battle.tower_hp(team), self.battle.tower_ids(team));
            self.kings[team as usize] = full[0].max(1);
            let mut lanes: Vec<(i32, usize)> = (1..3)
                .filter_map(|k| self.battle.entities().find(|e| Some(e.id) == ids[k]).map(|e| (e.pos.x, k)))
                .collect();
            lanes.sort_unstable();
            if let [(_, left), (_, right)] = lanes[..] {
                self.towers[team as usize] = [(left, full[left].max(1)), (right, full[right].max(1))];
            } else {
                return Err("a side without its two princess towers".into());
            }
        }
        self.standing = [self.tower_total(US), self.tower_total(THEM)];
        Ok(())
    }

    /// Shares of life left of the left and right princess towers.
    fn lanes(&self, team: Team) -> [f32; 2] {
        let hp = self.battle.tower_hp(team);
        self.towers[team as usize].map(|(k, full)| hp[k] as f32 / full as f32)
    }

    /// Shares of life left of the king, left and right towers.
    fn shares(&self, team: Team) -> [f32; 3] {
        let [left, right] = self.lanes(team);
        [self.battle.tower_hp(team)[0] as f32 / self.kings[team as usize] as f32, left, right]
    }

    /// What the reward pays for: the two princess towers, as in sim/env.py.
    fn tower_total(&self, team: Team) -> f32 {
        self.lanes(team).iter().sum()
    }

    pub fn step(&mut self, action: usize) -> Step {
        self.step_watched(action, |_, _| {})
    }

    /// `step`, with `watch(battle, our towers' and theirs)` called after every tick.
    pub fn step_watched(&mut self, action: usize, mut watch: impl FnMut(&BattleState, [[f32; 3]; 2])) -> Step {
        let rewards = &self.settings.rewards;
        let mut out = Step::default();
        let mut ticks = self.settings.decide_ticks;
        if action > 0 {
            let cell = (action - 1) % TILES;
            let at = cell_centre(US, (cell % GRID_W) as i32, (cell / GRID_W) as i32);
            if action < CARD_ACTIONS && self.battle.deploy_slot(US, (action - 1) / TILES, at).is_ok() {
                ticks = ticks.max(self.settings.after_play_ticks);
            } else {
                out.reward += rewards.illegal;
            }
        }
        for _ in 0..ticks {
            if self.battle.tick_count() % OPPONENT_THINKS_EVERY == 0 {
                self.opponent.act(&mut self.battle, &mut self.rng);
            }
            self.battle.tick();
            watch(&self.battle, [self.shares(US), self.shares(THEM)]);
            if self.battle.is_done() {
                break;
            }
        }
        let now = [self.tower_total(US), self.tower_total(THEM)];
        out.reward += rewards.tower * ((self.standing[1] - now[1]).max(0.0) - (self.standing[0] - now[0]).max(0.0));
        self.standing = now;
        out.crowns = self.battle.crowns();
        out.done = self.battle.is_done() || self.battle.tick_count() >= self.settings.max_ticks;
        if out.done {
            out.result = match self.battle.outcome() {
                Some(Outcome::Winner(team)) => if team == US { 1 } else { -1 },
                _ => 0,
            };
            out.reward += rewards.crown * (f32::from(out.crowns[0]) - f32::from(out.crowns[1]))
                + rewards.win * f32::from(out.result);
        }
        out
    }

    /// The board as we see it. `planes`: 8 x 32 x 18.
    pub fn observe(&self, planes: &mut [f32], scalars: &mut [f32]) {
        planes.fill(0.0);
        scalars.fill(0.0);
        for unit in self.battle.entities().filter(|e| !e.kind.is_crown_tower()) {
            let cell = seat_cell(US, unit.pos);
            let theirs = usize::from(unit.team != US);
            planes[theirs * TILES + cell] += 1.0;
            planes[(2 + theirs) * TILES + cell] += unit.hp as f32 / 1000.0;
            planes[(4 + theirs) * TILES + cell] += f32::from(u8::from(unit.flying));
            planes[(6 + theirs) * TILES + cell] += f32::from(u8::from(unit.kind.is_building()));
        }
        scalars[0] = elixir_milli(&self.battle, US) as f32 / 10_000.0;
        scalars[1] = (self.battle.time_ms() as f32 / 180_000.0).min(1.0);
        scalars[2] = self.battle.elixir_multiplier() as f32 / 3.0;
        scalars[3..5].copy_from_slice(&self.lanes(US));
        scalars[5..7].copy_from_slice(&self.lanes(THEM));
        for slot in 0..HAND_SIZE {
            if let Some(k) = self.battle.hand_card(US, slot).ok().and_then(|card| self.place_in_deck(card)) {
                scalars[7 + slot * DECK_SIZE + k] = 1.0;
            }
        }
        if let Some(k) = self.battle.queue_cards(US).first().and_then(|&card| self.place_in_deck(card)) {
            scalars[7 + HAND_SIZE * DECK_SIZE + k] = 1.0;
        }
    }

    fn place_in_deck(&self, card: u16) -> Option<usize> {
        self.deck.iter().position(|&c| c == card)
    }

    /// 1 where the action is legal now. Holding always is.
    pub fn mask(&mut self, mask: &mut [u8]) {
        mask.fill(0);
        mask[0] = 1;
        if self.battle.is_done() {
            return;
        }
        let mut hasher = DefaultHasher::new();
        for b in self.battle.entities().filter(|e| e.kind.is_building()) {
            (b.pos.x, b.pos.y, b.team as u8, b.card_idx).hash(&mut hasher);
        }
        let buildings = hasher.finish();
        let (elixir, costs) = (elixir_milli(&self.battle, US), self.battle.hand_costs(US));
        for slot in 0..HAND_SIZE {
            let Ok(card) = self.battle.hand_card(US, slot) else { continue };
            let ready = self.battle.check_deploy_slot(US, slot, cell_centre(US, 9, 20));
            use royalesim::state::DeployError as E;
            if costs[slot] * 1000 > elixir
                || matches!(ready, Err(E::TooEarly { .. } | E::GameOver | E::CardPending | E::NotEnoughElixir { .. } | E::NothingToMirror))
            {
                continue;
            }
            // Where a card may land depends on the buildings standing, and is asked 576 times: kept.
            if self.masks.len() >= MASKS_KEPT {
                self.masks.clear();
            }
            let battle = &self.battle;
            let cells = self.masks.entry((card, buildings)).or_insert_with(|| {
                let mut cells = Box::new([false; TILES]);
                for (cell, legal) in cells.iter_mut().enumerate() {
                    let at = cell_centre(US, (cell % GRID_W) as i32, (cell / GRID_W) as i32);
                    *legal = battle.check_deploy_slot(US, slot, at).is_ok();
                }
                cells
            });
            for (out, &legal) in mask[1 + slot * TILES..].iter_mut().zip(cells.iter()) {
                *out = u8::from(legal);
            }
        }
    }
}

const _: () = assert!(GRID_H * GRID_W == TILES);

fn open(settings: &Settings, base: &BattleConfig, rng: &mut Rng) -> Result<(BattleState, Scripted), String> {
    let (style, deck) = &settings.pool[rng.below(settings.pool.len() as u32) as usize];
    let (low, high) = settings.opponent_levels;
    let level = low + rng.below((high - low + 1) as u32) as i32;
    let mut config = base.clone();
    config.decks = [settings.deck.clone(), deck.clone()];
    config.deck_levels = [playable(base, &settings.deck, &settings.deck_levels)?, playable(base, deck, &[level; DECK_SIZE])?];
    config.tower_level = [settings.tower_level, level];
    config.shuffle_decks = true;
    config.command_delay_ticks = [settings.play_delay_ticks, 0];
    let battle = BattleState::try_new(rng.next(), config)?;
    Ok((battle, Scripted::new(THEM, *style, rng)))
}

/// `levels`, raised for the rarities that do not exist that low (a legendary starts at 9).
fn playable(base: &BattleConfig, deck: &[String], levels: &[i32]) -> Result<Vec<i32>, String> {
    deck.iter().zip(levels).map(|(name, &level)| {
        let card = base.cards.index(name).ok_or_else(|| format!("no card {name}"))?;
        (level..=16).find(|&l| base.cards.level_multiplier(card, l).is_ok()).ok_or_else(|| format!("{name} has no level {level} or more"))
    }).collect()
}
