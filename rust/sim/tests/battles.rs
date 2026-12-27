use std::sync::Arc;

use clash_sim::board::{cell_centre, TILES};
use clash_sim::env::{Env, Rewards, Settings, ACTIONS, NUM_SCALARS, PLANES};
use clash_sim::opponent::Style;
use royalesim::state::BattleConfig;
use royalesim::Team;

fn deck() -> Vec<String> {
    ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "BarbLog"].map(String::from).to_vec()
}

fn env(opponent_level: i32, seed: u64) -> Env {
    let settings = Settings {
        deck: deck(),
        deck_levels: vec![9; 8],
        tower_level: 9,
        pool: vec![(Style::Cycle, deck())],
        opponent_levels: (opponent_level, opponent_level),
        decide_ticks: 10,
        after_play_ticks: 26,
        play_delay_ticks: 0,
        max_ticks: 6200,
        rewards: Rewards { tower: 10.0, crown: 3.0, win: 10.0, illegal: -0.01 },
    };
    let base = BattleConfig::with_cards(clash_sim::cards().unwrap());
    Env::new(Arc::new(settings), Arc::new(base), seed).unwrap()
}

struct Look {
    planes: Vec<f32>,
    scalars: Vec<f32>,
    mask: Vec<u8>,
}

fn look(env: &mut Env) -> Look {
    let mut l = Look { planes: vec![0.0; PLANES], scalars: vec![0.0; NUM_SCALARS], mask: vec![0; ACTIONS] };
    env.observe(&mut l.planes, &mut l.scalars);
    env.mask(&mut l.mask);
    l
}

/// Every reward of a battle where we play the `nth` legal action each time.
fn play(env: &mut Env, nth: usize) -> (Vec<f32>, i8) {
    let mut rewards = Vec::new();
    loop {
        let legal: Vec<usize> = look(env).mask.iter().enumerate().filter(|(_, &m)| m == 1).map(|(i, _)| i).collect();
        let step = env.step(legal[(nth * rewards.len()) % legal.len()]);
        rewards.push(step.reward);
        if step.done {
            return (rewards, step.result);
        }
    }
}

#[test]
fn the_shapes_are_those_of_sim_env_py() {
    assert_eq!((ACTIONS, PLANES, NUM_SCALARS), (2321, 8 * 32 * 18, 47));
}

#[test]
fn the_same_seed_gives_the_same_battle() {
    assert_eq!(play(&mut env(9, 4), 7), play(&mut env(9, 4), 7));
    assert_ne!(play(&mut env(9, 4), 7).0, play(&mut env(9, 5), 7).0);
}

#[test]
fn doing_nothing_loses() {
    let lost = (0..4).filter(|&seed| play(&mut env(11, seed), 0).1 == -1).count();
    assert_eq!(lost, 4);
}

#[test]
fn every_legal_action_is_accepted_and_the_card_is_replaced_in_its_place() {
    let mut e = env(9, 2);
    let mut first = look(&mut e);
    while first.mask.iter().map(|&m| usize::from(m)).sum::<usize>() < 2 {
        e.step(0);                                    // nobody can play in the opening seconds
        first = look(&mut e);
    }
    let action = first.mask.iter().rposition(|&m| m == 1).unwrap();
    let slot = (action - 1) / TILES;
    assert!(e.step(action).reward > -0.005, "a legal action was refused");
    let after = look(&mut e);
    let hand = |l: &Look, s: usize| l.scalars[7 + s * 8..15 + s * 8].to_vec();
    for other in (0..4).filter(|&s| s != slot) {
        assert_eq!(hand(&first, other), hand(&after, other), "slot {other} moved");
    }
    assert_ne!(hand(&first, slot), hand(&after, slot));
}

#[test]
fn troops_go_on_our_half_and_spells_anywhere() {
    let mut e = env(9, 3);
    for _ in 0..40 {
        e.step(0);
    }
    let l = look(&mut e);
    for slot in 0..4 {
        let card = (0..8).find(|&k| l.scalars[7 + slot * 8 + k] == 1.0).unwrap();
        let theirs = l.mask[1 + slot * TILES..][..15 * 18].iter().any(|&m| m == 1);
        assert_eq!(theirs, card == 6, "card {card}");  // Fireball; the barrel is thrown from our half
    }
}

#[test]
fn the_seats_mirror_each_other() {
    let (ours, theirs) = (cell_centre(Team::Blue, 0, 31), cell_centre(Team::Red, 0, 31));
    assert_eq!((ours.x, ours.y), (9_000, 9_000));
    assert_eq!((theirs.x, theirs.y), (18 * 18_000 - 9_000, 32 * 18_000 - 9_000));
}
