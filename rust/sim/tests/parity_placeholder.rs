use clash_sim::{Battle, ACTIONS, NUM_PLANES, NUM_SCALARS};

#[test]
fn shapes_match_sim_env_py() {
    assert_eq!((ACTIONS, NUM_PLANES, NUM_SCALARS), (2321, 8, 47));
    let (planes, scalars) = Battle::new(0).observation();
    assert_eq!((planes.len(), scalars.len()), (8 * 32 * 18, 47));
}

#[test]
#[ignore = "no combat logic yet: compare seed by seed with sim/env.py (see README)"]
fn same_seed_same_outcome_as_python() {
    unimplemented!("replay a recorded Python trace: seed, actions, rewards, observations");
}
