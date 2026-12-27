"""A simulator-trained policy driving the native runner, for any 8-card deck.

Two halves, each checked against the simulator the policy was trained in:

* the live bridge (`brain.rl_policy`) generalised from Hog 2.6 to the deck the
  checkpoint was trained on - same board, both routes, same observation and
  the same legal actions (Arrows reach the enemy half like any spell);
* `native_rl`, which builds that live observation from the native runner's
  BuildABot state (tiles, card names, tower bars) and turns the chosen action
  back into a card slot and a tile.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")):
    if path not in sys.path:
        sys.path.insert(0, path)

from brain.rl_policy import mask_from_live, observation_from_live  # noqa: E402
from sim.env import TILES                                         # noqa: E402

STARTER = ["knight", "archer", "minions", "arrows", "fireball", "giant", "musketeer",
           "minipekka"]


# ------------------------------------------------ the bridge, any 8-card deck

def test_arrows_reach_the_enemy_half_live():
    obs = SimpleNamespace(elixir=10, hand={"arrows": 0}, enemy_hp={"left": 1, "right": 1})
    mask = mask_from_live(obs, deck=STARTER)
    enemy_row_cell = 1 + 0 * TILES + 5 * 18 + 8            # grid (8, 5): their half
    assert mask[enemy_row_cell]


# ------------------------------------------------- native state -> observation


class _Lazy:
    """`native_rl`, imported on first use so the bridge tests above run alone."""

    def __getattr__(self, name):
        import native_rl as module
        return getattr(module, name)


native_rl = _Lazy()


def card(name):
    return SimpleNamespace(name=name)


def det(name, x, y):
    return SimpleNamespace(unit=SimpleNamespace(name=name),
                           position=SimpleNamespace(tile_x=x, tile_y=y))


def native_state(hand=("knight", "archers", "giant", "arrows"), nxt="fireball", elixir=7,
                 allies=(), enemies=(), towers=(1.0, 1.0, 1.0, 1.0), ready=(0, 1, 2, 3)):
    number = SimpleNamespace
    ally_l, ally_r, enemy_l, enemy_r = towers
    return SimpleNamespace(
        cards=[card(nxt), *[card(n) for n in hand]], ready=list(ready),
        allies=list(allies), enemies=list(enemies),
        numbers=SimpleNamespace(
            elixir=number(number=elixir),
            left_ally_princess_hp=number(number=ally_l),
            right_ally_princess_hp=number(number=ally_r),
            left_enemy_princess_hp=number(number=enemy_l),
            right_enemy_princess_hp=number(number=enemy_r)))


def test_hand_and_next_card_use_the_simulator_names():
    obs, _allies = native_rl.live_observation(native_state(), elapsed=30.0, multiplier=1.0,
                                              towers=native_rl.TowerMemory())
    assert obs.hand == {"knight": 0, "archer": 1, "giant": 2, "arrows": 3}
    assert obs.next_card == "fireball"


def test_greyed_cards_stay_in_the_hand_and_only_the_mask_drops_them():
    """The simulator always encodes all four cards; dropping the unaffordable
    ones changed 16 decisions in 154 states. Affordability is the mask's job."""
    obs, _ = native_rl.live_observation(native_state(elixir=3, ready=(0, 3)), elapsed=30.0,
                                        multiplier=1.0, towers=native_rl.TowerMemory())
    assert obs.hand == {"knight": 0, "archer": 1, "giant": 2, "arrows": 3}
    mask = mask_from_live(obs, deck=STARTER)
    giant = slice(1 + 2 * TILES, 1 + 3 * TILES)
    assert not mask[giant].any()                             # 5 elixir, we have 3


def test_units_land_on_the_grid_the_bridge_expects():
    state = native_state(allies=[det("giant", 8, 3)], enemies=[det("hog_rider", 14, 20)])
    obs, allies = native_rl.live_observation(state, elapsed=30.0, multiplier=1.0,
                                             towers=native_rl.TowerMemory())
    # A unit standing in a tile sits at its centre, as the simulator places it.
    assert [(c.x, c.y, n) for c, n in allies] == [(8.5, 28.5, "giant")]
    assert [(t.cell.x, t.cell.y, t.name) for t in obs.tracks] == [(14.5, 11.5, "hog_rider")]


def bars(enemy_left=1.0, ally_left=1.0):
    return {"ally_left": ally_left, "ally_right": 1.0, "enemy_left": enemy_left,
            "enemy_right": 1.0}


def test_a_tower_bar_misread_as_empty_does_not_destroy_the_tower():
    towers = native_rl.TowerMemory()
    towers.update(bars(ally_left=0.9))
    for _ in range(20):                                     # a bar never found again
        seen = towers.update(bars(ally_left=0.0, enemy_left=0.0))
    assert seen["enemy_left"] == 1.0


def test_one_low_reading_does_not_stick():
    """Minions flying over the bar read 0.1 for a frame: not a tower at 10%."""
    towers = native_rl.TowerMemory()
    towers.update(bars(enemy_left=0.1))
    for _ in range(3):
        seen = towers.update(bars(enemy_left=1.0))
    assert seen["enemy_left"] == 1.0


def test_a_tower_taken_from_a_third_in_one_burst_is_destroyed():
    towers = native_rl.TowerMemory()
    for value in (1.0, 0.6, 0.3, 0.3, 0.3, 0.3):
        towers.update(bars(enemy_left=value))
    for _ in range(native_rl.TowerMemory.CONFIRM_FRAMES):
        seen = towers.update(bars(enemy_left=0.0))
    assert seen["enemy_left"] == 0.0


def test_a_tower_worn_down_then_gone_is_destroyed():
    towers = native_rl.TowerMemory()
    for value in (1.0, 0.6, 0.6, 0.6, 0.3, 0.3, 0.3, 0.12, 0.12, 0.12):
        towers.update(bars(enemy_left=value))
    for _ in range(native_rl.TowerMemory.CONFIRM_FRAMES):
        seen = towers.update(bars(enemy_left=0.0))
    assert seen["enemy_left"] == 0.0


def test_troops_are_kept_to_tiles_buildabot_can_deploy_on():
    """The simulator's mask allows row-0 corners and a deeper pocket than the
    game; a tap there is refused and retried every 2 s."""
    troop = native_rl.troop_tiles(enemy_down=())
    assert not troop[31 - 0, 0]                              # tile (0, 0): a corner
    assert troop[31 - 0, 8]                                  # tile (8, 0): behind the King
    assert troop[31 - 14, 3] and not troop[31 - 20, 3]       # our half only
    pocket = native_rl.troop_tiles(enemy_down=("left",))
    assert pocket[31 - 20, 3] and not pocket[31 - 20, 14]


def test_a_troop_sent_to_the_river_row_lands_one_row_back():
    state = native_state()
    action = 1 + 0 * TILES + 16 * 18 + 8                     # knight, grid (8, 16) = tile y 15
    plan = native_rl.plan_from_action(action, state, confidence=0.5)
    assert plan.tile == (8, 14)
    spell = native_rl.plan_from_action(1 + 3 * TILES + 16 * 18 + 8, state, confidence=0.5)
    assert spell.tile == (8, 15)                             # arrows land anywhere


def test_the_elixir_multiplier_follows_the_simulator():
    assert native_rl.multiplier_at(100) == 1.0
    assert native_rl.multiplier_at(200) == 2.0
    assert native_rl.multiplier_at(250) == 3.0


def test_an_action_becomes_a_hand_slot_and_a_buildabot_tile():
    state = native_state()
    action = 1 + 2 * TILES + 20 * 18 + 3                    # slot 2 (giant), grid (3, 20)
    plan = native_rl.plan_from_action(action, state, confidence=0.8)
    assert (plan.card, plan.slot, plan.tile) == ("giant", 2, (3, 11))


def test_the_hand_keeps_the_simulator_order_when_the_game_refills_in_place():
    """The real game puts the next card in the played card's slot. Fed that
    order, the policy put 72% of its troops on tile (1, 13) in the simulator
    and lost 4 of 24 (0 of 24 in its own order) - the tic seen live."""
    order = native_rl.HandOrder()
    assert order.update(["knight", "archer", "giant", "arrows"]) == ["knight", "archer", "giant", "arrows"]
    assert order.update(["knight", "fireball", "giant", "arrows"]) == ["knight", "giant", "arrows", "fireball"]
    assert order.update(["minions", "fireball", "giant", "arrows"]) == ["giant", "arrows", "fireball", "minions"]
    order.reset()
    assert order.update(["giant", "knight", "arrows", "archer"]) == ["giant", "knight", "arrows", "archer"]


def test_live_observation_presents_the_hand_in_simulator_order():
    order = native_rl.HandOrder()
    towers = native_rl.TowerMemory()
    native_rl.live_observation(native_state(), 10.0, 1.0, towers, hand_order=order)
    refilled = native_state(hand=("knight", "fireball", "giant", "arrows"), nxt="archers")
    obs, _ = native_rl.live_observation(refilled, 14.0, 1.0, towers, hand_order=order)
    assert obs.hand == {"knight": 0, "giant": 1, "arrows": 2, "fireball": 3}


def test_an_action_on_a_simulator_slot_taps_that_card_in_the_game():
    state = native_state(hand=("knight", "fireball", "giant", "arrows"), nxt="archers")
    action = 1 + 3 * TILES + 20 * 18 + 3                    # simulator slot 3, grid (3, 20)
    plan = native_rl.plan_from_action(action, state, confidence=0.8,
                                      hand=["knight", "giant", "arrows", "fireball"])
    assert (plan.card, plan.slot, plan.tile) == ("fireball", 1, (3, 11))


def test_a_checkpoint_for_another_deck_is_refused():
    with pytest.raises(ValueError):
        native_rl.check_deck(["cannon", "fireball", "hog_rider", "ice_golem", "ice_spirit",
                              "musketeer", "skeletons", "the_log"],
                             ["knight", "archers", "minions", "arrows", "fireball", "giant",
                              "musketeer", "minipekka"])
    native_rl.check_deck(STARTER, ["knight", "archers", "minions", "arrows", "fireball",
                                   "giant", "musketeer", "minipekka"])


def test_the_barbarian_barrel_is_the_simulators_barb_log():
    native_rl.check_deck(["hog_rider", "musketeer", "cannon", "fireball", "barb_log",
                          "ice_golem", "ice_spirit", "skeletons"],
                         ["hog_rider", "musketeer", "cannon", "fireball", "barbarian_barrel",
                          "ice_golem", "ice_spirit", "skeletons"])
    assert native_rl.buildabot_name("barb_log") == "barbarian_barrel"


def test_a_policy_of_the_rust_simulator_reads_the_hand_by_the_games_slots():
    from native_rl import HandOrder, SlotOrder
    slots, oldest_first = SlotOrder(), HandOrder()
    for hand in (["cannon", "log", "archer", "giant"], ["cannon", "knight", "archer", "giant"]):
        in_slots, in_order = slots.update(hand), oldest_first.update(hand)
    assert in_slots == ["cannon", "knight", "archer", "giant"]
    assert in_order == ["cannon", "archer", "giant", "knight"]
    assert slots.update(["cannon", "", "archer", "giant"]) == ["cannon", "", "archer", "giant"]
