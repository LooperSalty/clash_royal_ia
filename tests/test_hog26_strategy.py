"""Hog 2.6 with the Barbarian Barrel (the user's second account, 2026-11-08),
played by the upstream 2.6 brain (scripts/brain/policy.py) on our perception.

The brain's grid counts y from the enemy King (31 at our back row); the
runner's BuildABot tiles count it from our back row. The brain was written
for The Log; the Barbarian Barrel takes its place.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

from brain import arena  # noqa: E402
from brain.policy import Candidate  # noqa: E402
from hog26_strategy import Hog26Strategy, brain_tile  # noqa: E402

COSTS = {"hog_rider": 4, "musketeer": 4, "cannon": 3, "fireball": 4, "barbarian_barrel": 2,
         "ice_golem": 2, "ice_spirit": 1, "skeletons": 1}


def card(name):
    return SimpleNamespace(name=name, cost=COSTS[name])


def unit(name, x, y):
    return SimpleNamespace(unit=SimpleNamespace(name=name, transport="ground", target="ground"),
                           position=SimpleNamespace(tile_x=x, tile_y=y, conf=0.9))


def state(hand, elixir, enemies=(), allies=(), towers=1.0):
    number = SimpleNamespace
    return SimpleNamespace(
        cards=[card("skeletons"), *[card(n) for n in hand]],
        ready=list(range(len(hand))),
        allies=list(allies), enemies=list(enemies),
        numbers=SimpleNamespace(elixir=number(number=elixir),
                                left_enemy_princess_hp=number(number=towers),
                                right_enemy_princess_hp=number(number=towers),
                                left_ally_princess_hp=number(number=1.0),
                                right_ally_princess_hp=number(number=1.0)))


class FakeBrain:
    """Records what the brain is shown and answers with a fixed candidate."""

    def __init__(self, answer=None):
        self.answer = answer
        self.seen_hands, self.confirmed, self.resets = [], [], 0
        self.last_obs = None

    def reset(self):
        self.resets += 1

    def observe(self, view, elapsed, now=None, frame=None):
        self.seen_hands.append([c.name for c in view.cards])

    def decide(self, view, elapsed, now=None, frame=None):
        self.observe(view, elapsed, now, frame)
        self.elapsed = elapsed
        return self.answer

    def confirm(self, candidate, now=None):
        self.confirmed.append(candidate.card)


def test_brain_cells_map_back_onto_the_runners_tiles():
    for tile_x, tile_y in [(0, 0), (3, 14), (14, 14), (8, 7), (17, 31)]:
        cell = arena.to_grid(tile_x, tile_y)
        assert brain_tile(cell.x, cell.y) == (tile_x, tile_y)


def test_the_brain_sees_the_barbarian_barrel_as_its_log():
    brain = FakeBrain()
    Hog26Strategy(brain=brain).decide(state(["hog_rider", "barbarian_barrel", "cannon", "ice_golem"], 5), 1.0)
    assert brain.seen_hands[-1] == ["skeletons", "hog_rider", "the_log", "cannon", "ice_golem"]


def test_a_log_from_the_brain_is_played_as_the_barrel_on_our_tile():
    brain = FakeBrain(Candidate("the_log", 1, 5, 20, "defend_log_x3", "defend_swarm"))
    plan = Hog26Strategy(brain=brain).decide(
        state(["hog_rider", "barbarian_barrel", "cannon", "ice_golem"], 5), 1.0)
    assert (plan.card, plan.slot, plan.tile) == ("barbarian_barrel", 1, (5, 11))
    assert plan.phase == "défense"


def test_nothing_from_the_brain_banks_elixir():
    plan = Hog26Strategy(brain=FakeBrain(None)).decide(
        state(["hog_rider", "barbarian_barrel", "cannon", "ice_golem"], 3), 1.0)
    assert plan.card is None and "3/10" in plan.reason


def test_only_the_card_really_played_is_confirmed_to_the_brain():
    brain = FakeBrain(Candidate("hog_rider", 0, 3, 16, "hog_bridge", "attack_hog"))
    strategy = Hog26Strategy(brain=brain)
    strategy.decide(state(["hog_rider", "barbarian_barrel", "cannon", "ice_golem"], 6), 1.0)
    strategy.played("cannon", (8, 9), 1.5)          # not what the brain asked for
    assert brain.confirmed == []
    strategy.decide(state(["hog_rider", "barbarian_barrel", "cannon", "ice_golem"], 6), 2.0)
    strategy.played("hog_rider", (3, 15), 2.5)
    assert brain.confirmed == ["hog_rider"]


def test_the_match_clock_and_memory_restart_with_each_match():
    brain = FakeBrain()
    strategy = Hog26Strategy(brain=brain)
    strategy.start_match(100.0)
    strategy.decide(state(["hog_rider", "barbarian_barrel", "cannon", "ice_golem"], 5), 130.0)
    assert brain.elapsed == 30.0 and brain.resets == 1


def test_the_brain_keeps_watching_while_the_runner_waits_between_plays():
    brain = FakeBrain()
    strategy = Hog26Strategy(brain=brain)
    strategy.start_match(0.0)
    strategy.watch(state(["hog_rider", "barbarian_barrel", "cannon", "ice_golem"], 5), 1.0)
    assert len(brain.seen_hands) == 1


def test_the_real_brain_answers_a_ground_swarm_at_our_tower_with_the_barrel():
    goblins = [unit("goblin", x, y) for x, y in [(3, 9), (4, 9), (3, 10), (4, 10)]]
    strategy = Hog26Strategy()
    strategy.start_match(0.0)
    hand = ["barbarian_barrel", "hog_rider", "cannon", "musketeer"]
    plan = None
    for step in range(5):     # the brain smooths the hand over a few frames
        plan = strategy.decide(state(hand, 6, enemies=goblins), 20.0 + 0.1 * step)
    assert plan.card is not None, plan.reason
    assert plan.tile[1] <= 15, "a defence stays in our half"


# --- user, 2026-11-08: the Cannon goes in the middle on the attacker's side,
# or one tile further to drag it to the other side ----------------------------


def ally_towers(left, right):
    number = SimpleNamespace
    return {"left_ally_princess_hp": number(number=left), "right_ally_princess_hp": number(number=right)}


def cannon_plan(hog_x, left=1.0, right=1.0):
    strategy = Hog26Strategy()
    strategy.start_match(0.0)
    hand = ["cannon", "skeletons", "fireball", "musketeer"]
    plan = None
    for step in range(5):
        s = state(hand, 6, enemies=[unit("hog_rider", hog_x, 12 - 0.5 * step)])
        s.numbers = SimpleNamespace(**{**vars(s.numbers), **ally_towers(left, right)})
        plan = strategy.decide(s, 30.0 + 0.2 * step)
        if plan.card == "cannon":
            return plan
    return plan


def test_the_cannon_goes_in_the_middle_on_the_side_of_a_hog_on_the_left():
    plan = cannon_plan(hog_x=3)
    assert plan.card == "cannon", plan.reason
    assert plan.tile[0] == 8


def test_the_cannon_goes_in_the_middle_on_the_side_of_a_hog_on_the_right():
    plan = cannon_plan(hog_x=14)
    assert plan.card == "cannon", plan.reason
    assert plan.tile[0] == 9


def test_a_weak_tower_has_the_cannon_one_tile_further_to_drag_the_hog_across():
    plan = cannon_plan(hog_x=3, left=0.3, right=1.0)
    assert plan.card == "cannon", plan.reason
    assert plan.tile[0] == 9


def test_the_barrel_is_kept_for_groups():
    strategy = Hog26Strategy()
    assert strategy.brain.cfg("log_min_units") >= 2


def test_the_fireball_is_never_thrown_at_a_tower_just_to_cycle():
    strategy = Hog26Strategy()
    assert "fireball" in strategy.brain.cfg("cycle_unblock_exclude")
