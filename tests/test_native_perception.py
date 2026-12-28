"""The native runner's board: detections -> tracks -> sides -> enemy elixir."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")):
    if path not in sys.path:
        sys.path.insert(0, path)

import enemy_elixir  # noqa: E402
from native_perception import ENEMY_MIN_HITS, Perception  # noqa: E402


@pytest.fixture(autouse=True)
def no_return_to_the_usual_elixir(monkeypatch):
    """These tests are about what is billed: refill only, no drift."""
    monkeypatch.setattr(enemy_elixir, "RETURN_SHARE", 0.0)


DECK = [SimpleNamespace(name=n, units=[SimpleNamespace(name=u)]) for n, u in (
    ("knight", "knight"), ("archers", "archer"), ("minions", "minion"), ("giant", "giant"),
    ("musketeer", "musketeer"), ("minipekka", "minipekka"), ("arrows", None), ("fireball", None))]
for card in DECK:
    card.units = [u for u in card.units if u.name]


def seen(name, x, y, side=0, side_conf=0.6, conf=0.8, box=None):
    # One box per unit, where it stands: one box with two names is one unit.
    box = box or (x * 60, y * 60, x * 60 + 50, y * 60 + 60)
    return SimpleNamespace(name=name, tile_x=x, tile_y=y, confidence=conf, side=side,
                           side_confidence=side_conf, box=box)


class FakeVision:
    def __init__(self):
        self.frames, self.error, self.last_spells = [], "", []

    def detect(self, frame):
        ours, theirs, spells = self.frames.pop(0)
        self.last_spells = spells
        return ours, theirs


def perception():
    vision = FakeVision()
    p = Perception(DECK, vision=vision, detector=None, upstream_units=None, log=lambda line: None)
    p.start_match(0.0)
    return p, vision


def battle_state():
    return SimpleNamespace(allies=[], enemies=[])


def watch(p, vision, state, frame, start, frames=4):
    """The same picture for `frames` frames 0.3 s apart: long enough to be billed."""
    vision.frames = [frame] * frames
    for i in range(frames):
        p.perceive(state, None, start + 0.3 * i)
    return p.enemy.value


def test_a_troop_of_ours_misread_as_enemy_stays_ours():
    p, vision = perception()
    p.played("musketeer", 1.0)
    vision.frames = [([seen("musketeer", 4, 5)], [], []),
                     ([], [seen("musketeer", 4, 6, side=1, side_conf=0.9)], [])]
    state = battle_state()
    p.perceive(state, None, 1.2)
    p.perceive(state, None, 1.4)
    assert [d.unit.name for d in state.allies] == ["musketeer"]
    assert state.enemies == []


def test_a_new_enemy_troop_is_charged_once_and_its_box_kept():
    p, vision = perception()
    vision.frames = [([], [seen("giant", 9, 26, side=1, box=(10, 20, 30, 40))], []),
                     ([], [seen("giant", 9, 25, side=1, box=(10, 20, 30, 40))], []),
                     ([], [seen("giant", 9, 24.5, side=1, box=(10, 20, 30, 40))], []),
                     ([], [seen("giant", 9, 24, side=1, box=(10, 20, 30, 40))], [])]
    state = battle_state()
    for now in (20.0, 20.3, 20.6):                       # shown and billed once it has lasted
        p.perceive(state, None, now)
    billed = p.enemy.value
    assert billed == 5.0                                 # 10 - Giant
    p.perceive(state, None, 20.9)
    assert p.enemy.value > billed                        # same Giant: regenerating, not charged
    assert state.enemies[0].position.bbox == (10, 20, 30, 40)


def test_an_enemy_lost_then_seen_again_is_not_charged_twice():
    p, vision = perception()
    vision.frames = [([], [seen("giant", 9, 18, side=1)], []),
                     ([], [], []), ([], [], []),
                     ([], [seen("giant", 9, 15, side=1)], [])]
    state = battle_state()
    for now in (20.0, 20.4, 21.0, 22.0):        # hidden behind the bridge 1.6 s
        p.perceive(state, None, now)
    assert p.enemy.value > 5.0                  # 10 - one Giant, then regenerating


def test_our_spell_is_not_charged_to_them_but_theirs_is():
    p, vision = perception()
    p.played("fireball", 30.0)
    vision.frames = [([], [], [("fireball", 9, 24, 0.8, (1, 2, 3, 4))]),
                     ([], [], [("zap", 8, 8, 0.8, (1, 2, 3, 4))]),
                     ([], [], [("zap", 8, 8, 0.8, (1, 2, 3, 4))])]
    state = battle_state()
    p.perceive(state, None, 30.5)
    assert p.enemy.value == 10.0
    p.perceive(state, None, 31.0)
    p.perceive(state, None, 31.1)
    assert p.enemy.value == 8.0                          # their Zap: -2


def test_tower_troops_are_on_neither_side():
    p, vision = perception()
    vision.frames = [([], [seen("dagger_duchess_tower", 9, 5, side=1)], [])]
    state = battle_state()
    p.perceive(state, None, 1.0)
    assert state.allies == [] and state.enemies == []


def test_units_spawned_by_an_enemy_troop_are_not_new_cards():
    """A Witch's skeletons, a Golem's golemites, an Elixir Golem's halves:
    billed as new cards they drained the estimate to 0 all match."""
    p, vision = perception()
    witch = seen("witch", 9, 22, side=1)
    state = battle_state()
    after_witch = watch(p, vision, state, ([], [witch], []), 50.0)
    assert after_witch < 6.0                            # 10 - 5 (Witch)
    both = ([], [witch, seen("skeleton", 8, 22, side=1), seen("skeleton", 10, 22, side=1)], [])
    assert watch(p, vision, state, both, 51.2) >= after_witch      # skeletons: free


def test_a_dying_golem_does_not_bill_its_golemites():
    p, vision = perception()
    state = battle_state()
    after_golem = watch(p, vision, state, ([], [seen("golem", 4, 20, side=1)], []), 51.0)
    assert 2.0 <= after_golem < 3.0                     # 10 - 8 (Golem)
    golemites = ([], [seen("golemite", 3.5, 19, side=1), seen("golemite", 4.5, 19, side=1)], [])
    assert watch(p, vision, state, golemites, 52.2) >= after_golem     # free


def test_goblins_out_of_a_goblin_barrel_are_not_billed_again():
    p, vision = perception()
    state = battle_state()
    barrel = ([], [], [("goblin_barrel", 3, 6, 0.8, (1, 2, 3, 4))])
    after_barrel = watch(p, vision, state, barrel, 40.0, frames=2)
    assert after_barrel == 7.0                          # 10 - 3
    goblins = ([], [seen("goblin", 3, 13, side=1), seen("goblin", 4, 13, side=1)], [])
    assert watch(p, vision, state, goblins, 41.0) >= after_barrel


def test_a_card_deployed_on_its_own_is_still_billed():
    p, vision = perception()
    pair = ([], [seen("skeleton", 9, 25, side=1), seen("skeleton", 8, 25, side=1)], [])
    assert 9.0 <= watch(p, vision, battle_state(), pair, 40.0) < 10.0      # Skeletons: 1


def test_troops_deployed_next_to_a_tank_are_still_billed():
    p, vision = perception()
    giant = seen("giant", 9, 25, side=1)
    state = battle_state()
    after_giant = watch(p, vision, state, ([], [giant], []), 50.0)
    push = ([], [giant, *(seen("barbarian", x, 26, side=1) for x in (7, 8, 10))], [])
    assert watch(p, vision, state, push, 51.2) < after_giant - 3        # Barbarians: 5, not free


def test_a_deployed_elixir_golem_is_billed():
    p, vision = perception()
    golem = ([], [seen("elixir_golem", 9, 25, side=1)], [])
    assert 7.0 <= watch(p, vision, battle_state(), golem, 50.0) < 8.0      # 10 - 3


def bills(p, vision, *frames, start=50.0):
    """Cards billed over `frames`, 0.2 s apart."""
    state, cards = battle_state(), []
    vision.frames = list(frames)
    for i in range(len(frames)):
        p.perceive(state, None, start + 0.2 * i)
        cards += [name for name, _tile in p.enemy_plays]
    return cards


def test_a_name_given_for_a_frame_or_never_surely_is_no_card():
    p, vision = perception()
    knight = seen("knight", 9, 25, side=1)
    flash = seen("mega_knight", 4, 25, side=1, conf=0.9)
    faint_one = seen("wizard", 14, 25, side=1, conf=0.3)
    frames = [([], [knight, faint_one] + [flash] * (i == 2), []) for i in range(8)]
    assert bills(p, vision, *frames) == ["knight"]


def test_an_enemy_read_under_another_name_is_not_a_second_card():
    p, vision = perception()
    frames = ([([], [seen("wizard", 9, 25, side=1)], [])] * 6
              + [([], [seen("executioner", 9, 24.5, side=1)], [])] * 6)
    assert bills(p, vision, *frames) == ["wizard"]


def test_a_card_put_down_beside_an_enemy_still_in_sight_is_billed():
    p, vision = perception()
    wizard, knight = seen("wizard", 9, 25, side=1), seen("knight", 10, 25, side=1)
    frames = [([], [wizard], [])] * 6 + [([], [wizard, knight], [])] * 6
    assert bills(p, vision, *frames) == ["wizard", "knight"]


def test_how_many_came_together_says_which_card():
    p, vision = perception()
    army = [seen("skeleton", 5 + i % 5, 22 + 2 * (i // 5), side=1) for i in range(12)]
    assert bills(p, vision, *[([], army, [])] * 6) == ["skeleton_army"]
    p, vision = perception()
    assert bills(p, vision, *[([], [seen("skeleton", 9, 25, side=1)], [])] * 6) == []      # a stray


def upstream(name, x, y):
    return SimpleNamespace(unit=SimpleNamespace(name=name),
                           position=SimpleNamespace(tile_x=x, tile_y=y, conf=0.8,
                                                    bbox=(x * 20, y * 20, x * 20 + 18, y * 20 + 20)))

def faint(name, x, y):
    """An upstream detection the detector is unsure of (a ghost's usual 20-30%)."""
    det = upstream(name, x, y)
    det.position.conf = 0.3
    return det



def test_detections_in_the_scenery_outside_the_arena_are_dropped():
    """BuildABot's model reads the side decorations as a Knight at column -2
    or 19 now and then; the arena is columns 0-17."""
    p = Perception(DECK, vision=None, detector=None, upstream_units=None, log=lambda line: None)
    p.start_match(0.0)
    for frame in range(ENEMY_MIN_HITS):
        state = SimpleNamespace(allies=[upstream("knight", 19, 5), upstream("archer", 13, 8)],
                                enemies=[upstream("knight", -2, 13), upstream("bomber", 14, 16)])
        p.perceive(state, None, 1.0 + 0.1 * frame)
    assert [d.unit.name for d in state.allies] == ["archer"]
    assert [d.unit.name for d in state.enemies] == ["bomber"]


def test_a_shadow_of_our_unit_is_neither_ally_nor_enemy():
    p = Perception(DECK, vision=None, detector=None, upstream_units=None, log=lambda line: None)
    p.start_match(0.0)
    p.played("knight", 0.5, (7, 3))
    state = SimpleNamespace(allies=[upstream("knight", 7, 4)], enemies=[upstream("pekka", 8, 6)])
    p.perceive(state, None, 1.0)
    assert [d.unit.name for d in state.allies] == ["knight"]
    assert state.enemies == []


def test_a_unit_not_in_our_deck_behind_our_king_tower_is_scenery():
    """Live, a Lava Pup sat at (9,0) - our King Tower's back row - all match."""
    p = Perception(DECK, vision=None, detector=None, upstream_units=None, log=lambda line: None)
    p.start_match(0.0)
    for frame in range(ENEMY_MIN_HITS):
        state = SimpleNamespace(allies=[upstream("knight", 8, 0)],
                                enemies=[upstream("lava_pup", 9, 0), upstream("bomber", 14, 16)])
        p.perceive(state, None, 1.0 + 0.1 * frame)
    assert [d.unit.name for d in state.allies] == ["knight"]
    assert [d.unit.name for d in state.enemies] == ["bomber"]


def test_a_one_frame_enemy_is_not_shown_to_the_strategies():
    """Live 2026-11-05: a "giant" flashed where our Archers had just landed and
    the Inferno Tower went on it; the real Giant crossed a few seconds later."""
    p = Perception(DECK, vision=None, detector=None, upstream_units=None, log=lambda line: None)
    p.start_match(0.0)
    state = SimpleNamespace(allies=[], enemies=[faint("bomber", 14, 16)])
    p.perceive(state, None, 1.0)
    assert state.enemies == []


def test_an_enemy_first_seen_deep_in_our_half_needs_longer():
    p = Perception(DECK, vision=None, detector=None, upstream_units=None, log=lambda line: None)
    p.start_match(0.0)
    for frame in range(ENEMY_MIN_HITS):
        state = SimpleNamespace(allies=[], enemies=[faint("bomber", 4, 7)])
        p.perceive(state, None, 1.0 + 0.1 * frame)
    assert state.enemies == []
    for frame in range(ENEMY_MIN_HITS, 10):
        state = SimpleNamespace(allies=[], enemies=[faint("bomber", 4, 7)])
        p.perceive(state, None, 1.0 + 0.1 * frame)
    assert [d.unit.name for d in state.enemies] == ["bomber"]


def test_the_enemy_frame_threshold_can_be_lowered_for_an_a_b():
    p = Perception(DECK, vision=None, detector=None, upstream_units=None, log=lambda line: None,
                   enemy_min_hits=1, deep_born_min_hits=1)
    p.start_match(0.0)
    state = SimpleNamespace(allies=[], enemies=[upstream("bomber", 4, 7)])
    p.perceive(state, None, 1.0)
    assert [d.unit.name for d in state.enemies] == ["bomber"]


def test_a_sure_enemy_is_shown_at_once_and_a_faint_one_must_last():
    p = Perception(DECK, vision=None, detector=None, upstream_units=None, log=lambda line: None)
    p.start_match(0.0)
    from types import SimpleNamespace as NS
    sure = NS(unit=NS(name="bomber"), position=NS(tile_x=14, tile_y=16, conf=0.9, bbox=(1, 1, 30, 30)))
    state = SimpleNamespace(allies=[], enemies=[sure])
    p.perceive(state, None, 1.0)
    assert [d.unit.name for d in state.enemies] == ["bomber"]


def test_a_spell_that_stays_on_the_field_is_billed_once():
    p, vision = perception()
    poison = ([], [], [("poison", 8, 8, 0.8, (1, 2, 3, 4))])
    assert bills(p, vision, *[poison] * 60) == ["poison"]          # 12 s in sight


def test_a_flash_does_not_make_a_pack():
    p, vision = perception()
    stray, flash = seen("goblin", 9, 25, side=1), seen("goblin", 3, 25, side=1)
    frames = [([], [stray] + [flash] * (i == 1), []) for i in range(6)]
    assert bills(p, vision, *frames) == []


# --- the red plate every enemy wears (2026-12-27) ------------------------------

def shown(plate, conf, frames=6):
    """What the strategies see of an enemy read `frames` times with(out) a plate."""
    p, vision = perception()
    unit = seen("valkyrie", 3, 17, side=1, conf=conf)
    unit.plate = plate
    vision.frames = [([], [unit], [])] * frames
    state = battle_state()
    for i in range(frames):
        p.perceive(state, None, 1.0 + 0.1 * i)
    return [d.unit.name for d in state.enemies]


def test_a_faint_enemy_without_a_plate_is_a_splash_or_a_shadow():
    assert shown(plate=False, conf=0.4) == []
    assert shown(plate=False, conf=0.6) == ["valkyrie"]     # its plate is hidden
    assert shown(plate=True, conf=0.4) == ["valkyrie"]
    assert shown(plate=None, conf=0.4) == ["valkyrie"]      # BuildABot's model reads no plates


def test_a_unit_guessed_under_a_plate_has_to_last():
    from brain.vision import PLATE_CONF
    assert shown(plate=True, conf=PLATE_CONF, frames=1) == []
    assert shown(plate=True, conf=PLATE_CONF, frames=ENEMY_MIN_HITS) == ["valkyrie"]


def test_an_enemy_that_never_moves_nor_wears_a_plate_is_scenery():
    """A snow pile was an enemy Ice Spirit in 82% of a match's decisions (live 2026-12-27)."""
    p, vision = perception()
    state = battle_state()
    pile = seen("ice_spirit", 9.6, 22.1, side=1, conf=0.93)
    pile.plate = False
    watch(p, vision, state, ([], [pile], []), 1.0, frames=10)
    assert [d.unit.name for d in state.enemies] == ["ice_spirit"]       # it could still be one
    watch(p, vision, state, ([], [pile], []), 4.0, frames=30)
    assert state.enemies == []
    # Read again under another name, the spot stays scenery...
    pile.name = "minion"
    watch(p, vision, state, ([], [pile], []), 60.0)
    assert state.enemies == []
    # ...but an enemy with its plate walking over it is one.
    walker = seen("knight", 9.6, 22.1, side=1)
    walker.plate = True
    watch(p, vision, state, ([], [walker], []), 70.0)
    assert [d.unit.name for d in state.enemies] == ["knight"]


def test_a_still_enemy_with_a_plate_or_a_building_is_no_scenery():
    p, vision = perception()
    state = battle_state()
    shooter, tower = seen("wizard", 4, 20, side=1), seen("cannon", 9, 20, side=1)
    shooter.plate, tower.plate = True, False
    watch(p, vision, state, ([], [shooter, tower], []), 1.0, frames=60)
    assert {d.unit.name for d in state.enemies} == {"wizard", "cannon"}


def test_evolved_skeletons_multiplying_are_not_new_cards():
    """The evolution makes one more skeleton each time one hits: only the first three were paid."""
    p, vision = perception()
    state = battle_state()
    pack = [seen("skeleton", x, 18, side=1) for x in (3.0, 4.0, 5.0)]
    watch(p, vision, state, ([], pack, []), 1.0, frames=36)          # long enough to play the card again
    more = pack + [seen("skeleton", 3.5, 19, side=1), seen("skeleton", 4.5, 19, side=1)]
    vision.frames = [([], more, [])] * 4
    billed = []
    for i in range(4):
        p.perceive(state, None, 11.8 + 0.3 * i)
        billed += p.enemy_plays
    assert billed == []
