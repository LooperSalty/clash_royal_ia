"""The live strategy: what the bot sees goes in, a legal play comes out."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]
pytest.importorskip("torch")
pytest.importorskip("clashroyalebuildabot")
if not (ROOT / "vendor" / "kata_kit").is_dir():
    pytest.skip("CR-Kata kit missing", allow_module_level=True)
if not (ROOT / "tmp" / "engine_build" / "build" / "libcrsim_v2.dll").is_file():
    pytest.skip("run arena/live/native/build.py", allow_module_level=True)

from apex_live_strategy import DECK, ApexLiveStrategy  # noqa: E402
from arena.live.rebuild import Board, Piece, Seen, load_engine  # noqa: E402


def unit(name, x, y, life=1.0):
    return NS(unit=NS(name=name), position=NS(tile_x=x, tile_y=y, conf=0.9), hp_left=life)


def state(elixir=8, enemies=()):
    full = NS(number=1.0)
    hand = ("ice_spirit", "hog_rider", "musketeer", "cannon", "ice_golem")
    return NS(cards=[NS(name=n) for n in hand], ready=[0, 1, 2, 3], allies=[unit("cannon", 8, 9)], enemies=list(enemies),
              numbers=NS(elixir=NS(number=elixir), left_enemy_princess_hp=full, right_enemy_princess_hp=full,
                         left_ally_princess_hp=NS(number=0.5), right_ally_princess_hp=full))


@pytest.fixture(scope="module")
def strategy():
    return ApexLiveStrategy(list(DECK), device="cpu", log=lambda line: None)


def test_what_is_seen_reaches_the_model(strategy):
    strategy.start_match(0.0)
    strategy.enemy_played("royal_hogs", (3, 20), 9.0)
    for now in (9.8, 9.9, 10.0):                     # a tower's fall counts once read three times
        view = strategy.screen(state(enemies=[unit("royal_hog", 3, 15, 0.4), unit("rune_giant", 9, 20)]), now)
    assert view.tick == 200 and 8 <= view.elixir < 8.2 and view.hand[0] == "HogRider" and view.next_card == "IceSpirits"
    assert view.towers["mine", "left"] == 0.5
    cannon, hog, giant = view.pieces
    assert cannon.mine and not hog.mine and hog.life == 0.4 and (hog.x, hog.y) == (3.5, 15.5)
    assert giant.card == strategy.names.library["GiantBuffer"]["id"]


def test_the_elixir_between_two_numbers_follows_the_clock(strategy):
    strategy.start_match(0.0)
    read = strategy._own_elixir
    assert read(5, 10.0) == 5 and read(5, 11.4) == pytest.approx(5.5)
    strategy.played("ice_golem", (8, 8), 11.4)
    assert read(0, 11.5) == pytest.approx(3 + 1.5 / 2.8)          # paid: the part gained stays
    assert read(4, 12.8) == 4


def test_a_card_in_flight_is_known_and_unpaid(strategy):
    strategy.start_match(0.0)
    strategy._chosen = 0
    strategy.played("hog_rider", (3, 14), 20.0)
    view = strategy.screen(state(4), 20.4)
    words, _ = strategy.board.packet(view)
    assert words[185] == 1 and strategy.board.engine.view(words).hand[0] == "HogRider"
    assert strategy.board.packet(strategy.screen(state(4), 21.2))[0][185] == 0


def test_it_answers_a_push_with_a_card_of_the_hand(strategy):
    strategy.start_match(0.0)
    plans = [strategy.decide(state(10, [unit("hog_rider", 3, 14), unit("knight", 4, 15)]), 20.0 + 0.3 * i) for i in range(12)]
    played = [p for p in plans if p.card]
    assert played, "a Hog Rider at the bridge and ten elixir: something must be played"
    for plan in played:
        assert plan.card == state().cards[plan.slot + 1].name
        assert 0 <= plan.tile[0] < 18 and 0 <= plan.tile[1] < 32


def test_a_misread_tower_never_stops_the_match():
    """Even crowns or not, the match on screen goes on: so must the engine's."""
    board = Board(load_engine(), list(DECK.values()))
    towers = {(side, k): 1.0 for side in ("mine", "enemy") for k in ("left", "right", "king")}
    hog = Piece(0x197, False, 4.0, 18.0)
    try:
        for tick, down in ((2000, ()), (2010, [("enemy", "left")]), (3700, [("enemy", "left")]), (6100, [("enemy", "left")])):
            seen = Seen(tick, 8, ("HogRider", "Musketeer", "Cannon", "Fireball"), "BarbLog", {**towers, **dict.fromkeys(down, 0.0)}, (hog,))
            words, effects = board.packet(seen)
            view = board.engine.view(words)
            assert all(view.playable) and effects.any() and any(u.kind == "troop" for u in view.units), tick
    finally:
        board.close()


def test_only_hog_26():
    with pytest.raises(ValueError, match="Hog 2.6"):
        ApexLiveStrategy(["knight"] * 8)
