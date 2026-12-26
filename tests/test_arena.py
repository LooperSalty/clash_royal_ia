"""The offline arena: decoded packets match the engine, and a whole duel runs."""
import pytest

pytest.importorskip("torch")
try:
    from arena.engine import HOG, HOG_EVO, HOG_HERO, WAIT, Engine, Match
except RuntimeError as missing:
    pytest.skip(str(missing), allow_module_level=True)


def _match():
    engine = Engine()
    deck = engine.deck(HOG, HOG_EVO, HOG_HERO)
    return engine, Match(engine, deck, deck, seed=3)


def test_opening_view():
    engine, match = _match()
    view = engine.view(match.packet(0)[0])
    assert set(view.hand) < set(HOG) and view.next_card in HOG and view.next_card not in view.hand
    assert all(share == 1.0 for _hp, share in view.towers.values()) and not view.units
    match.close()


def test_a_played_card_lands_where_asked_and_each_seat_sees_it_from_its_side():
    engine, match = _match()
    for _ in range(40):
        match.step()
    view = engine.view(match.packet(0)[0])
    slot = next(i for i, card in enumerate(view.hand) if card not in ("Fireball", "Log"))
    x, y = 4, 9
    assert view.tiles[slot, y, x]
    assert match.play(0, (slot + 1, y * 18 + x), view)
    for _ in range(6):
        match.step()
    mine = [u for u in engine.view(match.packet(0)[0]).units if u.card == view.hand[slot]]
    theirs = [u for u in engine.view(match.packet(1)[0]).units if u.card == view.hand[slot]]
    assert mine and all(u.mine and abs(u.x - 4.5) < 2 and abs(u.y - 9.5) < 2.5 for u in mine)
    assert theirs and all(not u.mine and abs(u.x - 13.5) < 2 and abs(u.y - 22.5) < 2.5 for u in theirs)
    match.close()


def test_nobody_plays_is_a_draw():
    _engine, match = _match()
    while not match.over():
        assert match.play(0, WAIT)
        match.step(20)
    assert match.result() == (0, 0.0)
    match.close()
