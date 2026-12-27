from sim.deck_builder import playable_public_cards


def test_the_public_pool_has_the_2026_cards_but_no_party_mode():
    pool = playable_public_cards()
    assert {"mirror", "ronin", "hog_rider", "log"} <= set(pool)
    assert "goblin_party_rocket" not in pool
    assert len(pool) > 110
