"""Live state -> RoyaleFish model. Runs in the bench venv only (royalesim + torch)."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("royalesim")
pytest.importorskip("torch")

from scripts.brain import royalefish_adapter as A  # noqa: E402

DECK = ["cannon", "bats", "ice_wizard", "knight", "minion_giant", "barbarian_barrel", "lightning", "skeletons"]
VOCAB = ["Cannon", "Bats", "IceWizard", "Knight", "MinionGiant", "BarbLog", "Lightning", "Skeletons"]
TOWERS = {"left_ally": 3052, "right_ally": 3052, "left_enemy": 1000, "right_enemy": 0}


def unit(name, x, y, transport="ground", **extra):
    return NS(unit=NS(name=name, transport=transport), position=NS(tile_x=x, tile_y=y, conf=0.9), **extra)


def observe(**changes):
    state = dict(allies=[unit("barbarian", 3, 10), unit("bat", 4, 9, "air")],
                 enemies=[unit("hog_rider", 3, 17, hp_left=0.5), unit("nobody", 1, 1)],
                 our_elixir=4.0, elapsed_s=130.0, overtime=False, tower_hp=TOWERS,
                 hand=["knight", "lightning", "blank", "cannon"], next_card="bats",
                 history=[(100, 0, "knight", 0, 5, 8), (200, 1, "hog_rider", 0, 3, 20)],
                 deck_names=DECK, forms=[0] * 8)
    return A.build_v4_obs(**{**state, **changes})


def test_deck_names():
    assert [A.map_name(n) for n in DECK] == VOCAB
    assert A.map_name("not_a_card") is None


def test_every_mapped_name_is_in_the_vocabulary():
    assert [n for n in A.NAME_MAP if A.map_name(n) is None] == []


def test_shapes_and_values():
    obs = observe()
    # 5 standing towers (enemy right is down) + 4 units
    assert obs["E"].shape == (1, 9, 20) and obs["N"].tolist() == [9]
    assert obs["G"].shape == (1, 25) and obs["H"].shape == (1, 8, 3)
    assert obs["M"].shape == (1, 2, 7) and obs["R"].shape == (1,)
    assert obs["A"].tolist() == [[True, False, False, True]]     # lightning costs 6, blank slot
    assert obs["S"].tolist() == [[False, True, False, False]]
    assert obs["X"].tolist() == [False]
    assert A.P.VID["BarbLog"] in obs["E"][0, :, 0]


def test_empty_board_and_history():
    obs = observe(allies=[], enemies=[], history=[], tower_hp={})
    assert obs["E"].shape == (1, 6, 20) and obs["M"].shape == (1, 1, 7)


def test_unknown_deck_card_is_refused():
    with pytest.raises(ValueError):
        observe(deck_names=["nope"] + DECK[1:])


def test_act():
    checkpoint = A.ROOT / "vendor" / "RoyaleFish" / "models" / "H-minion-giant-28-lightning-v3634.pt"
    if not checkpoint.exists():
        pytest.skip("checkpoint not downloaded")
    model = A.load_model(str(checkpoint))
    obs = observe(our_elixir=10.0)
    for _ in range(20):
        slot, cell = A.act(model, obs)
        assert slot in (-1, 0, 1, 3) and 0 <= cell < 576
