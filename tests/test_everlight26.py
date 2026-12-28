"""The human games Everlight's Hog 2.6 copy learns from."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("torch")
pytest.importorskip("royalesim")
if "native_runner" in sys.modules or not (ROOT / "vendor" / "FirstLight_CR_delay").is_dir():
    pytest.skip("needs the FirstLight_CR_delay branch, alone in its process", allow_module_level=True)

HOG = ["hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log"]


@pytest.fixture(scope="module")
def frames():
    """A made-up game in a process of its own: two FirstLight branches cannot share one."""
    import subprocess
    code = """
import json, sys
from arena.everlight26 import demos, imitate
play = lambda tick, side, card, x, y, i: dict(kind="play_card", replay_tick_20hz=tick, source_index=i, side=side, card_key=card,
                                              coordinates=dict(native_world_units=dict(x=x, y=y)))
player = lambda: dict(players=[dict(deck=[dict(card_key=c, level=11) for c in %r])])
# "team" plays from the top: its Hog at the bridge must come out at the bottom player's bridge
events = [play(203, "team", "hog-rider", 3500, 17500, 0), play(260, "opponent", "cannon", 9500, 10500, 1),
          play(300, "team", "ice-spirit", 3500, 17500, 2)]
game = demos.read_game(dict(events=events, battle=dict(team=player(), opponent=player())), "team")
rows = list(demos.frames(game, seed=1))
acts = [(90 + 5 * i, int(f.action.target_cell[0, 0]), f.valid) for i, f in enumerate(rows) if int(f.action.gate[0]) == 1]
chunk = [rows[0]] * imitate.STEPS
batch, actions, valid, start = imitate.pickle.loads(imitate._piece([(True, chunk), (False, chunk)]))
print(json.dumps(dict(count=len(rows), acts=acts, first=game.plays[0], rows=batch.batch_size, start=start[:2].tolist())))
""" % HOG
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_the_hog_player_is_put_at_the_bottom(frames):
    assert frames["first"] == [203, 0, "HogRider", 14500, 14500]


def test_a_touch_is_learned_at_the_decision_before_it(frames):
    assert [(tick, valid) for tick, _cell, valid in frames["acts"]] == [(200, True), (300, True)]
    assert frames["acts"][0][1] == 14 * 18 + 14


def test_pieces_are_time_major_and_start_games_at_their_first_step(frames):
    assert frames["rows"] == 2 * 32
    assert frames["start"] == [[True, False], [False, False]]
