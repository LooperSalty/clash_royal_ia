"""Everlight in the live bot. Run in a process of its own: FirstLight's two branches
are the same Python package, and test_firstlight_live_strategy loads the other."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("torch")
if not (ROOT / "vendor" / "FirstLight_CR_delay" / "checkpoints" / "Everlight").is_dir():
    pytest.skip("Everlight missing", allow_module_level=True)

SCRIPT = """
import sys
sys.path[:0] = ["tests", "scripts"]
from test_firstlight_live_strategy import state
from firstlight_live_strategy import EverlightStrategy
strategy = EverlightStrategy(log=lambda line: None)
strategy.start_match(100.0)
strategy.played("cannon", (8, 9), 109.5)
assert "FirstLight_CR_delay" in sys.modules["native_runner"].__path__[0]
sent = []
act = strategy._policy.act
strategy._policy.act = lambda obs, memory: (sent.append(obs), act(obs, memory))[1]
assert "p_act=" in strategy.decide(state(), 110.0).reason
assert [p.expected_execution_tick - obs.tick for obs in sent for p in obs.pending_actions] == [10]
strategy.enemy_played("hog_rider", (3.4, 17.8), 110.5)
strategy.watch(state(), 111.0)
assert not sent[-1].pending_actions
assert sent[-1].players[1].revealed_cards == (26000021,)
"""


def test_everlight_knows_its_card_on_the_way_and_the_enemy_ones():
    done = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
