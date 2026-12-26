"""Scenery ghosts are kept out of the detector's training labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_real_dataset import is_decor  # noqa: E402


def test_scenery_is_dropped_but_real_units_stay():
    assert is_decor("royal-giant-evolution", (222, 21, 342, 134))   # enemy King Tower skin
    assert is_decor("lava-pup", (409, 44, 437, 79))                 # tower level badge
    assert not is_decor("royal-giant-evolution", (440, 230, 560, 330))
    assert not is_decor("lava-pup", (270, 400, 300, 430))
    assert not is_decor("musketeer", (335, 10, 391, 80))
