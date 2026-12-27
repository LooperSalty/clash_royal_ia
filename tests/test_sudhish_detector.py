"""The external sudhish v10 detector, read in our class names."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")):
    if path not in sys.path:
        sys.path.insert(0, path)

from brain import vision  # noqa: E402
from brain.sudhish_classes import (NOT_YET_OURS, SUDHISH_TO_OURS,  # noqa: E402
                                   SUDHISH_WEIGHTS)

FRAME = ROOT / "tmp" / "live" / "cr_screen.png"


def test_opt_in_only(monkeypatch):
    monkeypatch.delenv("HASTYCR_DETECTOR", raising=False)
    assert vision.resolve_weights() != SUDHISH_WEIGHTS
    monkeypatch.setenv("HASTYCR_DETECTOR", "sudhish")
    if not SUDHISH_WEIGHTS.exists():
        pytest.skip("sudhish weights not on disk")
    assert vision.resolve_weights() == SUDHISH_WEIGHTS


def test_every_class_translates_to_a_known_name(monkeypatch):
    if not SUDHISH_WEIGHTS.exists() or not FRAME.exists():
        pytest.skip("sudhish weights or test frame not on disk")
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("the detector runs on the GPU")
    pytest.importorskip("ultralytics")
    from PIL import Image
    from ultralytics import YOLO

    raw = set(YOLO(str(SUDHISH_WEIGHTS)).names.values())
    assert raw == set(SUDHISH_TO_OURS)

    monkeypatch.setenv("HASTYCR_DETECTOR", "sudhish")
    eye = vision.YoloVision(confidence=0.25)
    assert eye.ready, eye.error

    # Every translated name is a unit, a spell, scenery, or listed as unknown.
    for theirs, ours in SUDHISH_TO_OURS.items():
        if ours is None or theirs in NOT_YET_OURS:
            continue
        key = vision._key(ours)
        assert (ours in vision.NOT_A_UNIT or ours in vision.NOT_A_UNIT_EITHER
                or ours in vision.SPELL_CLASSES
                or vision.CLASS_ALIASES.get(key, key) in eye._units), theirs

    assert SUDHISH_TO_OURS["minion-giant"] == "minion_giant"
    assert "miniongiant" in eye._units

    with Image.open(FRAME) as frame:
        eye.detect(frame)
    assert not eye.error, eye.error
    assert eye.frames == 1
    assert set(eye.unresolved) <= NOT_YET_OURS
