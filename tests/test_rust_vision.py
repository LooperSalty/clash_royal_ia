"""rust/vision gives what the Python it stands for gives."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

clash_vision = pytest.importorskip("clash_vision")
from brain.plates import _red_plates  # noqa: E402


def frames():
    """Noise with plate colours in it, and four real plates in the melee."""
    rng = np.random.default_rng(0)
    colours = np.array([(205, 30, 70), (70, 150, 235), (255, 255, 255), (150, 200, 230)], np.uint8)
    for size in (8, 20, 28):
        blocks = colours[rng.integers(0, 4, (1920 // size + 1, 1080 // size + 1))]
        yield np.ascontiguousarray(blocks.repeat(size, 0).repeat(size, 1)[:1920, :1080])
    screen = Image.new("RGB", (1080, 1920), (150, 200, 230))
    screen.paste(Image.open(ROOT / "tests" / "fixtures" / "plates_hogs_on_king.png"), (280, 1120))
    yield np.asarray(screen)
    yield np.asarray(screen.resize((540, 960)))


@pytest.mark.parametrize("ours", [False, True])
def test_the_same_plates(ours):
    for pixels in frames():
        assert sorted(clash_vision.find_plates(pixels, ours)) == sorted(_red_plates(pixels, ours))


@pytest.mark.parametrize("size", [(729, 1296), (368, 652), (300, 500), (1440, 2560)])
def test_the_same_small_picture(size):
    pixels = np.random.default_rng(1).integers(0, 256, (size[1], size[0], 3), np.uint8)
    pillow = Image.fromarray(pixels).resize((368, 652), Image.Resampling.BILINEAR)
    assert clash_vision.resize_bilinear(pixels, (368, 652)) == pillow.tobytes()


def test_a_wrong_array_is_refused():
    with pytest.raises(ValueError):
        clash_vision.find_plates(np.zeros((10, 10), np.uint8), False)
    with pytest.raises(ValueError):
        clash_vision.find_plates(np.zeros((40, 40, 3), np.uint8)[:, ::2], False)
