"""The red level plates that mark enemy units."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from brain.plates import red_plates, wearers  # noqa: E402

RED, BLUE = (205, 30, 70), (60, 150, 235)


def frame(colour=RED, x=325, y=470, size=26, digit=True, bar=0, width=1080):
    pixels = np.full((width * 16 // 9, width, 3), (150, 200, 230), np.uint8)
    pixels[y:y + size, x:x + size] = colour
    pixels[y + size // 4:y + 3 * size // 4, x + size:x + size + bar] = colour
    if digit:
        pixels[y + size // 4:y + 3 * size // 4, x + 3 * size // 8:x + 5 * size // 8] = 255
    return pixels


def test_a_plate_is_red_with_a_white_digit():
    assert red_plates(frame()) == [(325, 470, 26, 26)]
    assert red_plates(frame(colour=BLUE)) == []             # ours
    assert red_plates(frame(digit=False)) == []             # a tower's red part
    assert red_plates(frame(size=60)) == []                 # an effect


def test_the_health_bar_of_a_hurt_unit_does_not_hide_its_plate():
    assert red_plates(frame(bar=80)) == [(325, 470, 26, 26)]


def test_it_follows_the_size_of_the_frame():
    assert len(red_plates(frame(x=162, y=235, size=13, width=540))) == 1


def test_four_hogs_on_our_king_tower():
    """Live 2026-12-26: the detector saw two of them."""
    screen = Image.new("RGB", (1080, 1920), (150, 200, 230))
    screen.paste(Image.open(ROOT / "tests" / "fixtures" / "plates_hogs_on_king.png"), (280, 1120))
    assert len(red_plates(np.asarray(screen))) == 4


def test_each_plate_has_one_wearer():
    plates = [(325, 470, 26, 26), (425, 470, 26, 26)]
    left, right = (300, 500, 380, 600), (400, 500, 480, 600)
    assert wearers(plates, [left, right]) == {0: 0, 1: 1}
    assert wearers(plates, [left]) == {0: 0}                # the other plate is an enemy nobody saw
    assert wearers(plates, [(300, 700, 380, 800)]) == {}    # too far below


def vision():
    from brain.vision import YoloVision
    return YoloVision.__new__(YoloVision)          # its geometry only: no weights loaded


def test_an_enemy_nobody_saw_beside_a_pack_is_one_more_of_it():
    hog = ("royal_hog", 5.0, 15.0, 0.9, (300, 500, 380, 600))
    added = vision()._under_plates([(425, 470, 26, 26)], [hog], [hog], [], 1080, 1920)
    assert [unit[0] for unit in added] == ["royal_hog"]
    # our own Skeletons beside it say nothing of who stands there
    ours = ("skeleton", 5.0, 15.0, 0.9, (300, 500, 380, 600))
    assert vision()._under_plates([(425, 470, 26, 26)], [ours], [], [], 1080, 1920) == []


def test_a_faint_guess_under_a_plate_is_believed():
    faint = ("wizard", 7.0, 15.0, 0.06, (400, 500, 480, 600))
    added = vision()._under_plates([(425, 470, 26, 26)], [], [], [faint], 1080, 1920)
    assert [(unit[0], unit[4]) for unit in added] == [("wizard", faint[4])]


def test_life_is_read_off_the_health_bar():
    from brain.plates import life_left
    plate = (325, 470, 26, 26)
    pixels = frame()
    assert life_left(pixels, plate) == 1.0                       # nothing has hit it
    pixels[476:488, 351:351 + 60] = (92, 45, 68)                 # an empty bar...
    pixels[476:488, 351:351 + 29] = RED                          # ...half full
    assert abs(life_left(pixels, plate) - 0.5) < 0.05
