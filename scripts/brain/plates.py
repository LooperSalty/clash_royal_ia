"""The red level plates over enemy units: who is an enemy, and who was missed.

The game marks every enemy with its level, in white on a red plate above its
head; ours have a blue one, or none until they are hurt. The plate stays in
sight when the unit is buried in a melee or stands on a tower, which is where
the detector misses units: on 80 checked frames nearly every plate without a
detection was a real enemy, some of which the people checking had missed too
(2026-12-26).

A hurt unit's health bar touches its plate and makes one red shape with it: the
plate is the square at its left end. Sizes are for a 1080-wide frame.
"""

from __future__ import annotations

import numpy as np

try:
    import clash_vision               # rust/vision: the same answers, four times faster
except ImportError:
    clash_vision = None

SIDE = (15, 40)                 # height of a plate
LONGEST = 150                   # plate and health bar together
DIGIT = (0.10, 0.45)            # share of the plate its white (or gold) digit covers
CENTRED = 0.17                  # how far from the middle the digit may lie, in plate sizes
RED = 0.30                      # least share of the plate that is red
BARS = (82, 54, 30)             # lengths of a health bar, the longest first
ARENA = (170, 1440)             # rows that hold units
ABOVE, BELOW, LEFT, RIGHT = 60, 26, 24, 8      # where a plate stands from its unit's box


def red_plates(pixels: np.ndarray, ours: bool = False) -> list[tuple[int, int, int, int]]:
    """(x, y, width, height) of each enemy level plate in an RGB frame.

    `ours`: the blue plates instead, which our units get once they are hurt.
    """
    if clash_vision is not None:
        return clash_vision.find_plates(np.ascontiguousarray(pixels), ours)
    return _red_plates(pixels, ours)


def _red_plates(pixels: np.ndarray, ours: bool) -> list[tuple[int, int, int, int]]:
    """`red_plates` without rust/vision; any change here goes in its plates.rs too."""
    import cv2
    scale = pixels.shape[1] / 1080
    first, last = int(ARENA[0] * scale), int((ARENA[1] + SIDE[1]) * scale)
    pixels = np.ascontiguousarray(pixels[first:last])
    if ours:
        # tighter than it looks: ice and river are blue too, and so is the bar beside it
        mask = cv2.inRange(pixels, (45, 125, 170), (102, 198, 255))
    else:
        # red > 150, green < 75, blue < 115, red - green > 95, red - blue > 65
        mask = cv2.inRange(pixels, (151, 0, 0), (255, 74, 114))
        ys, xs = np.nonzero(mask)              # few pixels pass: only those are compared
        red, green, blue = pixels[ys, xs].astype(np.int16).T
        mask[ys, xs] = np.where((red - green > 95) & (red - blue > 65), 255, 0)
    _, _, shapes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = []
    for x, y, w, h, _count in shapes[1:].tolist():
        if not (SIDE[0] * scale <= h <= SIDE[1] * scale and 0.7 * h <= w <= LONGEST * scale):
            continue
        w = min(w, h)
        plate, colour = mask[y:y + h, x:x + w], pixels[y:y + h, x:x + w]
        if plate.mean() >= RED * 255 and _has_digit(colour):
            found.append((x, y + first, w, h))
    return found


def _has_digit(colour: np.ndarray) -> bool:
    """A bright digit in the middle, and none of it on the rim."""
    h, w = colour.shape[:2]
    bright = (colour[..., 0] > 190) & (colour[..., 1] > 165)
    if not DIGIT[0] <= bright.mean() <= DIGIT[1]:
        return False
    ys, xs = np.nonzero(bright)
    rim = np.concatenate([bright[:2].ravel(), bright[-2:].ravel(), bright[:, :2].ravel()])
    return (rim.mean() < 0.15 and abs(xs.mean() / w - 0.5) <= CENTRED and abs(ys.mean() / h - 0.5) <= CENTRED
            and np.ptp(ys) >= 0.35 * h)


def life_left(pixels: np.ndarray, plate, ours: bool = False) -> float:
    """Share of its life the unit wearing `plate` has left, read off its health bar.

    A unit nothing has hit shows no bar: 1.0. Bars come in three lengths.
    """
    scale = pixels.shape[1] / 1080
    x, y, w, h = plate
    band = pixels[y + round(0.36 * h):y + round(0.62 * h), x + w + round(2 * scale):x + w + round(92 * scale)]
    if band.size == 0:
        return 1.0
    red, green, blue = np.median(band.astype(np.int16), axis=0).T
    if ours:
        life = (blue > 170) & (blue - red > 60) & (green > 95)
        lost = (red < 85) & (green < 115) & (blue < 150) & (blue - red > 15)
    else:
        life = (red > 175) & (red - green > 50) & (blue > 45) & (blue - green > -12)
        lost = (abs(red - 92) < 30) & (green < 75) & (abs(blue - 68) < 28)
    life |= (red > 205) & (green > 170) & (blue > 205)             # white or pale while it is hit
    bar = life | lost
    for length in (round(v * scale) for v in BARS):
        if len(bar) >= length and bar[:length].mean() >= 0.88:
            gone = np.flatnonzero(lost[:length])
            # From the left, life ends where the dark part starts.
            start = next((i for i in gone if lost[i:i + 4].all()), length)
            if start == 0 and length == min(round(v * scale) for v in BARS):
                break                            # dark ground looks like a short empty bar
            return min(1.0, max(0.02, start / length))
    return 1.0


def wearers(plates, boxes, scale: float = 1.0) -> dict[int, int]:
    """plate index -> index of the box wearing it; one plate each, nearest first."""
    pairs = []
    for i, (x, y, w, _h) in enumerate(plates):
        middle = x + w / 2
        for j, (x1, y1, x2, _y2) in enumerate(boxes):
            if x1 - LEFT * scale <= middle <= x2 + RIGHT * scale and y1 - ABOVE * scale <= y <= y1 + BELOW * scale:
                # A plate usually starts a little left of the middle, just above the head.
                pairs.append((abs(middle - (x1 + 0.4 * (x2 - x1))) + abs(y + 26 * scale - y1), i, j))
    taken, worn = set(), {}
    for _, i, j in sorted(pairs):
        if i not in worn and j not in taken:
            worn[i] = j
            taken.add(j)
    return worn
