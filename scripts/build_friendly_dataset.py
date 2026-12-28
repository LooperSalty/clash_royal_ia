"""Training frames from a match whose names were all checked by eye -> tmp/yolo_friendly.

The friendly match of 2026-12-27 showed what the detector had never learned: the
hero Musketeer (golden armour, read royal recruit, knight, prince...), and scenery
read as units (a snow pile as an Ice Spirit). data/friendly_checked.json holds the
name of every reading (`names`), or "drop" for a frame with a unit nobody can name.

Its last third is kept for the test. From the rest come the frames themselves, and
the units cut out of the still background, pasted into the other arenas so that
their looks are learned and not this one place.

    python scripts/build_friendly_dataset.py --stage frames
    python scripts/build_friendly_dataset.py --stage paste
    python scripts/build_friendly_dataset.py --stage yaml
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]

import numpy as np  # noqa: E402

from build_real_dataset import ARENA_CROP, FRAMING, class_ids, yolo_line  # noqa: E402

CHECKED = ROOT / "data" / "friendly_checked.json"
OUT = ROOT / "tmp" / "yolo_friendly"
DEPLOY = ROOT / "tmp" / "yolo_deploy"
CUT = ("musketeer", "skeleton-evolution", "hog-rider", "cannon", "ice-golem")
APART = 26                             # a pixel this far from the background is a unit's
FILLED = (0.30, 0.95)                  # share of its box a clean cut covers
COPIES = 10                            # times each match frame is shown in an epoch
KEPT = {"arena": 3000, "new": 1500, "plate": 2500, "sud": 1200, "tv": 700, "deploy": 900, "clock": 1500}


def frames_of(checked: dict) -> dict[str, list]:
    """frame -> [(class name, box in 1080x1920 pixels, enemy)] of the frames without a doubt."""
    frames: dict[str, list] = {}
    dropped = {r["frame"] for r in checked["readings"] if r["name"] == "drop"}
    for r in checked["readings"]:
        if r["frame"] not in dropped:
            units = frames.setdefault(r["frame"], [])
            if r["name"] is not None:
                units.append((r["name"], r["box"], r["enemy"]))
    return frames


def is_test(checked: dict, frame: str) -> bool:
    return frame >= checked["test_from"]


def crop(checked: dict, frame: str) -> np.ndarray:
    import cv2
    x0, y0, x1, y1 = ARENA_CROP
    image = cv2.imread(str(ROOT / "tmp" / "dataset" / "live" / checked["match"] / frame))
    return cv2.resize(image[y0:y1, x0:x1], FRAMING, interpolation=cv2.INTER_AREA)


def to_crop(box) -> tuple:
    x0, y0, x1, y1 = ARENA_CROP
    sx, sy = FRAMING[0] / (x1 - x0), FRAMING[1] / (y1 - y0)
    return (box[0] - x0) * sx, (box[1] - y0) * sy, (box[2] - x0) * sx, (box[3] - y0) * sy


def cut_out(image: np.ndarray, background: np.ndarray, box):
    """The unit in `box` as BGRA, or None when it does not come out clean."""
    import cv2
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(FRAMING[0], x1), min(FRAMING[1], y1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    part, behind = image[y0:y1, x0:x1], background[y0:y1, x0:x1]
    away = cv2.GaussianBlur(np.abs(part.astype(np.int16) - behind).max(2).astype(np.uint8), (3, 3), 0) > APART
    # A shadow only darkens the ground: every channel falls by the same share.
    ratio = (part.astype(float) + 1) / (behind.astype(float) + 1)
    away &= ~((ratio.max(2) < 0.85) & (np.ptp(ratio, axis=2) < 0.12))
    away = cv2.morphologyEx(away.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, marks, stats, _ = cv2.connectedComponentsWithStats(away)
    if len(stats) < 2:
        return None
    body = (marks == 1 + stats[1:, 4].argmax()).astype(np.uint8)
    outline, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(body, outline, -1, 1, cv2.FILLED)
    if not FILLED[0] <= body.mean() <= FILLED[1]:
        return None
    return np.dstack([part, cv2.GaussianBlur(body * 255, (3, 3), 0)])


def frames() -> None:
    import cv2
    checked = json.loads(CHECKED.read_text(encoding="utf-8"))
    ids = {n: i for i, n in class_ids()[0].items()}
    named = frames_of(checked)
    images = {frame: crop(checked, frame) for frame in named}
    background = np.median(np.stack([im for f, im in images.items() if not is_test(checked, f)]), axis=0).astype(np.uint8)
    cv2.imwrite(str(OUT / "background.png"), background)
    totals = Counter()
    for frame, units in named.items():
        part = "test" if is_test(checked, frame) else "train"
        stem = f"friendly_{Path(frame).stem}"
        cv2.imwrite(str(OUT / "images" / part / f"{stem}.jpg"), images[frame], [cv2.IMWRITE_JPEG_QUALITY, 95])
        (OUT / "labels" / part / f"{stem}.txt").write_text(
            "".join(yolo_line(ids[name], to_crop(box)) for name, box, _enemy in units), encoding="utf-8")
        totals[part] += 1
        for index, (name, box, enemy) in enumerate(units):
            if part == "test" or not enemy or name not in CUT:
                continue
            sprite = cut_out(images[frame], background, to_crop(box))
            if sprite is not None:
                cv2.imwrite(str(OUT / "sprites" / f"{name}@{Path(frame).stem}_{index}.png"), sprite)
                totals[f"cut {name}"] += 1
    print(dict(totals))


_shared: dict = {}


def _load() -> None:
    from PIL import Image
    import build_arena_dataset as arenas
    arenas._load(str(OUT))
    cuts: dict[str, list] = {}
    for path in sorted((OUT / "sprites").glob("*.png")):
        cuts.setdefault(path.name.split("@")[0], []).append(Image.open(path).convert("RGBA"))
    scenes = arenas._SHARED["scenes"] + [Image.open(OUT / "background.png").convert("RGB")] * 6
    _shared.update(arenas=arenas, cuts=cuts, scenes=scenes)


def _paste(i: int) -> int:
    """An arena composed as usual, its Musketeers and the like often taken from our cuts."""
    rng = random.Random(700_000 + i)
    arenas, cuts = _shared["arenas"], _shared["cuts"]
    sprites = dict(arenas._SHARED["sprites"])
    usual = arenas.place

    def place(_sprites, rng):
        items = usual(_sprites, rng)
        for _ in range(rng.randint(1, 3)):
            name = rng.choices(list(cuts), [4 if n == "musketeer" else 1 for n in cuts])[0]
            sprite = arenas.synth._jitter(rng.choice(cuts[name]), rng)
            items.append((name, sprite, rng.randint(0, arenas.W - sprite.width), rng.randint(60, arenas.H - sprite.height)))
        return items

    arenas.place = place
    try:
        image, lines = arenas.compose(rng.choice(_shared["scenes"]), sprites, arenas._SHARED["badges"],
                                      arenas._SHARED["overlays"], arenas._SHARED["ids"], rng)
    finally:
        arenas.place = usual
    stem = f"hero_{i:05d}"
    image.save(OUT / "images" / "train" / f"{stem}.jpg", quality=rng.randint(80, 95))
    (OUT / "labels" / "train" / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")
    return len(lines)


def paste(count: int) -> None:
    with ProcessPoolExecutor(12, initializer=_load) as pool:
        print(count, "composed,", sum(pool.map(_paste, range(count), chunksize=25)), "boxes")


def data_yaml() -> None:
    rng, kinds = random.Random(11), {}
    for line in sorted(set((DEPLOY / "train.txt").read_text(encoding="utf-8").splitlines())):
        kinds.setdefault(Path(line).name.split("_")[0], []).append(line)
    chosen = [p for kind, count in KEPT.items() for p in rng.sample(kinds[kind], min(count, len(kinds[kind])))]
    folder = OUT / "images" / "train"
    chosen += [p.as_posix() for p in folder.glob("friendly_*.jpg")] * COPIES + [p.as_posix() for p in folder.glob("hero_*.jpg")]
    (OUT / "train.txt").write_text("".join(f"{p}\n" for p in chosen), encoding="utf-8")
    text = (DEPLOY / "data.yaml").read_text(encoding="utf-8")
    (OUT / "data.yaml").write_text(text.replace("yolo_deploy/train.txt", "yolo_friendly/train.txt"), encoding="utf-8")
    print(len(chosen), "frames:", Counter(Path(p).name.split("_")[0] for p in chosen))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("frames", "paste", "yaml"), required=True)
    parser.add_argument("--count", type=int, default=3000)
    args = parser.parse_args()
    for folder in ("images/train", "images/test", "labels/train", "labels/test", "sprites"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    {"frames": frames, "paste": lambda: paste(args.count), "yaml": data_yaml}[args.stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
