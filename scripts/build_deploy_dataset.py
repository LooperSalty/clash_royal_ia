"""Training frames of units being deployed, named by what they are a second later.

While a card lands, a clock covers its unit from the waist down: a Valkyrie was
read archer until it went away (live 2026-12-27). Labelling our matches with
the detector itself taught it that mistake again. Here

* a unit under a clock is named by the sure unit standing there on the next
  frame, recorded a second later;
* a faint reading that is no card of the match, over no level plate, is a splash
  of elixir: its frame is kept with nothing labelled there;
* clocks are also pasted on units of the other sets, whose names are certain,
  so the cards our matches never showed are learned under a clock too.

    python scripts/build_deploy_dataset.py --stage clocks     find the clocks (CPU)
    python scripts/build_deploy_dataset.py --stage detect     read those frames and the next (GPU)
    python scripts/build_deploy_dataset.py --stage label      -> tmp/yolo_deploy, train and test
    python scripts/build_deploy_dataset.py --stage paste
    python scripts/build_deploy_dataset.py --stage yaml
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]

import numpy as np  # noqa: E402

from brain.plates import red_plates, wearers  # noqa: E402
from build_plate_dataset import FAINT, KNOWN_CONF, LIVE, RUNS, frame_units, held_out  # noqa: E402
from build_real_dataset import ARENA_CROP, FRAMING, class_ids, is_decor, yolo_line  # noqa: E402

CACHE = ROOT / "tmp" / "deploy_cache"
OUT = ROOT / "tmp" / "yolo_deploy"
ARENAS = ROOT / "tmp" / "yolo_arenas"
# The 139 doubtful names looked at one by one (2026-12-27): "rejected" and "checked"
# frames, and the matches of half the checked ones, kept for the test.
CHECKED = json.loads((ROOT / "data" / "deploy_checked.json").read_text(encoding="utf-8"))
TODAY = "match_20261227_100824"        # the match these mistakes were seen in: test only
TEST_SHARE = 8                         # one match in this many is kept for the test

R = 36                                 # half the clock picture, in 1080x1920 pixels
RING = (25.5, 32)                      # the gold ring, the only part that never changes
SCORE = 0.75
EVERY = 2
NEXT_SECONDS = 1.6                     # the next frame must be at most this much later
WALK = 130                             # px a unit may have walked on it
NAME_SURE = 0.7
CENTRED = 24                           # px between a clock and the middle of its unit
SEEN = 0.10                            # a unit read fainter than this under another name is not there
SAME_SIZE = (0.55, 1.5)                # its height against a second later: the clock hides a part
SPLASH = 0.5


# ------------------------------------------------------------------- clocks

def _ring():
    import cv2
    picture = cv2.imread(str(ROOT / "scripts" / "assets" / "deploy_clock.png"))
    ys, xs = np.mgrid[-R:R, -R:R] + 0.5
    radius = np.hypot(xs, ys)
    mask = ((radius > RING[0]) & (radius < RING[1])).astype(np.uint8) * 255
    small = (cv2.resize(mask, (R, R), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    return cv2.resize(picture, (R, R), interpolation=cv2.INTER_AREA), cv2.merge([small] * 3)


def find_clocks(path: Path) -> list[tuple]:
    """(x, y, score, enemy) of each deploy clock's centre, in 1080x1920 pixels."""
    import cv2
    half, top = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2), 80
    if half is None:
        return []
    half = half[top:745]
    score = np.nan_to_num(cv2.matchTemplate(half, *_ring_args()), posinf=0, neginf=0)
    found = []
    while True:
        _, best, _, (x, y) = cv2.minMaxLoc(score)
        if best < SCORE:
            return found
        disc = half[y + 6:y + R - 6, x + 6:x + R - 6].reshape(-1, 3).astype(int)
        red = ((disc[:, 2] > 180) & (disc[:, 1] < 95)).sum()
        blue = ((disc[:, 0] > 180) & (disc[:, 2] < 130)).sum()
        found.append((2 * x + R, 2 * (y + top) + R, float(best), bool(red > blue)))
        score[max(0, y - 14):y + 15, max(0, x - 14):x + 15] = 0


_cached = None


def _ring_args():
    global _cached
    if _cached is None:
        import cv2
        picture, mask = _ring()
        _cached = (picture, cv2.TM_CCOEFF_NORMED, None, mask)
    return _cached


def _match_clocks(job) -> int:
    match, extra = job
    target = CACHE / f"{match}.clocks.pkl"
    if target.exists():
        return 0
    import cv2
    cv2.setNumThreads(1)
    names = [p.name for p in sorted((LIVE / match).glob("*.jpg"))]
    rows = []
    for i, name in enumerate(names):
        if i % EVERY == 0 or name in extra:
            found = find_clocks(LIVE / match / name)
            if found:
                rows.append((name, names[i + 1] if i + 1 < len(names) else None, found))
    target.write_bytes(pickle.dumps(rows))
    return len(rows)


def _plate_frames() -> dict[str, set]:
    """match -> frames of it in tmp/yolo_plates (plate_<match>_<frame>_<copy>.jpg)."""
    frames: dict[str, set] = {}
    for path in (ROOT / "tmp" / "yolo_plates" / "images" / "train").glob("*_0.jpg"):
        day, clock, *frame = path.stem.split("_")[1:-1]
        frames.setdefault(f"match_{day}_{clock}", set()).add("_".join(frame) + ".jpg")
    return frames


def clocks(jobs: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    extra, kept = _plate_frames(), held_out() - {TODAY}
    matches = [m.name for m in sorted(LIVE.iterdir()) if m.is_dir() and m.name not in kept]
    with ProcessPoolExecutor(jobs) as pool:
        counts = list(pool.map(_match_clocks, [(m, extra.get(m, set())) for m in matches], chunksize=2))
    print(f"{len(matches)} matches, {sum(counts)} frames with a clock")


# ------------------------------------------------------------------- detect

def _seconds(name: str) -> float:
    return float(Path(name).stem.replace("_", "."))


def detect(part: int, parts: int) -> None:
    import cv2
    from PIL import Image
    from brain.vision import YoloVision, crop_to_frame
    vision = YoloVision(weights=RUNS / "cr_detector_cards" / "weights" / "best.pt", confidence=0.2)
    for path in sorted(CACHE.glob("*.clocks.pkl"))[part::parts]:
        match = path.name.split(".")[0]
        target = CACHE / f"{match}.rows.pkl"
        if target.exists():
            continue
        read = {}
        for name, after, _found in pickle.loads(path.read_bytes()):
            for frame in (name, after):
                if frame is None or frame in read:
                    continue
                pixels = np.asarray(Image.open(LIVE / match / frame).convert("RGB"))
                x0, y0, x1, y1 = ARENA_CROP
                source = cv2.resize(pixels[y0:y1, x0:x1], FRAMING, interpolation=cv2.INTER_AREA)
                boxes = vision._predict(vision._model, source, FAINT)
                if len(boxes):
                    boxes[:, :4] = crop_to_frame(boxes[:, :4], ARENA_CROP, FRAMING)
                read[frame] = (boxes, red_plates(pixels))
        target.write_bytes(pickle.dumps(read))


# -------------------------------------------------------------------- label

def under(clock, rows) -> np.ndarray:
    """The readings a clock covers: it stands on the unit's feet."""
    x, y = clock[:2]
    return np.array([abs((x1 + x2) / 2 - x) <= CENTRED and y1 < y and -75 <= y2 - y <= 45
                     for x1, y1, x2, y2, *_ in rows], bool).reshape(len(rows))


def later_name(clock, rows, plates, after, after_plates):
    """(class, height) of the unit under `clock`, from the frame a second later, or None."""
    x, y, _score, enemy = clock
    worn = set(wearers(after_plates, [row[:4] for row in after]).values())
    near = [(int(row[5]), row[3] - row[1]) for i, row in enumerate(after) if row[4] >= NAME_SURE and (i in worn) == enemy
            and abs((row[0] + row[2]) / 2 - x) <= WALK and abs(row[3] - y) <= WALK]
    # One of that name already standing there proves nothing about the new one.
    hidden = under(clock, rows)
    old = {int(row[5]) for i, row in enumerate(rows) if not hidden[i] and row[4] >= NAME_SURE
           and abs((row[0] + row[2]) / 2 - x) <= WALK and abs(row[3] - y) <= WALK}
    names = {cls for cls, _height in near} - old
    return max(unit for unit in near if unit[0] in names) if len(names) == 1 else None


@cache
def _packed() -> frozenset:
    from brain.vision import PACKED
    return frozenset(i for i, name in class_ids()[0].items() if name.replace("-", "_") in PACKED)


def name_units(rows, clocks_, plates, after, after_plates):
    """`rows` with the units under a clock renamed and made sure, or None.

    Also the (class, box) of those units.
    """
    packed = _packed()
    named, keep = [], np.ones(len(rows), bool)
    for clock in clocks_:
        hidden = under(clock, rows)
        unit = later_name(clock, rows, plates, after, after_plates)
        if unit is None or not hidden.any():
            return None
        cls, height = unit
        same = hidden & (rows[:, 5] == cls)
        # Another name read surely there, or a pack that ran by: nothing is proved.
        if (rows[hidden & ~same, 4] >= NAME_SURE).any() or (cls in packed and not same.any()):
            return None
        there = same if same.any() else hidden
        best = rows[np.flatnonzero(there)[np.argmax(rows[there, 4])]].copy()
        if not same.any() and best[4] < SEEN:
            return None
        if not SAME_SIZE[0] <= (best[3] - best[1]) / max(height, 1.0) <= SAME_SIZE[1]:
            return None
        best[4], best[5] = 1.0, cls
        named.append(best)
        keep &= ~hidden
    return np.concatenate([rows[keep], np.array(named).reshape(-1, 6)]), [(int(r[5]), r[:4]) for r in named]


def without_splashes(rows, plates, cards: set) -> tuple[np.ndarray, int]:
    """`rows` minus the faint readings that are no card of the match nor under a plate."""
    worn = set(wearers(plates, [row[:4] for row in rows]).values()) if len(rows) else set()
    splash = np.array([FAINT < row[4] < SPLASH and int(row[5]) not in cards and i not in worn
                       for i, row in enumerate(rows)], bool).reshape(len(rows))
    return rows[~splash], int((rows[splash, 4] >= 0.2).sum())


def _label(match: str):
    from brain.vision import NOT_A_UNIT, NOT_A_UNIT_EITHER, SPELL_CLASSES
    names, _ = class_ids()
    units = {i for i, n in names.items() if n not in (set(NOT_A_UNIT) | set(NOT_A_UNIT_EITHER)) - set(SPELL_CLASSES)}
    read = pickle.loads((CACHE / f"{match}.rows.pkl").read_bytes())
    seen, ours = Counter(), Counter()
    for rows, plates in read.values():
        sure = [row for row in rows if row[4] >= KNOWN_CONF and int(row[5]) in units]
        worn = set(wearers(plates, [row[:4] for row in sure]).values())
        seen.update({int(row[5]) for i, row in enumerate(sure) if i in worn})
        ours.update({int(row[5]) for i, row in enumerate(sure) if i not in worn})
    known, cards = {c for c, n in seen.items() if n >= 3}, {c for c, n in (seen + ours).items() if n >= 3}
    x0, y0, x1, y1 = ARENA_CROP
    sx, sy = FRAMING[0] / (x1 - x0), FRAMING[1] / (y1 - y0)
    totals, kept, rejected = Counter(), [], set(CHECKED["rejected"])
    for name, after, found in pickle.loads((CACHE / f"{match}.clocks.pkl").read_bytes()):
        if f"{match}/{name}" in rejected:
            totals["rejected by eye"] += 1
            continue
        if after is None or _seconds(after) - _seconds(name) > NEXT_SECONDS:
            totals["no next frame"] += 1
            continue
        (rows, plates), (later, later_plates) = read[name], read[after]
        rows, later = (r[[int(c) in units for c in r[:, 5]]] if len(r) else r.reshape(0, 6) for r in (rows, later))
        result = name_units(rows, found, plates, later, later_plates)
        if result is None:
            totals["no sure name"] += 1
            continue
        rows, named = result
        rows, splashes = without_splashes(rows, plates, cards)
        result = frame_units(rows, np.zeros((0, 6)), plates, known, units)
        if isinstance(result, str):
            totals[result] += 1
            continue
        boxes = [(c, ((b[0] - x0) * sx, (b[1] - y0) * sy, (b[2] - x0) * sx, (b[3] - y0) * sy)) for c, b in result[0]]
        boxes = [(c, b) for c, b in boxes if not is_decor(names[c], b)]
        totals.update(kept=1, clocks=len(named), splashes=splashes)
        totals.update(f"class {names[c]}" for c, _ in named)
        kept.append((match, name, boxes, [(c, [float(v) for v in b]) for c, b in named]))
    return totals, kept


def is_test(match: str) -> bool:
    return match == TODAY or match in CHECKED["test_matches"] or zlib.crc32(match.encode()) % TEST_SHARE == 0


def _write(job) -> None:
    import cv2
    match, name, boxes, _named = job
    part = "test" if is_test(match) else "train"
    x0, y0, x1, y1 = ARENA_CROP
    crop = cv2.resize(cv2.imread(str(LIVE / match / name))[y0:y1, x0:x1], FRAMING, interpolation=cv2.INTER_AREA)
    stem = f"deploy_{match[6:]}_{Path(name).stem}"
    cv2.imwrite(str(OUT / "images" / part / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
    (OUT / "labels" / part / f"{stem}.txt").write_text("".join(yolo_line(c, b) for c, b in boxes), encoding="utf-8")


def label() -> None:
    matches = sorted(p.name.split(".")[0] for p in CACHE.glob("*.rows.pkl"))
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(_label, matches, chunksize=8))
        totals, frames = sum((r[0] for r in results), Counter()), [f for r in results for f in r[1]]
        list(pool.map(_write, frames, chunksize=32))
    print({k: v for k, v in totals.items() if not k.startswith("class ")})
    print("under a clock:", [(k[6:], v) for k, v in totals.most_common() if k.startswith("class ")])
    test = [(m, n, named) for m, n, _boxes, named in frames if is_test(m)]
    (OUT / "test.pkl").write_bytes(pickle.dumps(test))
    print(f"{len(frames) - len(test)} frames to train on, {len(test)} kept for the test")


# -------------------------------------------------------------------- paste

def clock_pictures(count: int = 160) -> list:
    """Real clocks cut out of our frames, at the detector's scale, with their outline."""
    import cv2
    scale = FRAMING[0] / (ARENA_CROP[2] - ARENA_CROP[0])
    size = round(2 * 44 * scale)
    ys, xs = np.mgrid[-44:44, -44:44] + 0.5
    outline = ((np.hypot(xs, ys) < 33) | (np.hypot(xs, ys + 35) < 9)).astype(np.float32)
    outline = cv2.GaussianBlur(cv2.resize(outline, (size, size), interpolation=cv2.INTER_AREA), (3, 3), 0)[..., None]
    found = [(p.name.split(".")[0], name, clock) for p in sorted(CACHE.glob("*.clocks.pkl"))
             for name, _after, clocks_ in pickle.loads(p.read_bytes()) for clock in clocks_
             if clock[2] >= (0.88 if clock[3] else 0.77) and 100 < clock[0] < 980]
    pictures = []
    for match, name, (x, y, *_rest) in random.Random(2).sample(found, min(count, len(found))):
        crop = cv2.imread(str(LIVE / match / name))[y - 44:y + 44, x - 44:x + 44]
        if crop.shape[:2] == (88, 88):
            pictures.append((cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), outline))
    return pictures


def paste_clock(image: np.ndarray, picture, x: float, y: float) -> np.ndarray:
    """`image` with a clock centred on (x, y)."""
    colour, outline = picture
    size = colour.shape[0]
    left, top = round(x - size / 2), round(y - size / 2)
    x0, y0, x1, y1 = max(0, left), max(0, top), min(image.shape[1], left + size), min(image.shape[0], top + size)
    if x1 <= x0 or y1 <= y0:
        return image
    part = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
    out = image.copy()
    out[y0:y1, x0:x1] = np.round(outline[part] * colour[part] + (1 - outline[part]) * image[y0:y1, x0:x1])
    return out


_pictures, _skip = None, None


def _paste_one(job) -> int:
    import cv2
    global _pictures, _skip
    if _pictures is None:
        from brain.vision import NOT_A_UNIT, NOT_A_UNIT_EITHER, SPELL_CLASSES
        cv2.setNumThreads(1)
        _pictures = clock_pictures()
        _skip = {i for i, n in class_ids()[0].items() if n in set(NOT_A_UNIT) | set(NOT_A_UNIT_EITHER) | set(SPELL_CLASSES)}
    index, path = job
    rng = random.Random(index)
    labels = path.parents[2] / "labels" / path.parent.name / f"{path.stem}.txt"
    rows = [line.split() for line in labels.read_text().splitlines()]
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (FRAMING[1], FRAMING[0]):
        return 0
    choices = []
    for cls, x, y, w, h in rows:
        bottom, height = (float(y) + float(h) / 2) * FRAMING[1], float(h) * FRAMING[1]
        # At least a third of the unit must stay in sight above the clock.
        if int(cls) not in _skip and height >= 30 and bottom < FRAMING[1] - 12:
            choices.append((float(x) * FRAMING[0], bottom))
    if not choices:
        return 0
    for x, bottom in rng.sample(choices, min(len(choices), rng.randint(1, 3))):
        image = paste_clock(image, rng.choice(_pictures), x + rng.uniform(-4, 4), bottom + rng.uniform(-7, 5))
    stem = f"clock_{index:05d}"
    cv2.imwrite(str(OUT / "images" / "train" / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    (OUT / "labels" / "train" / f"{stem}.txt").write_text(labels.read_text(), encoding="utf-8")
    return 1


def _sources() -> dict[str, list]:
    """The last training set by kind of frame, without those that show a clock or a match kept for the test."""
    clocked = {f"plate_{p.name.split('.')[0][6:]}_{Path(name).stem}" for p in CACHE.glob("*.clocks.pkl")
               for name, *_ in pickle.loads(p.read_bytes())}
    kinds: dict[str, list] = {}
    for line in (ARENAS / "train.txt").read_text(encoding="utf-8").splitlines():
        path = Path(line)
        tested = path.stem.startswith("plate_") and is_test("match_" + "_".join(path.stem.split("_")[1:3]))
        if not tested and path.stem.rsplit("_", 1)[0] not in clocked:
            kinds.setdefault(path.name.split("_")[0], []).append(path)
    return kinds


def paste(count: int) -> None:
    kinds = _sources()
    rng = random.Random(3)
    share = {"arena": 0.45, "new": 0.2, "sud": 0.2, "plate": 0.15}
    paths = [p for kind, part in share.items() for p in rng.sample(kinds[kind], min(len(kinds[kind]), int(count * part)))]
    with ProcessPoolExecutor(8) as pool:
        print(sum(pool.map(_paste_one, enumerate(paths), chunksize=32)), "frames with pasted clocks")


def data_yaml(counts: dict) -> None:
    rng = random.Random(5)
    kinds = _sources()
    chosen = [p for kind, count in counts.items() for p in rng.sample(kinds[kind], min(count, len(kinds[kind])))]
    ours = sorted((OUT / "images" / "train").glob("deploy_*.jpg"))
    chosen += ours * 2 + sorted((OUT / "images" / "train").glob("clock_*.jpg"))
    (OUT / "train.txt").write_text("".join(f"{p.as_posix()}\n" for p in chosen), encoding="utf-8")
    text = (ARENAS / "data.yaml").read_text(encoding="utf-8")
    (OUT / "data.yaml").write_text(text.replace("yolo_arenas/train.txt", "yolo_deploy/train.txt"), encoding="utf-8")
    print(len(chosen), "frames:", Counter(p.name.split("_")[0] for p in chosen))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("clocks", "detect", "label", "paste", "yaml"), required=True)
    parser.add_argument("--part", default="0/1", help="i/n: this process's share of the matches (detect)")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--count", type=int, default=7000, help="frames to paste clocks on")
    args = parser.parse_args()
    for part in ("train", "test"):
        for kind in ("images", "labels"):
            (OUT / kind / part).mkdir(parents=True, exist_ok=True)
    {"clocks": lambda: clocks(args.jobs), "detect": lambda: detect(*map(int, args.part.split("/"))),
     "label": label, "paste": lambda: paste(args.count),
     "yaml": lambda: data_yaml({"arena": 5000, "new": 4500, "plate": 6000, "sud": 3000, "tv": 1500})}[args.stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
