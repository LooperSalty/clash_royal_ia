"""Training frames from our recorded matches, their labels proved by the level plates.

Earlier sets labelled our matches with the detector itself: what it missed was
taught as background. Every enemy wears a red level plate (brain/plates.py), so
here a frame is kept only when each plate has its unit, and the hard ones - a
unit the detector hardly saw, proved by its plate - are kept in several copies.
Names are checked too: an opponent has eight cards, so a name never read surely
several times in a match is a misreading.

    python scripts/build_plate_dataset.py --stage detect --part 0/2     (GPU, one cache per match)
    python scripts/build_plate_dataset.py --stage label                 -> tmp/yolo_plates
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]

import numpy as np  # noqa: E402

from brain.plates import red_plates, wearers  # noqa: E402
from build_real_dataset import ARENA_CROP, FRAMING, class_ids, is_decor, yolo_line  # noqa: E402

LIVE = ROOT / "tmp" / "dataset" / "live"
CACHE = ROOT / "tmp" / "plate_cache"
OUT = ROOT / "tmp" / "yolo_plates"
RUNS = ROOT / "tmp" / "yolo" / "runs"
PER_MATCH = 40                  # frames looked at in each match
MARGIN = 6                      # frames skipped at both ends: loading, crowns
SURE, DOUBT, FAINT = 0.40, 0.25, 0.04
HELPER = 0.5
KNOWN_CONF, KNOWN_FRAMES = 0.70, 3
HARD_COPIES = 3
CLASHING = 0.45                 # overlap (share of the smaller box) of two readings of one unit


def held_out() -> set[str]:
    """Matches the checked frames come from: never trained on."""
    frames = [json.loads(p.read_text(encoding="utf-8"))["frame"] for p in (ROOT / "tmp" / "truth").glob("*/f*_pre.json")]
    return {Path(f.replace("\\", "/")).parent.name for f in frames}


# ------------------------------------------------------------------ detect

def detect(part: int, parts: int) -> None:
    from PIL import Image
    from brain.vision import YoloVision, crop_to_frame
    CACHE.mkdir(parents=True, exist_ok=True)
    chosen = (RUNS / "chosen.txt").read_text().strip()
    vision = YoloVision(weights=RUNS / chosen / "weights" / "best.pt", confidence=0.2,
                        helper=RUNS / "cr_detector_y26" / "weights" / "best.pt")
    matches = [m for m in sorted(LIVE.iterdir()) if m.is_dir() and m.name not in held_out()][part::parts]
    for done, match in enumerate(matches):
        target = CACHE / f"{match.name}.pkl"
        frames = sorted(match.glob("*.jpg"))[MARGIN:-MARGIN]
        if target.exists() or len(frames) < 10:
            continue
        frames = frames[:: max(1, len(frames) // PER_MATCH)]
        rows = []
        for path in frames:
            pixels = np.asarray(Image.open(path).convert("RGB"))
            x0, y0, x1, y1 = ARENA_CROP
            import cv2
            source = cv2.resize(pixels[y0:y1, x0:x1], FRAMING, interpolation=cv2.INTER_AREA)
            found = [vision._predict(vision._model, source, FAINT), vision._predict(vision._helper, source, HELPER)]
            for boxes in found:
                if len(boxes):
                    boxes[:, :4] = crop_to_frame(boxes[:, :4], ARENA_CROP, FRAMING)
            rows.append((path.name, *found, red_plates(pixels)))
        target.write_bytes(pickle.dumps(rows))
        if done % 20 == 0:
            print(f"{done}/{len(matches)} matches", flush=True)


# ------------------------------------------------------------------- label

def _share(box, others: np.ndarray) -> np.ndarray:
    inter = (np.minimum(others[:, 2:4], box[2:4]) - np.maximum(others[:, :2], box[:2])).clip(0).prod(1)
    areas = np.minimum((others[:, 2:4] - others[:, :2]).prod(1), (box[2] - box[0]) * (box[3] - box[1]))
    return inter / np.maximum(areas, 1e-6)


def frame_units(main: np.ndarray, helper: np.ndarray, plates: list, known: set, units: set):
    """([(class, box)], hard units) or the reason the frame is refused."""
    main, helper = (rows[[int(c) in units for c in rows[:, 5]]] if len(rows) else rows for rows in (main, helper))
    kept = [row for row in main if row[4] >= SURE]
    for row in helper:
        if not kept or _share(row, np.array(kept)).max() < CLASHING:
            kept.append(row)
    worn = wearers(plates, [row[:4] for row in kept])
    rest = [row for row in main if row[4] < SURE and (not kept or _share(row, np.array(kept)).max() < CLASHING)]
    hard = []
    for i, plate in enumerate(plates):
        if i in worn:
            continue
        # The plate proves an enemy; the match's own cards say which guess is its name.
        guess = next((row for row in sorted(rest, key=lambda r: -r[4]) if int(row[5]) in known
                      and wearers([plate], [row[:4]])
                      and (not hard or _share(row, np.array(hard)).max() < CLASHING)), None)
        if guess is None:
            return "plate without a unit"
        hard.append(guess)
    enemies = {int(kept[j][5]) for j in worn.values()}
    if not enemies <= known:
        return "name unseen elsewhere"
    if any(row[4] >= DOUBT and (not hard or _share(row, np.array(hard)).max() < CLASHING) for row in rest):
        return "doubt"
    return [(int(row[5]), row[:4]) for row in kept + hard], len(hard)


def _label(match: str) -> tuple[Counter, list]:
    from brain.vision import NOT_A_UNIT, NOT_A_UNIT_EITHER, SPELL_CLASSES
    names, _ = class_ids()
    units = {i for i, n in names.items() if n not in (set(NOT_A_UNIT) | set(NOT_A_UNIT_EITHER)) - set(SPELL_CLASSES)}
    rows, totals, kept = pickle.loads((CACHE / f"{match}.pkl").read_bytes()), Counter(), []
    seen = Counter()
    for _name, main, _helper, plates in rows:
        sure = [row for row in main if row[4] >= KNOWN_CONF and int(row[5]) in units]
        seen.update({int(sure[j][5]) for j in wearers(plates, [row[:4] for row in sure]).values()})
    known = {c for c, n in seen.items() if n >= KNOWN_FRAMES}
    x0, y0, x1, y1 = ARENA_CROP
    sx, sy = FRAMING[0] / (x1 - x0), FRAMING[1] / (y1 - y0)
    for name, main, helper, plates in rows:
        result = frame_units(main, helper, plates, known, units)
        if isinstance(result, str):
            totals[result] += 1
            continue
        found, hard = result
        boxes = [(c, ((b[0] - x0) * sx, (b[1] - y0) * sy, (b[2] - x0) * sx, (b[3] - y0) * sy)) for c, b in found]
        boxes = [(c, b) for c, b in boxes if not is_decor(names[c], b)]
        if len(boxes) >= 2:
            totals.update(kept=1, units=len(boxes), hard_frames=int(hard > 0), hard_units=hard)
            totals.update({f"class {names[c]}": 1 for c, _ in boxes})
            kept.append((match, name, boxes, hard))
    return totals, kept


def _write(job) -> None:
    import cv2
    match, name, boxes, hard = job
    x0, y0, x1, y1 = ARENA_CROP
    crop = cv2.resize(cv2.imread(str(LIVE / match / name))[y0:y1, x0:x1], FRAMING, interpolation=cv2.INTER_AREA)
    for copy in range(HARD_COPIES if hard else 1):
        stem = f"plate_{match[6:]}_{Path(name).stem}_{copy}"
        cv2.imwrite(str(OUT / "images" / "train" / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
        (OUT / "labels" / "train" / f"{stem}.txt").write_text("".join(yolo_line(c, b) for c, b in boxes), encoding="utf-8")


def label(count: int, seed: int = 4) -> None:
    for kind in ("images", "labels"):
        (OUT / kind / "train").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(_label, sorted(p.stem for p in CACHE.glob("*.pkl")), chunksize=8))
        totals, frames = sum((r[0] for r in results), Counter()), [f for r in results for f in r[1]]
        print({k: v for k, v in totals.items() if not k.startswith("class ")})
        print("classes", [(k[6:], v) for k, v in totals.most_common() if k.startswith("class ")])
        hard, easy = [f for f in frames if f[3]], [f for f in frames if not f[3]]
        random.Random(seed).shuffle(easy)
        chosen = hard + easy[: max(0, count - len(hard))]
        list(pool.map(_write, chosen, chunksize=32))
    print(f"{len(chosen)} frames written, {len(hard)} of them hard (x{HARD_COPIES})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("detect", "label"), required=True)
    parser.add_argument("--part", default="0/1", help="i/n: this process's share of the matches")
    parser.add_argument("--count", type=int, default=9000)
    args = parser.parse_args()
    if args.stage == "detect":
        detect(*map(int, args.part.split("/")))
    else:
        label(args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
