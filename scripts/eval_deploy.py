"""How a detector names units under their deploy clock, on matches kept for the test.

    python scripts/eval_deploy.py cr_detector_cards cr_detector_deploy

Frames and names come from scripts/build_deploy_dataset.py (tmp/yolo_deploy/test).
The names were proved by an older detector a second later, so units it never
reads are missing: compare runs with it, it is no absolute score. Then "checked":
the names it had wrong or faint, verified by eye; and "pasted": clocks put on
units of the validation images, which show every card.
"""

from __future__ import annotations

import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]

from build_deploy_dataset import CHECKED, OUT, clock_pictures, paste_clock  # noqa: E402
from build_real_dataset import FRAMING, _iou, class_ids, to_crop  # noqa: E402

CONF = 0.2


def score(run: str, limit: int = 1200) -> dict:
    from ultralytics import YOLO
    names, _ = class_ids()
    model = YOLO(str(ROOT / "tmp" / "yolo" / "runs" / run / "weights" / "best.pt"))
    frames = pickle.loads((OUT / "test.pkl").read_bytes())
    frames = frames[:: max(1, len(frames) // limit)]
    totals, wrong = Counter(), Counter()
    folder = OUT / "images" / "test"
    for start in range(0, len(frames), 16):
        batch = frames[start:start + 16]
        paths = [str(folder / f"deploy_{match[6:]}_{Path(name).stem}.jpg") for match, name, _ in batch]
        for (_m, _n, named), path, result in zip(batch, paths, model.predict(
                paths, imgsz=896, conf=CONF, iou=0.55, device="0", verbose=False)):
            seen = sorted(zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()),
                          key=lambda s: -s[2])
            hard = f"{_m}/{_n}" in CHECKED["checked"]
            for cls, box in named:
                totals["units"] += 1
                totals["checked"] += hard
                best = next((s for s in seen if _iou(to_crop(box), s[0]) >= 0.35), None)
                if best is None:
                    totals["missed"] += 1
                elif int(best[1]) == cls:
                    totals["right"] += 1
                    totals["checked right"] += hard
                else:
                    wrong[f"{names[cls]} -> {names[int(best[1])]}"] += 1
            lines = (Path(path).parents[2] / "labels" / "test" / f"{Path(path).stem}.txt").read_text().splitlines()
            there = []
            for x, y, w, h in ([float(v) for v in line.split()[1:]] for line in lines):
                there.append(((x - w / 2) * FRAMING[0], (y - h / 2) * FRAMING[1],
                              (x + w / 2) * FRAMING[0], (y + h / 2) * FRAMING[1]))
            totals["frames"] += 1
            totals["over nothing"] += sum(all(_iou(s[0], box) < 0.1 for box in there) for s in seen)
    return {"units": totals["units"], "right %": round(100 * totals["right"] / max(1, totals["units"]), 1),
            "missed %": round(100 * totals["missed"] / max(1, totals["units"]), 1),
            "read over nothing, per 100 frames": round(100 * totals["over nothing"] / max(1, totals["frames"]), 1),
            "checked": f"{totals['checked right']} right of {totals['checked']}",
            "pasted": pasted(model), "wrong": wrong.most_common(12)}


def pasted(model, count: int = 500) -> str:
    """Units named right under a clock, against the same units without it."""
    import cv2
    import random
    from brain.vision import NOT_A_UNIT, NOT_A_UNIT_EITHER, SPELL_CLASSES
    skip = set(NOT_A_UNIT) | set(NOT_A_UNIT_EITHER) | set(SPELL_CLASSES)
    paths = sorted((ROOT / "tmp" / "yolo_synth" / "images" / "val").glob("*.jpg"))
    rng, pictures, right, units = random.Random(9), clock_pictures(), Counter(), 0
    images, chosen = {"clock": [], "none": []}, []
    for path in rng.sample(paths, min(count, len(paths))):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        boxes = []
        for line in (path.parents[2] / "labels" / "val" / f"{path.stem}.txt").read_text().splitlines():
            cls, x, y, w, h = map(float, line.split())
            if model.names[int(cls)] not in skip and h * height >= 30 and (y + h / 2) * height < height - 12:
                boxes.append((int(cls), ((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)))
        picked = rng.sample(boxes, min(2, len(boxes)))
        clocked = image
        for _cls, (x1, _y1, x2, y2) in picked:
            clocked = paste_clock(clocked, rng.choice(pictures), (x1 + x2) / 2 + rng.uniform(-4, 4), y2 + rng.uniform(-7, 5))
        chosen.append(picked)
        images["clock"].append(clocked)
        images["none"].append(image)
        units += len(picked)
    for kind, pictures_ in images.items():
        for start in range(0, len(pictures_), 16):
            results = model.predict(pictures_[start:start + 16], imgsz=896, conf=CONF, iou=0.55, device="0", verbose=False)
            for picked, result in zip(chosen[start:start + 16], results):
                seen = sorted(zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()),
                              key=lambda s: -s[2])
                for cls, box in picked:
                    best = next((s for s in seen if _iou(box, s[0]) >= 0.35), None)
                    right[kind] += best is not None and int(best[1]) == cls
    return " ".join(f"{kind} {100 * right[kind] / max(1, units):.1f}%" for kind in images) + f" of {units}"


def main() -> int:
    for run in sys.argv[1:]:
        print(f"== {run}")
        for key, value in score(run).items():
            print(f"  {key:34s} {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
