"""Which cards a detector has forgotten: found per class on the synthetic val images.

eval_truth.py only knows the cards our own matches happened to show: a
fine-tune looked better there while it lost 28 classes. Run this on the new and
the old checkpoint before touching tmp/yolo/runs/chosen.txt.

    python scripts/class_recall.py cr_detector_y26 cr_detector_mix70
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_real_dataset import _iou  # noqa: E402

IMAGES = 700
LOST_POINTS = 15


def recall(run: str) -> dict[str, float]:
    from ultralytics import YOLO
    paths = sorted((ROOT / "tmp" / "yolo_synth" / "images" / "val").glob("*.jpg"))
    paths = random.Random(1).sample(paths, min(IMAGES, len(paths)))
    model = YOLO(str(ROOT / "tmp" / "yolo" / "runs" / run / "weights" / "best.pt"))
    found, there = Counter(), Counter()
    for start in range(0, len(paths), 16):
        batch = paths[start:start + 16]
        for path, result in zip(batch, model.predict([str(p) for p in batch], imgsz=896, conf=0.2, iou=0.55,
                                                     device="0", verbose=False)):
            height, width = result.orig_shape
            seen = list(zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()))
            for line in (path.parents[2] / "labels" / "val" / f"{path.stem}.txt").read_text().splitlines():
                cls, x, y, w, h = map(float, line.split())
                box = ((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
                name = model.names[int(cls)]
                there[name] += 1
                found[name] += any(c == cls and _iou(box, b) > 0.4 for b, c in seen)
    return {name: 100 * found[name] / there[name] for name in there} | {"ALL": 100 * found.total() / there.total()}


def main() -> int:
    before, after = map(recall, sys.argv[1:3])
    print(f"all units: {before['ALL']:.1f}% -> {after['ALL']:.1f}%")
    lost = sorted((after[n] - before[n], n) for n in before if after[n] < before[n] - LOST_POINTS)
    print(f"{len(lost)} classes down more than {LOST_POINTS} points")
    for _, name in lost:
        print(f"  {name}: {before[name]:.0f} -> {after[name]:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
