"""How detectors name every unit of the friendly match's last third, kept from training.

    python scripts/eval_friendly.py cr_detector_deploy cr_detector_hero

Names were checked by eye (data/friendly_checked.json); a unit that no reading
showed is missing there, so "over nothing" counts a few real units.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]

from build_friendly_dataset import CHECKED, OUT, frames_of, is_test, to_crop  # noqa: E402
from build_real_dataset import _iou  # noqa: E402
from brain.vision import NOT_A_UNIT, NOT_A_UNIT_EITHER, SPELL_CLASSES  # noqa: E402

CONF = 0.2


def score(run: str, part: str = "test") -> None:
    from ultralytics import YOLO
    checked = json.loads(CHECKED.read_text(encoding="utf-8"))
    frames = {f: u for f, u in frames_of(checked).items() if is_test(checked, f) == (part == "test")}
    model = YOLO(str(ROOT / "tmp" / "yolo" / "runs" / run / "weights" / "best.pt"))
    skip = set(NOT_A_UNIT) | set(NOT_A_UNIT_EITHER) | set(SPELL_CLASSES)
    totals, right, wrong, nothing = Counter(), Counter(), Counter(), Counter()
    paths = [str(OUT / "images" / part / f"friendly_{Path(f).stem}.jpg") for f in frames]
    for units, result in zip(frames.values(), model.predict(paths, imgsz=896, conf=CONF, iou=0.55, device="0", verbose=False, batch=8)):
        seen = sorted(zip(result.boxes.xyxy.tolist(), (model.names[int(c)] for c in result.boxes.cls), result.boxes.conf.tolist()),
                      key=lambda s: -s[2])
        boxes = [(name, to_crop(box), enemy) for name, box, enemy in units]
        for name, box, enemy in boxes:
            side = "enemy" if enemy else "ours"
            totals[side] += 1
            totals[name] += enemy
            best = next((s for s in seen if _iou(box, s[0]) >= 0.35), None)
            if best is not None and best[1] == name:
                right[side] += 1
                right[name] += enemy
            elif enemy:
                wrong[f"{name} -> {best[1] if best else 'missed'}"] += 1
        nothing.update(s[1] for s in seen if s[1] not in skip and all(_iou(s[0], b) < 0.1 for _n, b, _e in boxes))
    print(f"== {run}, {part}: {len(frames)} frames")
    print("  named right:", {k: f"{right[k]}/{totals[k]}" for k in totals if totals[k]})
    print("  wrong:", wrong.most_common(14))
    print("  over nothing:", nothing.total(), nothing.most_common(8))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        score(name)
