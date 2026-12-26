"""Detector training frames from public sources, in our framing (568x896).

* TV Royale matches (tmp/external/tv, chrisrca/clash-royale-tv-replays, MIT):
  real matches in 20 arenas, unlabelled. Our best detector labels them; a faint
  box counts only when the frame before or after is sure of the same unit there,
  and a unit that never moves is scenery. A second detector that knows more
  cards must agree: a frame where it is sure of a unit the first one missed or
  named otherwise is left out, or training would teach to ignore that unit.
* SudhishNeel's composed frames (tmp/external/sudhish, local use only: its
  licence is unclear): real arenas and real cut-outs with exact boxes, for the
  cards we never meet. Frames showing a unit we have no class for are left out.

    python scripts/build_external_dataset.py --weights RUN/weights/best.pt --second RUN2/weights/best.pt
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_real_dataset import FRAMING, _iou, class_ids, is_decor, yolo_line  # noqa: E402

EXTERNAL = ROOT / "tmp" / "external"
OUT = ROOT / "tmp" / "yolo_ext"
TV_CROP = (58, 217, 484, 819)           # of a 540x960 TV frame: towers land where ours do
HELD_OUT = ("arena_08", "arena_14", "arena_21")     # never trained on: to check the result by eye
SURE, FAINT, DOUBT = 0.35, 0.10, 0.25
MAX_DOUBTS = 1                          # unresolved likely units a kept frame may have
STILL_PX, STILL_SHARE = 8, 0.15
SECOND_SURE = 0.55
BATCH = 16


def supported(box, cls: int, neighbours) -> bool:
    """A neighbouring frame is sure of the same unit at the same place."""
    return any(c == cls and conf >= SURE and _iou(box, b) >= 0.3 for frame in neighbours for b, c, conf in frame)


def still_spots(frames: list, movers) -> set:
    """(class, x, y) cells where a unit that should walk stands in too many frames."""
    cells = Counter()
    for boxes in frames:
        cells.update({(cls, round((b[0] + b[2]) / 2 / STILL_PX), round((b[1] + b[3]) / 2 / STILL_PX))
                      for b, cls, conf in boxes if movers(cls)})
    return {cell for cell, count in cells.items() if count > STILL_SHARE * len(frames)}


def frame_labels(frames: list, i: int, still: set) -> list | None:
    """(class, box) to train on for frame `i`, or None when too much of it is in doubt."""
    neighbours = [frames[j] for j in (i - 1, i + 1) if 0 <= j < len(frames)]
    labels, doubts = [], 0
    for box, cls, conf in frames[i]:
        cx, cy = round((box[0] + box[2]) / 2 / STILL_PX), round((box[1] + box[3]) / 2 / STILL_PX)
        if any((cls, cx + dx, cy + dy) in still for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            continue
        if conf >= SURE or supported(box, cls, neighbours):
            labels.append((cls, box))
        elif conf >= DOUBT:
            doubts += 1
    return labels if len(labels) >= 2 and doubts <= MAX_DOUBTS else None


def agreed(labels: list, second: list) -> bool:
    """Every unit the second detector is sure of is labelled, under the same name."""
    return all(any(c == cls and _iou(box, b) >= 0.3 for c, b in labels)
               for box, cls, conf in second if conf >= SECOND_SURE)


def _boxes(result, names: dict, keep_class) -> list:
    found = zip(result.boxes.xyxy.tolist(), map(int, result.boxes.cls.tolist()), result.boxes.conf.tolist())
    return [(b, c, s) for b, c, s in found if keep_class(c) and not is_decor(names[c], b)]


def add_tv(model, second, names: dict, keep_class, out: Path, per_match: int, rng) -> Counter:
    import cv2
    totals = Counter()
    buildings = ("tower", "hut", "cannon", "tesla", "mortar", "x-bow", "tombstone", "furnace", "cage", "drill",
                 "collector")
    x0, y0, x1, y1 = TV_CROP
    for folder in sorted((EXTERNAL / "tv").iterdir()):
        if folder.name.startswith(HELD_OUT):
            continue
        paths, frames, checks = sorted(folder.glob("*.jpg")), [], []
        for start in range(0, len(paths), BATCH):
            crops = [cv2.resize(cv2.imread(str(p))[y0:y1, x0:x1], FRAMING, interpolation=cv2.INTER_CUBIC)
                     for p in paths[start:start + BATCH]]
            frames += [_boxes(r, names, keep_class) for r in model.predict(
                crops, imgsz=896, conf=FAINT, device="0", agnostic_nms=True, verbose=False)]
            checks += [_boxes(r, names, keep_class) for r in second.predict(
                crops, imgsz=640, conf=SECOND_SURE, device="0", agnostic_nms=True, verbose=False)]
        still = still_spots(frames, lambda c: not any(word in names[c] for word in buildings))
        kept = [(i, labels) for i in range(len(frames)) if (labels := frame_labels(frames, i, still)) is not None
                and agreed(labels, checks[i])]
        for i, labels in rng.sample(kept, min(per_match, len(kept))):
            crop = cv2.resize(cv2.imread(str(paths[i]))[y0:y1, x0:x1], FRAMING, interpolation=cv2.INTER_CUBIC)
            stem = f"tv_{folder.name}_{paths[i].stem}"
            cv2.imwrite(str(out / "images" / "train" / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / "train" / f"{stem}.txt").write_text("".join(yolo_line(c, b) for c, b in labels),
                                                                  encoding="utf-8")
            totals.update(frames=1, boxes=len(labels))
        print(f"{folder.name}: {len(kept)}/{len(frames)} usable, {len(still)} still spots", flush=True)
    return totals


def class_map(theirs: list[str], ours: dict) -> dict:
    """Their class index -> ours. An evolution or hero we do not know is its base card."""
    ids = {name: i for i, name in ours.items()}
    return {i: ids.get(n, ids.get(n.removesuffix("-evolution").removesuffix("-hero"))) for i, n in enumerate(theirs)}


def _their_names(schema) -> list[str]:
    def find(node):
        if isinstance(node, dict) and "names" in node:
            return node["names"]
        children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
        return next((r for child in children if (r := find(child))), None)
    names = find(json.loads(schema.metadata[b"huggingface"]))
    return [names[str(i)] for i in range(len(names))] if isinstance(names, dict) else names


def add_composed(names: dict, keep_class, out: Path, count: int, rng) -> Counter:
    import pyarrow.parquet as pq
    from PIL import Image
    files = sorted((EXTERNAL / "sudhish").glob("*.parquet"))
    totals = Counter()
    for path in files:
        parquet = pq.ParquetFile(path)
        mapping = class_map(_their_names(parquet.schema_arrow), names)
        share = count / len(files) / parquet.metadata.num_rows
        for batch in parquet.iter_batches(64):
            for row in batch.to_pylist():
                if rng.random() > share * 1.5:          # some are dropped below for unknown units
                    continue
                classes = [mapping[c] for c in row["objects"]["category"]]
                if None in classes:
                    totals["unknown unit"] += 1
                    continue
                lines = [yolo_line(c, b) for c, b in zip(classes, row["objects"]["bbox"]) if keep_class(c)]
                stem = f"sud_{row['image_id']}"
                Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(
                    out / "images" / "train" / f"{stem}.jpg", quality=92)
                (out / "labels" / "train" / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")
                totals.update(frames=1, boxes=len(lines))
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True, help="detector that labels the TV frames")
    parser.add_argument("--second", type=Path, required=True, help="detector that must agree")
    parser.add_argument("--per-match", type=int, default=180)
    parser.add_argument("--composed", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    from ultralytics import YOLO
    from brain.vision import NOT_A_UNIT, NOT_A_UNIT_EITHER, SPELL_CLASSES
    names, _ = class_ids()
    skip = (set(NOT_A_UNIT) | set(NOT_A_UNIT_EITHER)) - set(SPELL_CLASSES)
    keep_class = lambda c: names.get(c, "") not in skip  # noqa: E731
    if OUT.exists():
        shutil.rmtree(OUT)                              # this script's own output, rebuilt whole
    for kind in ("images", "labels"):
        (OUT / kind / "train").mkdir(parents=True)
    rng = random.Random(args.seed)
    print("composed", dict(add_composed(names, keep_class, OUT, args.composed, rng)), flush=True)
    print("tv", dict(add_tv(YOLO(str(args.weights)), YOLO(str(args.second)), names, keep_class, OUT, args.per_match, rng)), flush=True)
    real = ROOT / "tmp" / "yolo_ours2" / "images"
    (OUT / "data.yaml").write_text(
        f"path: {ROOT.as_posix()}\ntrain:\n  - {(real / 'train').as_posix()}\n"
        f"  - {(OUT / 'images' / 'train').as_posix()}\nval:\n  - {(real / 'val').as_posix()}\n"
        f"nc: {len(names)}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in sorted(names.items())), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
