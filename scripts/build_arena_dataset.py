"""Detector training set covering every card in every arena -> tmp/yolo_arenas.

Fine-tuning on our own matches made the detector forget the cards they lack
(see class_recall.py). This set keeps every card in front of it:

* composed: every sprite class with exact boxes, alone and in tight packs, over
  clean backgrounds of all 31 arenas (the median of a match's frames, from
  fetch_tv_arenas.py) and of our own; badges, clocks and texts painted over, as
  in a match;
* sudhish: SudhishNeel's composed frames, exact boxes too (local use only: its
  licence is unclear);
* ours, tv: the auto-labelled real frames, minus those where the detector that
  knows every card is sure of a unit their labels lack - they taught to ignore it.

    python scripts/build_arena_dataset.py --stage backgrounds|composed|sudhish|new|real|yaml
"""

from __future__ import annotations

import argparse
import io
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import synth_dataset as synth  # noqa: E402
from build_external_dataset import TV_CROP, _their_names, class_map  # noqa: E402
from build_real_dataset import yolo_line  # noqa: E402

OUT = ROOT / "tmp" / "yolo_arenas"
BACKGROUNDS = OUT / "backgrounds"
TV = ROOT / "tmp" / "external" / "tv_arenas"
LIVE = ROOT / "tmp" / "dataset" / "live"
HELPER = ROOT / "tmp" / "yolo" / "runs" / "cr_detector_y26" / "weights" / "best.pt"
W, H = synth.W, synth.H
MIN_FRAMES = 12                      # fewer do not wipe the units out of a median
# Cards that come in numbers: how many stand together.
PACKS = {"royal-hog": (3, 4), "barbarian": (3, 5), "skeleton": (3, 14), "minion": (3, 6), "goblin": (3, 4),
         "spear-goblin": (3, 4), "bat": (3, 5), "archer": (2, 2), "guard": (3, 3), "royal-recruit": (3, 6),
         "wall-breaker": (2, 2), "elite-barbarian": (2, 2), "skeleton-dragon": (2, 2), "zappy": (3, 3),
         "skeleton-evolution": (3, 8), "barbarian-evolution": (3, 5), "bat-evolution": (3, 5),
         "royal-recruit-evolution": (3, 6), "wall-breaker-evolution": (2, 2), "rascal-girl": (2, 2)}
PACK_SHARE = 0.75                    # of the images hold one or two packs
SPREAD = 0.75                        # distance in a pack, in sprite widths
OVERLAYS = ("clock", "elixir", "big-text", "small-text")
OVERLAY_SHARE = 0.35
MIN_VISIBLE = 0.35
SURE_HELPER, SAME_PLACE = 0.5, 0.3


# ------------------------------------------------------------- backgrounds

def median(paths: list[Path], cut) -> Image.Image:
    paths = paths[:: max(1, len(paths) // 45)]
    return Image.fromarray(np.median(np.stack([np.asarray(cut(Image.open(p).convert("RGB")).resize((W, H)))
                                               for p in paths]), axis=0).astype(np.uint8))


def _background(job) -> str:
    folder, ours = job
    paths = sorted(folder.glob("*.jpg"))
    if len(paths) < MIN_FRAMES:
        return f"{folder.name}: only {len(paths)} frames"
    cut = synth.to_dataset_frame if ours else (lambda image: image.crop(TV_CROP))
    median(paths, cut).save(BACKGROUNDS / f"{'own' if ours else 'tv'}_{folder.name}.png")
    return ""


def backgrounds() -> None:
    BACKGROUNDS.mkdir(parents=True, exist_ok=True)
    jobs = [(f, False) for f in sorted(TV.iterdir())]
    live = sorted(LIVE.iterdir())
    jobs += [(f, True) for f in live[-6:] + live[:: max(1, len(live) // 6)][:6]]
    with ProcessPoolExecutor(8) as pool:
        print([note for note in pool.map(_background, jobs) if note])
    print(len(list(BACKGROUNDS.glob("*.png"))), "backgrounds")


# ---------------------------------------------------------------- composed

def place(sprites, rng) -> list[tuple]:
    """[(name, sprite, x, y)]: single units of any class, and packs."""
    items = []
    for _ in range(rng.randint(3, 12)):
        name = rng.choice(list(sprites))
        sprite = synth._jitter(rng.choice(sprites[name]), rng)
        items.append((name, sprite, rng.randint(-sprite.width // 4, W - 3 * sprite.width // 4),
                      rng.randint(30, max(31, H - sprite.height))))
    if rng.random() < PACK_SHARE:
        for name in rng.sample([n for n in PACKS if n in sprites], rng.randint(1, 2)):
            cx, cy = rng.randint(50, W - 50), rng.randint(110, H - 90)
            for _ in range(rng.randint(*PACKS[name])):
                sprite = synth._jitter(rng.choice(sprites[name]), rng)
                reach = SPREAD * (1.6 if name.startswith("skeleton") else 1.0)
                items.append((name, sprite, round(cx + rng.uniform(-reach, reach) * sprite.width - sprite.width / 2),
                              round(cy + rng.uniform(-reach, reach) * sprite.height - sprite.height / 2)))
    return items


def _paste(canvas, owner, sprite, x, y, index) -> int:
    """Paint `sprite` and mark its pixels as `index`; returns how many it has."""
    alpha = np.asarray(sprite)[:, :, 3] > 40
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + sprite.width), min(H, y + sprite.height)
    if x1 <= x0 or y1 <= y0:
        return 0
    canvas.paste(sprite, (x, y), sprite)
    owner[y0:y1, x0:x1][alpha[y0 - y:y1 - y, x0 - x:x1 - x]] = index
    return int(alpha.sum())


def compose(background, sprites, badges, overlays, class_id, rng):
    canvas, owner = background.copy(), np.full((H, W), -1, np.int32)
    areas = []
    for index, (name, sprite, x, y) in enumerate(sorted(place(sprites, rng), key=lambda i: i[3] + i[1].height)):
        areas.append((name, _paste(canvas, owner, sprite, x, y, index)))
        if rng.random() < 0.7:
            badge = rng.choice(badges)
            _paste(canvas, owner, badge, x + (sprite.width - badge.width) // 2, y - badge.height - rng.randint(0, 5), -2)
    if rng.random() < OVERLAY_SHARE:
        for _ in range(rng.randint(1, 2)):
            over = rng.choice(overlays)
            _paste(canvas, owner, over, rng.randint(0, W - 20), rng.randint(60, H - 40), -2)
    lines = []
    for index, (name, area) in enumerate(areas):
        ys, xs = np.nonzero(owner == index)
        if area and len(xs) >= MIN_VISIBLE * area:
            lines.append(yolo_line(class_id[name], (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
    return canvas, lines


_SHARED: dict = {}


def _load(split_out: str) -> None:
    names = synth.class_names()
    cut = lambda kinds: [Image.open(p).convert("RGBA") for k in kinds for p in sorted((synth.SEGMENTS / k).glob("*.png"))]  # noqa: E731
    _SHARED.update(sprites=synth.load_sprites(names), ids={n: i for i, n in enumerate(names)},
                   badges=cut(("bar-level", "bar")), overlays=cut(OVERLAYS), out=Path(split_out),
                   scenes=[Image.open(p).convert("RGB") for p in sorted(BACKGROUNDS.glob("*.png"))]
                   + synth.load_backgrounds(ROOT / "tmp" / "yolo_synth" / "backgrounds")[1])


def _write(i: int) -> int:
    rng = random.Random(90_000 + i)
    image, lines = compose(rng.choice(_SHARED["scenes"]), _SHARED["sprites"], _SHARED["badges"], _SHARED["overlays"],
                           _SHARED["ids"], rng)
    image.save(_SHARED["out"] / "images" / "train" / f"arena_{i:05d}.jpg", quality=rng.randint(80, 95))
    (_SHARED["out"] / "labels" / "train" / f"arena_{i:05d}.txt").write_text("".join(lines), encoding="utf-8")
    return len(lines)


def composed(count: int) -> None:
    with ProcessPoolExecutor(8, initializer=_load, initargs=(str(OUT),)) as pool:
        print(count, "composed,", sum(pool.map(_write, range(count), chunksize=50)), "boxes")


# ----------------------------------------------------------------- sudhish

def card_names() -> list[str]:
    """The detector's classes, the newer cards in the spare places."""
    from brain.vision import NEW_CARDS
    places = {old: new for new, old in NEW_CARDS.items()}
    return [places.get(name, name) for name in synth.class_names()]


def _sudhish(job) -> Counter:
    import pyarrow.parquet as pq
    from brain.vision import NEW_CARDS
    path, count, new_only = job
    ids, totals, rng = {n: i for i, n in enumerate(card_names())}, Counter(), random.Random(path.name)
    parquet = pq.ParquetFile(path)
    theirs = _their_names(parquet.schema_arrow)
    mapping = class_map(theirs, {i: n for n, i in ids.items()})
    mapping.update({i: -1 for i, name in enumerate(theirs) if name in synth.NOT_LABELLED})
    fresh = {ids[n] for n in NEW_CARDS}
    share = (3 if new_only else 1) * count / parquet.metadata.num_rows
    for batch in parquet.iter_batches(64):
        for row in batch.to_pylist():
            if rng.random() > share * 1.5 or totals["frames"] >= count:
                continue
            classes = [mapping[c] for c in row["objects"]["category"]]
            if None in classes:                    # a card we have no class for: do not teach to ignore it
                totals["unknown unit"] += 1
                continue
            if new_only and not fresh.intersection(classes):
                continue
            lines = [yolo_line(c, b) for c, b in zip(classes, row["objects"]["bbox"]) if c != -1]
            stem = f"{'new' if new_only else 'sud'}_{path.stem[6:].split('-of')[0]}_{row['image_id']}"
            Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(OUT / "images" / "train" / f"{stem}.jpg", quality=92)
            (OUT / "labels" / "train" / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")
            totals.update(frames=1, boxes=len(lines))
    return totals


def sudhish(count: int, new_only: bool = False) -> None:
    """`new_only`: frames showing a card of brain.vision.NEW_CARDS."""
    files = sorted((ROOT / "tmp" / "external" / "sudhish").glob("*.parquet"))
    with ProcessPoolExecutor(6) as pool:
        print("sudhish", "new cards" if new_only else "", dict(sum(pool.map(_sudhish, [(f, count // len(files), new_only) for f in files]), Counter())))


# -------------------------------------------------------------------- real

def real() -> None:
    """Hard-link the auto-labelled real frames whose labels miss nothing."""
    from ultralytics import YOLO
    model = YOLO(str(HELPER))
    skip = {i for i, n in model.names.items() if n in synth.NOT_LABELLED}
    sources = [("ours", ROOT / "tmp" / "yolo_ours2", "*.jpg"), ("tv", ROOT / "tmp" / "yolo_ext", "tv_*.jpg")]
    for kind, base, pattern in sources:
        kept, ignored = 0, Counter()
        paths = sorted((base / "images" / "train").glob(pattern))
        for start in range(0, len(paths), 32):
            batch = paths[start:start + 32]
            for path, result in zip(batch, model.predict([str(p) for p in batch], imgsz=896, conf=SURE_HELPER,
                                                         device="0", verbose=False)):
                label = base / "labels" / "train" / f"{path.stem}.txt"
                rows = np.array([line.split()[1:5] for line in label.read_text().splitlines()], float).reshape(-1, 4)
                missed = [result.names[int(c)] for (x0, y0, x1, y1), c in
                          zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()) if int(c) not in skip
                          and not _labelled((x0 / W, y0 / H, x1 / W, y1 / H), rows)]
                if missed:
                    ignored.update(set(missed))
                    continue
                kept += 1
                for source, folder in ((path, "images"), (label, "labels")):
                    target = OUT / folder / "train" / f"{kind}_{source.name}"
                    if not target.exists():
                        os.link(source, target)
        print(f"{kind}: {kept}/{len(paths)} kept; units their labels ignored: {ignored.most_common(12)}", flush=True)


def _labelled(box, rows) -> bool:
    if not len(rows):
        return False
    low, high = rows[:, :2] - rows[:, 2:] / 2, rows[:, :2] + rows[:, 2:] / 2
    inter = (np.minimum(high, box[2:]) - np.maximum(low, box[:2])).clip(0).prod(1)
    small = np.minimum(rows[:, 2:].prod(1), (box[2] - box[0]) * (box[3] - box[1]))
    return bool((inter / np.maximum(small, 1e-9) > SAME_PLACE).any())


def data_yaml(parts: list[str]) -> None:
    """`parts`: which frames to train on - composed, sudhish, new, tv, ours, plates."""
    names = card_names()
    prefix = {"composed": "arena_", "sudhish": "sud_", "new": "new_", "tv": "tv_", "ours": "ours_"}
    chosen = [p for part in parts if part in prefix for p in (OUT / "images" / "train").glob(prefix[part] + "*.jpg")]
    if "plates" in parts:
        chosen += (ROOT / "tmp" / "yolo_plates" / "images" / "train").glob("*.jpg")
    (OUT / "train.txt").write_text("".join(f"{p.as_posix()}\n" for p in sorted(chosen)), encoding="utf-8")
    val = [ROOT / "tmp" / "yolo_ours2" / "images" / "val", ROOT / "tmp" / "yolo_synth" / "images" / "val"]
    (OUT / "data.yaml").write_text(
        f"path: {ROOT.as_posix()}\ntrain: {(OUT / 'train.txt').as_posix()}\nval:\n"
        + "".join(f"  - {v.as_posix()}\n" for v in val) + f"nc: {len(names)}\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")
    print(len(chosen), "frames:", Counter(p.name.split("_")[0] for p in chosen))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("backgrounds", "composed", "sudhish", "new", "real", "yaml"), required=True)
    parser.add_argument("--count", type=int, default=7000)
    parser.add_argument("--parts", nargs="*", default=["composed", "sudhish", "new", "tv", "plates"])
    args = parser.parse_args()
    for kind in ("images", "labels"):
        (OUT / kind / "train").mkdir(parents=True, exist_ok=True)
    {"backgrounds": backgrounds, "composed": lambda: composed(args.count), "sudhish": lambda: sudhish(args.count),
     "new": lambda: sudhish(args.count, new_only=True), "real": real,
     "yaml": lambda: data_yaml(args.parts)}[args.stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
