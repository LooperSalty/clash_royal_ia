"""Read the board with the trained detector instead of the upstream one.

The upstream BuildABot detector is what the bot has always played on, and its
mistakes are documented: spell particles filed as Bats, and a card classifier
unstable enough to report Ice Spirit as 26.5% of plays when the ceiling is 20%.
The detector trained here scores 0.949 precision / 0.926 recall / 0.959 mAP50
over 201 classes, and 0.973 on hog-rider specifically.

Two things had to be solved to make it usable as perception rather than as an
overlay.

**Whose unit is it.** The detector was trained with the dataset's side column
dropped, so it says "musketeer" and not whose. Guessing does not work - measured
over 3,150 val boxes, a blue-vs-red colour rule gets 66.7% overall but **52.8%**
on units in our own half, which is a coin flip in the only situation where the
answer changes the play. `scripts/train_side_classifier.py` trains a small
specialist on ~93k labelled crops instead; this module loads it and abstains
when it is missing rather than inventing a side.

**Where the unit is standing.** `arena.to_pixels` is calibrated against a
1080x1920 frame for placing taps, so inverting it converts a box back to a tile.
A sprite's ground position is the bottom-centre of its box, not the centre.

Everything else in the state - cards, elixir, tower HP, screen - still comes
from upstream. This replaces unit perception only.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from . import arena
from .plates import life_left, red_plates, wearers
from .sudhish_classes import SUDHISH_TO_OURS, SUDHISH_WEIGHTS

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "tmp" / "yolo" / "runs"
# Trained on our own recorded matches (scripts/train_side_ours.py): 94% of
# sides right on the checked frames against 84% for the one trained on the
# published dataset, which stays the fallback.
SIDE_MODEL_OURS = ROOT / "tmp" / "yolo" / "side_classifier_ours48.pt"
SIDE_MODEL = (SIDE_MODEL_OURS if SIDE_MODEL_OURS.exists()
              else ROOT / "tmp" / "yolo" / "side_classifier.pt")

# Scenery, UI and towers. The brain wants troops and buildings; a `tower-bar`
# in the enemy list would be read as a threat standing on our tower.
NOT_A_UNIT = frozenset({
    "king-tower", "queen-tower", "king-tower-bar", "tower-bar", "cannoneer-tower",
    "bar", "bar-level", "text", "dirt", "clock", "emote", "elixir", "blood",
    "ruins", "background", "skeleton-king-bar", "tower", "king-level",
    "small-text", "big-text", "arrow",
})

# Spells and the padding classes the dataset ships. Not units, and listed
# rather than left to fall through, so that "this class resolves to nothing"
# means "a card we cannot see" and can be reported as the fault it is.
NOT_A_UNIT_EITHER = frozenset(
    {f"pad_{n}" for n in range(45)} | {"pad_belong", "selected",
     "evolution-symbol", "arrows", "axe", "bomb", "clone", "earthquake",
     "fireball", "freeze", "goblin-ball", "graveyard", "goblin-barrel",
     "lightning", "mirror", "poison", "rage", "rocket", "royal-delivery",
     "the-log", "tesla-evolution-shock", "tornado", "zap", "zap-evolution",
     "dagger-duchess-tower-bar", "void", "goblin-curse"})

# Spell classes the detector draws a box around. Not units, but worth keeping:
# an opponent's spell is elixir they spent, and nothing else shows it.
# Boxes of one name overlapping more than this are one unit. At 0.7 one Baby
# Dragon in four decisions was two; 0.55 finds as many of the checked units with
# a third of the ghosts (set1 3.2 -> 1.2%, set2_ice 3.9 -> 1.4%, 2026-12-26).
NMS_IOU = 0.55

# Fine-tuning on our own matches made the detector forget cards they lack
# (2026-12-26: Royal Hogs 97 -> 48% found, 28 classes down over 15 points; a
# match lost to hogs it never saw). The detector it came from still knows them
# all: it runs beside and fills the gaps, only where it is sure.
HELPER_CONF = 0.5
# Two names on boxes overlapping this much are one unit read twice: the surer one stays.
TWO_NAMES_IOU = 0.7
# Cards the published class list lacks, in the spare places it ends with ("pad_0"...).
NEW_CARDS = {
    "rune-giant": "pad_0", "goblin-machine": "pad_1", "goblinstein": "pad_2", "berserker": "pad_3",
    "minion-giant": "pad_4", "suspicious-bush": "pad_5", "spirit-empress": "pad_6", "goblin-demolisher": "pad_7",
    "ronin": "pad_8", "void": "pad_9", "goblin-curse": "pad_10",
}
HELPER_OVERLAP = 0.4

# Under a red level plate stands an enemy for sure: there, and only there, the
# detector's faint guesses are believed (brain/plates.py). A plate over nothing at
# all, right beside units that come in packs, is one more of them.
FAINT_CONF = 0.04
# What such a unit is worth afterwards: real, but its name is a guess, so it stays
# under native_perception.SURE_CONF and has to last a few frames.
PLATE_CONF = 0.45
PACKED = frozenset({"royal_hog", "barbarian", "skeleton", "minion", "goblin", "spear_goblin", "bat", "archer",
                    "guard", "royal_recruit", "elite_barbarian", "wall_breaker", "skeleton_dragon", "zappy"})
PACK_REACH = 1.8                 # in box sizes

SPELL_CLASSES = frozenset({
    "arrows", "fireball", "zap", "zap-evolution", "the-log", "rocket", "poison",
    "freeze", "lightning", "earthquake", "tornado", "giant-snowball", "rage",
    "barbarian-barrel", "goblin-barrel", "skeleton-barrel", "graveyard", "clone",
    "mirror", "void", "goblin-curse"})

# One card is two detector classes: the split stages of an Elixir Golem, and
# a Phoenix before and after it reforms.
CLASS_ALIASES = {
    "elixirgolembig": "elixirgolem", "elixirgolemmid": "elixirgolem",
    "phoenixbig": "phoenix",
}

# Cards the vendored unit table does not carry.
#
# `clashroyalebuildabot`'s NAME2UNIT holds 97 units; the detector knows 201
# classes. Everything added to the game after that table was written is
# therefore detected and then dropped, in two places - here and again in
# `apply` - with no log line and no counter. A Goblin Giant at 0.92 confidence
# standing next to our own Cannon went through both on 2026-08-31 and the
# policy saw an empty lane.
#
# Editing the vendored package would put the fix somewhere a re-vendor throws
# it away, so the extras live here and are merged over it.
EXTRA_UNITS = (
    # name, category, what it attacks, how it moves
    ("goblin_giant",         "TROOP",    "BUILDINGS", "GROUND"),
    ("elixir_golem",         "TROOP",    "BUILDINGS", "GROUND"),
    ("phoenix",              "TROOP",    "ALL",       "AIR"),
    ("goblin_brawler",       "TROOP",    "GROUND",    "GROUND"),
    ("skeleton_barrel",      "TROOP",    "BUILDINGS", "AIR"),
    ("barbarian_barrel",     "TROOP",    "GROUND",    "GROUND"),
    ("dagger_duchess_tower", "BUILDING", "ALL",       "GROUND"),
    ("minion_giant",         "TROOP",    "BUILDINGS", "AIR"),
    # Cards of 2025-2026, in the detector since cr_detector_cards.
    ("rune_giant",           "TROOP",    "BUILDINGS", "GROUND"),
    ("goblin_machine",       "TROOP",    "ALL",       "GROUND"),
    ("goblinstein",          "TROOP",    "ALL",       "GROUND"),
    ("berserker",            "TROOP",    "GROUND",    "GROUND"),
    ("suspicious_bush",      "TROOP",    "BUILDINGS", "GROUND"),
    ("spirit_empress",       "TROOP",    "ALL",       "AIR"),
    ("goblin_demolisher",    "TROOP",    "GROUND",    "GROUND"),
    ("ronin",                "TROOP",    "GROUND",    "GROUND"),
)


def _extra_units() -> dict:
    """`EXTRA_UNITS` as real `Unit` objects, keyed the way `_key` matches."""
    from clashroyalebuildabot.namespaces.units import (Target, Transport, Unit,
                                                       UnitCategory)
    built = {}
    for name, category, target, transport in EXTRA_UNITS:
        built[name] = Unit(name=name,
                           category=getattr(UnitCategory, category),
                           target=getattr(Target, target),
                           transport=getattr(Transport, transport))
    return built

# The frame the tap calibration in `arena` was measured against.
CALIBRATED_W, CALIBRATED_H = 1080, 1920


def _key(name: str) -> str:
    """Normalise a class name for matching across naming conventions.

    The dataset writes `mini-pekka` and `hog-rider`; BuildABot writes
    `minipekka` and `hog_rider`. Stripping every non-alphanumeric character
    makes both sides comparable without a hand-written table.
    """
    name = re.sub(r"-(evolution|evolution-symbol|symbol|skill|projectile)$", "", name)
    return re.sub(r"[^a-z0-9]", "", name.lower())


@dataclass(frozen=True)
class Seen:
    name: str
    tile_x: float
    tile_y: float
    confidence: float
    side: int                    # 0 = ours, 1 = theirs
    side_confidence: float
    # Pixel box (x1, y1, x2, y2) in the frame given to `detect`, for anything
    # that wants to draw what was seen rather than the tile it maps to.
    box: tuple = ()
    # Share of its life left when its health bar was read (brain/plates.py).
    life: Optional[float] = None
    # It wears a level plate: every enemy does, ours once they are hurt.
    plate: Optional[bool] = None


class SideClassifier:
    """Tiny CNN that answers ally-or-enemy for one cropped unit."""

    def __init__(self, path: Path = SIDE_MODEL, device: str = "cuda"):
        self.path = Path(path)
        self.ready = False
        self.accuracy = 0.0
        self.crop = 32
        # Share of the box added around it before the resize, (left, top,
        # right, bottom): the checkpoint says how it was trained (the classifier
        # trained on our recordings reaches up to the HP bar and level badge).
        self.pad = (0.125, 0.125, 0.125, 0.125)
        self._model = None
        self._device = device
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            import torch
            from scripts.train_side_classifier import build_model
        except Exception:
            try:
                import torch
                import sys
                sys.path.insert(0, str(ROOT / "scripts"))
                from train_side_classifier import build_model
            except Exception:
                return
        try:
            blob = torch.load(self.path, map_location="cpu", weights_only=False)
            model = build_model()
            model.load_state_dict(blob["state_dict"])
            device = self._device if torch.cuda.is_available() else "cpu"
            self._model = model.to(device).eval()
            self._device = device
            self.crop = int(blob.get("crop", 32))
            self.pad = tuple(blob.get("pad", self.pad))
            self.accuracy = float(blob.get("accuracy", 0.0))
            self.ready = True
        except Exception:
            self._model = None

    def classify(self, crops: Sequence[np.ndarray]) -> List[Tuple[int, float]]:
        if not self.ready or not crops:
            return [(1, 0.0)] * len(crops)
        import torch

        batch = np.stack(crops).astype(np.float32) / 255.0
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self._device)
        with torch.no_grad():
            probabilities = torch.softmax(self._model(tensor), dim=1)
            confidence, predicted = probabilities.max(1)
        return list(zip(predicted.tolist(), confidence.tolist()))


def _resize(pixels: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """RGB array resized to (width, height): OpenCV when present, PIL otherwise.

    Measured on the checked frames of scripts/truth_set.py (2026-11-06): a
    detection fell from 24 to 19 ms a frame with OpenCV, and area averaging
    when shrinking matched them slightly better than PIL's bilinear (names
    96% right instead of 92%, sides 96% instead of 94%).
    """
    try:
        import cv2
    except ImportError:
        return np.asarray(Image.fromarray(np.ascontiguousarray(pixels)).resize(size, Image.BILINEAR))
    shrinking = size[0] < pixels.shape[1] or size[1] < pixels.shape[0]
    return cv2.resize(np.ascontiguousarray(pixels), size,
                      interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


NO_BADGE_SURE = 0.80            # an "enemy" without a level plate needs the classifier this sure


def load_framing(weights: Optional[Path]) -> Optional[dict]:
    """The crop a checkpoint was trained on, from `framing.json` in its run folder.

    The synthetic-data detector (scripts/synth_dataset.py) is trained on the
    window ARENA_CROP of our frame scaled to the dataset's 568x896; fed the
    whole 1080x1920 frame it sees every unit at the wrong scale. No file: the
    checkpoint was trained on whole frames.
    """
    if weights is None:
        return None
    path = Path(weights).parent.parent / "framing.json"
    if not path.is_file():
        return None
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"arena_crop": tuple(int(v) for v in data["arena_crop"]),
            "crop_size": tuple(int(v) for v in data["crop_size"]),
            "imgsz": int(data.get("imgsz", 640))}


def crop_to_frame(xyxy: np.ndarray, crop: Tuple[int, int, int, int],
                  size: Tuple[int, int]) -> np.ndarray:
    """Boxes predicted on the resized crop, back in frame pixels."""
    x0, y0, x1, y1 = crop
    width, height = size
    out = np.asarray(xyxy, dtype=float).copy()
    out[:, [0, 2]] = x0 + out[:, [0, 2]] * (x1 - x0) / width
    out[:, [1, 3]] = y0 + out[:, [1, 3]] * (y1 - y0) / height
    return out


def resolve_weights(explicit: Optional[Path] = None) -> Optional[Path]:
    """`explicit`, else the run named in RUNS/chosen.txt, else the newest best.pt.

    chosen.txt pins the detector that won on the checked frames, so a run
    still training (or one that lost) is never picked up just for being newer.
    """
    if explicit:
        return explicit if explicit.exists() else None
    if os.environ.get("HASTYCR_DETECTOR") == "sudhish":
        # Asked for by name: missing weights is an error, not a fallback.
        return SUDHISH_WEIGHTS if SUDHISH_WEIGHTS.exists() else None
    chosen = RUNS / "chosen.txt"
    if chosen.exists():
        pinned = RUNS / chosen.read_text(encoding="utf-8").strip() / "weights" / "best.pt"
        if pinned.exists():
            return pinned
    found = list(RUNS.glob("*/weights/best.pt"))
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def one_name(rows: np.ndarray) -> np.ndarray:
    """`rows` without the second, less sure name of a unit (the NMS only compares equal names)."""
    kept: list = []
    for row in rows[np.argsort(-rows[:, 4])] if len(rows) else rows:
        if kept:
            others = np.array(kept)
            inter = (np.minimum(others[:, 2:4], row[2:4]) - np.maximum(others[:, :2], row[:2])).clip(0).prod(1)
            areas = (others[:, 2:4] - others[:, :2]).prod(1) + (row[2] - row[0]) * (row[3] - row[1])
            if (inter / np.maximum(areas - inter, 1e-6) >= TWO_NAMES_IOU).any():
                continue
        kept.append(row)
    return np.array(kept, np.float32).reshape(-1, 6)


def fill_gaps(main: np.ndarray, helper: np.ndarray) -> np.ndarray:
    """`main` boxes plus the `helper` ones standing where `main` saw nothing.

    Rows are (x1, y1, x2, y2, confidence, class). Overlap is the share of the
    smaller box, so a helper box inside one box drawn over a pack is no gap.
    """
    if not len(helper) or not len(main):
        return helper if not len(main) else main
    size = (np.minimum(helper[:, None, 2:4], main[None, :, 2:4])
            - np.maximum(helper[:, None, :2], main[None, :, :2])).clip(0).prod(2)
    area = [(rows[:, 2:4] - rows[:, :2]).prod(1) for rows in (helper, main)]
    share = size / np.maximum(np.minimum(area[0][:, None], area[1][None]), 1e-6)
    return np.concatenate([main, helper[share.max(1) < HELPER_OVERLAP]])


class YoloVision:
    """Detect units, decide whose they are, and place them on the grid."""

    def __init__(self, weights: Optional[Path] = None, confidence: float = 0.40,
                 imgsz: int = 640, device: str = "0", max_units: int = 80,
                 side_floor: float = 0.55, side_model: Optional[Path] = None,
                 nms_iou: float = NMS_IOU, helper: Optional[Path] = None):
        self.helper_weights = helper
        self.weights = resolve_weights(weights)
        self.confidence = confidence
        self.framing = load_framing(self.weights)
        self.imgsz = self.framing["imgsz"] if self.framing else imgsz
        self.device = device
        self.max_units = max_units
        self.side_floor = side_floor
        # Boxes overlapping more than this are one unit to the NMS. Raising it
        # for packs (the user saw 2-3 Barbarians of 5) found no more of them on
        # the checked frames - 0.85 and 0.95 only added duplicates - so the
        # misses are the detector's, not the NMS's.
        self.nms_iou = nms_iou

        self.ready = False
        self.error = ""
        self.frames = 0
        self.detect_ms = 0.0
        self.last_counts = (0, 0)
        # Detector classes with no units.json entry: cards the
        # brain is blind to. Empty is the only acceptable value.
        self.unresolved: dict = {}
        self.last_spells: list = []

        self._model = self._helper = None
        self._foreign: List[int] = []    # classes the helper names otherwise
        self._names: Dict[int, str] = {}
        self._units = {}
        self.sides = SideClassifier(side_model or SIDE_MODEL)
        self._load()

    def _load(self) -> None:
        if self.weights is None:
            self.error = "no detector checkpoint found"
            return
        try:
            from ultralytics import YOLO
            from clashroyalebuildabot.namespaces.units import NAME2UNIT
        except Exception as exc:
            self.error = f"import failed: {type(exc).__name__}: {exc}"
            return
        try:
            self._model = YOLO(str(self.weights))
            self._names = dict(self._model.names)
            if self.helper_weights is not None:
                self._helper = YOLO(str(self.helper_weights))
                # Newer cards sit in places the helper never learned: its say
                # there means nothing, everywhere else both must agree.
                theirs = dict(self._helper.names)
                self._foreign = [i for i, name in self._names.items() if theirs.get(i) != name]
                if len(theirs) != len(self._names) or len(self._foreign) > len(NEW_CARDS):
                    raise ValueError("the helper detector does not name the same classes")
            if Path(self.weights).resolve() == SUDHISH_WEIGHTS:
                self._names = {i: SUDHISH_TO_OURS.get(n, n) or ""
                               for i, n in self._names.items()}
        except Exception as exc:
            self.error = f"load failed: {type(exc).__name__}: {exc}"
            return
        # Reuse upstream's unit registry rather than a private table: it carries
        # category/target/transport, and `BOOK.is_air` is keyed on these names.
        units = dict(NAME2UNIT)
        units.update(_extra_units())
        self._units = {_key(unit.name): unit for unit in units.values()}
        self.ready = True

    # ------------------------------------------------------------- geometry

    @staticmethod
    def _to_tile(px: float, py: float, width: int, height: int) -> Tuple[float, float]:
        """Pixel on the frame -> BuildABot's bottom-up tile coordinates."""
        px = px * CALIBRATED_W / max(1, width)
        py = py * CALIBRATED_H / max(1, height)
        grid_x = (px - arena._X0) / arena._XS
        grid_y = (py - arena._Y0) / arena._YS
        # `arena.to_grid` is `31 - tile_y`, so inverting gives tile_y here.
        return grid_x, 31.0 - grid_y

    # ---------------------------------------------------------------- detect

    def _named(self, rows: np.ndarray, width: int, height: int) -> Tuple[list, list]:
        """(units, spells) of detector rows, boxes in frame pixels."""
        xyxy, keep, spells = rows[:, :4], [], []
        if self.framing and len(rows):
            xyxy = crop_to_frame(xyxy, self.framing["arena_crop"], self.framing["crop_size"])
        for (x1, y1, x2, y2), confidence, cls in zip(xyxy, rows[:, 4], rows[:, 5].astype(int)):
            raw = self._names.get(int(cls), "")
            if raw in SPELL_CLASSES:
                tile_x, tile_y = self._to_tile((x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height)
                spells.append((raw.replace("-", "_"), tile_x, tile_y, float(confidence),
                               (int(x1), int(y1), int(x2), int(y2))))
                continue
            if not raw or raw in NOT_A_UNIT:  # "" = dropped in translation
                continue
            key = _key(raw)
            unit = self._units.get(CLASS_ALIASES.get(key, key))
            if unit is None:
                # Silence here cost a match. A Goblin Giant was detected at
                # 0.92 confidence standing next to our own Cannon and thrown
                # away, because `goblin-giant` had no entry in units.json -
                # and 78 of the model's 201 classes were in that state. The
                # policy saw an empty lane and held. Anything the detector can
                # name and this cannot resolve is a card we are blind to, so
                # it is counted and reported once rather than dropped.
                if raw not in NOT_A_UNIT_EITHER:
                    self.unresolved[raw] = self.unresolved.get(raw, 0) + 1
                continue
            # A sprite stands at the bottom-centre of its box; the box centre
            # sits somewhere around its chest and reads a tile too far forward.
            tile_x, tile_y = self._to_tile((x1 + x2) / 2.0, y2, width, height)
            keep.append((unit.name, tile_x, tile_y, float(confidence),
                         (int(x1), int(y1), int(x2), int(y2))))
        return keep, spells

    def _under_plates(self, orphans, keep, enemies, faint, width: int, height: int) -> list:
        """The enemies standing under level plates no detected unit wears.

        `keep`: every unit found so far, `enemies`: those that wear a plate.
        """
        added = []
        faint = sorted((unit for unit in faint if self._stands_apart(unit[4], keep)), key=lambda unit: -unit[3])
        scale = width / 1080
        for plate in orphans:
            guess = next((unit for unit in faint if wearers([plate], [unit[4]], scale)
                          and self._stands_apart(unit[4], added)), None)
            if guess is None:
                guess = self._one_more(plate, enemies + added, width, height)
            if guess is not None:
                added.append((*guess[:3], PLATE_CONF, guess[4]))
        return added

    @staticmethod
    def _stands_apart(box, units) -> bool:
        if not units:
            return True
        row = np.array([[*box, 1.0, 0.0]], np.float32)
        others = np.array([[*unit[4], 1.0, 0.0] for unit in units], np.float32)
        return len(fill_gaps(others, row)) > len(others)

    def _one_more(self, plate, units, width: int, height: int):
        """The pack beside `plate` has one more member under it, or None."""
        x, y, w, h = plate
        near = []
        for name, _x, _y, _confidence, (x1, y1, x2, y2) in units:
            size = max(x2 - x1, y2 - y1)
            away = max(abs((x1 + x2) / 2 - x - w / 2), abs(y1 - y - h))
            if name in PACKED and away <= PACK_REACH * size:
                near.append((away, name, x2 - x1, y2 - y1))
        if not near:
            return None
        _, name, box_w, box_h = min(near)
        left, top = int(x + w / 2 - 0.4 * box_w), int(y + h)
        box = (left, top, left + box_w, top + box_h)
        return (name, *self._to_tile((box[0] + box[2]) / 2.0, box[3], width, height), PLATE_CONF, box)

    def _predict(self, model, source: np.ndarray, confidence: float) -> np.ndarray:
        """Rows of (x1, y1, x2, y2, confidence, class) on `source`."""
        boxes = model.predict(source[:, :, ::-1], imgsz=self.imgsz, conf=confidence, device=self.device,
                              verbose=False, max_det=self.max_units, iou=self.nms_iou)[0].boxes
        return np.zeros((0, 6), np.float32) if boxes is None else boxes.data[:, :6].cpu().numpy()

    def detect(self, frame) -> Tuple[List[Seen], List[Seen]]:
        """Return (ours, theirs) for one PIL frame."""
        if not self.ready:
            return [], []
        started = time.perf_counter()
        self.last_spells = []           # never carry a spell over from the last frame
        pixels = np.asarray(frame if frame.mode == "RGB" else frame.convert("RGB"))
        height, width = pixels.shape[:2]
        source = pixels
        if self.framing:
            # Same window and scale as training; boxes are mapped back below.
            # The crop is in 1080x1920 frame pixels, the runner's frame size.
            x0, y0, x1, y1 = self.framing["arena_crop"]
            source = _resize(pixels[y0:y1, x0:x1], tuple(self.framing["crop_size"]))
        try:
            seen = self._predict(self._model, source, min(FAINT_CONF, self.confidence))
            rows, faint = one_name(seen[seen[:, 4] >= self.confidence]), seen[seen[:, 4] < self.confidence]
            if self._helper is not None:
                helped = self._predict(self._helper, source, HELPER_CONF)
                rows = fill_gaps(rows, helped[~np.isin(helped[:, 5], self._foreign)])
        except Exception as exc:
            self.error = f"predict failed: {type(exc).__name__}: {exc}"
            return [], []

        if not len(seen) and not len(rows):
            self.detect_ms = (time.perf_counter() - started) * 1000.0
            self.last_counts = (0, 0)
            return [], []

        keep, spells = self._named(rows, width, height)
        plates = red_plates(pixels)
        worn = wearers(plates, [unit[4] for unit in keep], width / 1080)
        if len(worn) < len(plates):
            keep += self._under_plates([p for i, p in enumerate(plates) if i not in worn], keep,
                                       [keep[j] for j in worn.values()], self._named(faint, width, height)[0], width, height)
            worn = wearers(plates, [unit[4] for unit in keep], width / 1080)
        life = {j: life_left(pixels, plates[i]) for i, j in worn.items()}
        hurt = red_plates(pixels, ours=True)
        mine = set()
        for i, j in wearers(hurt, [unit[4] for unit in keep], width / 1080).items():
            if j not in life:
                life[j] = life_left(pixels, hurt[i], ours=True)
                mine.add(j)
        enemies = set(worn.values())

        crops, size = [], self.sides.crop
        for _name, _x, _y, _confidence, (x1, y1, x2, y2) in keep:
            left, top, right, bottom = self.sides.pad
            cx1 = max(0, int(x1 - (x2 - x1) * left))
            cy1 = max(0, int(y1 - (y2 - y1) * top))
            cx2 = min(width, int(x2 + (x2 - x1) * right))
            cy2 = min(height, int(y2 + (y2 - y1) * bottom))
            patch = pixels[cy1:cy2, cx1:cx2]
            if patch.size == 0:
                patch = np.zeros((size, size, 3), np.uint8)
            crops.append(_resize(patch, (size, size)))

        verdicts = self.sides.classify(crops)
        ours: List[Seen] = []
        theirs: List[Seen] = []
        for i, ((name, tile_x, tile_y, confidence, box), (side, side_confidence)) in enumerate(zip(keep, verdicts)):
            # An unsure side is worse than a missing unit: putting one of ours
            # in the threat list invents a push, and putting one of theirs in
            # the ally list hides one. Below the floor, fall back to the half
            # the unit is standing on, which is right most of the time and
            # wrong only in the contested middle.
            if side_confidence < self.side_floor:
                side = 1 if tile_y > (31 - arena.RIVER_Y) else 0
            # The game says it outright: on 347 checked units the plate took the
            # right side from 88% to 94% (2026-12-25).
            if i in enemies:
                side, side_confidence = 1, max(side_confidence, 0.95)
            elif i in mine:
                side, side_confidence = 0, max(side_confidence, 0.95)
            elif side == 1 and side_confidence < NO_BADGE_SURE:
                side = 0
            seen = Seen(name, tile_x, tile_y, confidence, int(side), side_confidence, box, life.get(i),
                        plate=i in life)
            (theirs if side == 1 else ours).append(seen)

        self.frames += 1
        self.detect_ms = (time.perf_counter() - started) * 1000.0
        self.last_counts = (len(ours), len(theirs))
        # (name, tile_x, tile_y, confidence, box) for this frame's spell boxes.
        self.last_spells = spells
        return ours, theirs

    # ----------------------------------------------------------- state swap

    def apply(self, state, frame) -> bool:
        """Replace the state's unit lists in place. True if it ran."""
        if not self.ready:
            return False
        from clashroyalebuildabot.namespaces.units import (NAME2UNIT, Position,
                                                           UnitDetection)

        ours, theirs = self.detect(frame)
        # The same merge as `_units`: a name that resolves in
        # `detect` and not here would be dropped a step later.
        by_name = {unit.name: unit for unit in NAME2UNIT.values()}
        by_name.update(_extra_units())

        def build(items: List[Seen]) -> list:
            out = []
            for seen in items:
                unit = by_name.get(seen.name)
                if unit is None:
                    continue
                out.append(UnitDetection(
                    unit=unit,
                    # bbox is in the frame passed in (1080x1920 for the
                    # runners), not upstream's 368x652; only drawing reads it.
                    position=Position(bbox=tuple(seen.box) or (0, 0, 0, 0),
                                      conf=seen.confidence,
                                      tile_x=seen.tile_x, tile_y=seen.tile_y)))
            return out

        state.allies = build(ours)
        state.enemies = build(theirs)
        return True
