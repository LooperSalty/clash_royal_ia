"""What the HUD and its panel say, worked out from the bot's published view (no Qt here)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

RELIABLE = 0.70             # the user's rule: under 70% a detection is not to be trusted
MODES = ("complet", "minimal", "masque")
MODE_LABELS = {"complet": "Complet", "minimal": "Minimal", "masque": "Masqué"}
TAG_GAP = 6                 # frame px: tags closer than this are written once
MAX_SEEN = 8
_THOUGHT = re.compile(r"p_act=([\d.]+) value=([-+]?[\d.]+)")
_PLAY = re.compile(r"^(\d\d:\d\d:\d\d) (\S+) \(([-\d.]+), ?([-\d.]+)\)")


def pretty(name: str) -> str:
    """hog_rider -> Hog rider."""
    return name.replace("_", " ").capitalize()


@dataclass(frozen=True)
class Tag:
    text: str
    side: str
    conf: float             # the least sure of the units it names
    x: float                # centre and top edge, in the bot's 1080x1920 frame
    y: float


def tags(boxes, char_width: float, height: float) -> list[Tag]:
    """One tag per unit, but a pack of the same troop shares one: "Skeleton ×3"."""
    groups: list[list] = []
    for box in sorted(boxes, key=lambda b: (b.side, b.name, b.rect[1])):
        half = len(box.name) * char_width / 2 + TAG_GAP
        x = (box.rect[0] + box.rect[2]) / 2
        near = next((g for g in groups if g[0].side == box.side and g[0].name == box.name
                     and any(abs((b.rect[0] + b.rect[2]) / 2 - x) < 2 * half
                             and abs(b.rect[1] - box.rect[1]) < 2 * height for b in g)), None)
        if near is None:
            groups.append([box])
        else:
            near.append(box)
    out = []
    for group in groups:
        count = f" ×{len(group)}" if len(group) > 1 else ""
        out.append(Tag(pretty(group[0].name) + count, group[0].side, min(b.conf for b in group),
                       sum(b.rect[0] + b.rect[2] for b in group) / (2 * len(group)),
                       min(b.rect[1] for b in group)))
    return out


def stack(rects: list[tuple]) -> list[tuple]:
    """Tag rectangles (x, y, w, h) moved up, lowest first, until none covers another."""
    placed: list[tuple] = []
    out = {}
    for index in sorted(range(len(rects)), key=lambda i: -rects[i][1]):
        x, y, w, h = rects[index]
        for _ in range(len(rects)):
            hit = next((p for p in placed if x < p[0] + p[2] and p[0] < x + w
                        and y < p[1] + p[3] and p[1] < y + h), None)
            if hit is None:
                break
            y = hit[1] - h
        placed.append((x, y, w, h))
        out[index] = placed[-1]
    return [out[i] for i in range(len(rects))]


def thought(reason: str) -> Optional[tuple[float, float]]:
    """(chance of playing now 0..1, match estimate -1..1) of a trained policy, else None."""
    found = _THOUGHT.search(reason or "")
    return (float(found[1]), float(found[2])) if found else None


def short_reason(reason: str) -> str:
    """The sentence without the raw dump a policy appends (its hand and sight are drawn)."""
    text = (reason or "").split(" | ")[0]
    if _THOUGHT.search(text):
        verdict = text.split("-> ")[-1]
        if verdict.startswith("WAIT"):
            return "Attend le bon moment"
        card = verdict.removeprefix("PLAY ").split(" ")
        return " ".join(["Joue", pretty(card[0]), *card[1:]])
    return text


def recent_plays(lines) -> list[tuple[str, str, str]]:
    """(time, card, tile) of each "12:00:01 giant (8,0) - why" line that reads as a play."""
    found = (_PLAY.match(line) for line in lines)
    return [(m[1], pretty(m[2]), f"{m[3]}, {m[4]}") for m in found if m]


class SeenUnits:
    """Enemy troops recognised since the match began, first seen first."""

    def __init__(self):
        self.names: tuple[str, ...] = ()

    def update(self, data: dict) -> tuple[str, ...]:
        screen = data.get("screen")
        if screen != "in_game":
            # an unreadable frame in mid-match ("unknown") is not the end of it
            self.names = self.names if screen == "unknown" else ()
            return self.names
        sure = [u["name"] for u in data.get("enemies", []) if u.get("conf", 0) >= RELIABLE]
        fresh = tuple(dict.fromkeys(n for n in sure if n not in self.names))
        self.names = (self.names + fresh)[:MAX_SEEN]
        return self.names
