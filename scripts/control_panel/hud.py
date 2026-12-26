"""The layer drawn over the game: what the bot sees, on the units themselves.

A frame says how far to trust it: a solid line from 70% confidence up, a dashed
one below. Its bottom edge is the unit's life when the bot has an estimate.
`minimal` draws the frames and names and nothing else.
"""

from __future__ import annotations

import time
from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from .hud_model import RELIABLE, short_reason, stack, tags, thought
from .live_view_model import BoxFollower

FRAME_W, FRAME_H = 1080, 1920       # the bot's coordinates
FONT = "Bahnschrift SemiCondensed"
# The game's own two sides and elixir, on its menus' navy.
ALLY, ENEMY = QColor("#56b8ff"), QColor("#ff5d52")
GOLD, ELIXIR = QColor("#ffd34a"), QColor("#e04bea")
NAVY, PAPER, QUIET = QColor("#13213c"), QColor("#f2f6ff"), QColor("#9fb2d4")
SHADE = QColor(10, 18, 36, 205)
ENEMY_BAR = QRectF(300, 118, 480, 34)       # frame px: under the opponent's banner
THOUGHT_BAR = QRectF(300, 1506, 480, 44)    # between our King Tower and the hand


def _font(pixels: float, bold: bool = True) -> QFont:
    font = QFont(FONT)
    font.setPixelSize(max(9, round(pixels)))
    font.setBold(bold)
    return font


def _outlined(painter: QPainter, x: float, baseline: float, text: str, colour: QColor) -> None:
    """Text readable on any arena: a dark rim instead of a plate that hides the game."""
    path = QPainterPath()
    path.addText(x, baseline, painter.font(), text)
    painter.setPen(QPen(SHADE, 4, join=Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(path)
    painter.fillPath(path, colour)


def draw_elixir(painter: QPainter, rect: QRectF, amount: float, colour: QColor) -> None:
    """Ten cells, the last one filled in part: elixir is counted, not measured."""
    gap = max(1.0, rect.width() / 120)
    cell = (rect.width() - 9 * gap) / 10
    painter.setPen(Qt.PenStyle.NoPen)
    for i in range(10):
        box = QRectF(rect.left() + i * (cell + gap), rect.top(), cell, rect.height())
        painter.fillRect(box, QColor(255, 255, 255, 34))
        share = min(1.0, max(0.0, amount - i))
        if share:
            painter.fillRect(QRectF(box.left(), box.top(), cell * share, box.height()), colour)


def _unit(painter: QPainter, box, sx: float, sy: float) -> None:
    x0, y0, x1, y1 = box.rect
    rect = QRectF(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy)
    colour = ALLY if box.side == "ally" else ENEMY
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(SHADE, 4))
    painter.drawRect(rect)
    pen = QPen(colour, 2)
    if box.conf < RELIABLE:
        pen.setDashPattern([3, 3])
    painter.setPen(pen)
    painter.drawRect(rect)
    if box.hp is not None:
        life = QRectF(rect.left() - 1, rect.bottom() + 2, rect.width() + 2, 4)
        painter.fillRect(life, SHADE)
        painter.fillRect(QRectF(life.left(), life.top(), life.width() * min(1.0, max(0.0, box.hp)), 4), colour)


def paint(painter: QPainter, data: dict, boxes, width: float, height: float, minimal: bool) -> None:
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    sx, sy = width / FRAME_W, height / FRAME_H
    for box in boxes:
        _unit(painter, box, sx, sy)
    size = max(11.0, 26 * sy)
    painter.setFont(_font(size))
    metrics = painter.fontMetrics()
    named = tags(boxes, metrics.averageCharWidth() / sx, size / sy)
    texts = [t.text if minimal else f"{t.text} {t.conf * 100:.0f}%" for t in named]
    widths = [metrics.horizontalAdvance(text) + 4 for text in texts]
    spots = stack([(t.x * sx - w / 2, t.y * sy - 4 - size, w, size) for t, w in zip(named, widths)])
    for tag, text, (x, y, _w, h) in zip(named, texts, spots):
        _outlined(painter, x + 2, y + h, text, PAPER if tag.conf >= RELIABLE else QUIET)
    if not minimal:
        _target(painter, data, sx, sy)
        _enemy_elixir(painter, data, sx, sy)
        _thought(painter, data, sx, sy)


def _scaled(rect: QRectF, sx: float, sy: float) -> QRectF:
    return QRectF(rect.left() * sx, rect.top() * sy, rect.width() * sx, rect.height() * sy)


def _target(painter: QPainter, data: dict, sx: float, sy: float) -> None:
    target = data.get("target")
    if not target:
        return
    centre = QPointF(target[0] * sx, target[1] * sy)
    radius = 34 * sx
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for pen in (QPen(SHADE, 5), QPen(GOLD, 2.5)):
        painter.setPen(pen)
        painter.drawEllipse(centre, radius, radius * 0.7)       # flat on the ground, as the game's own
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(GOLD)
    painter.drawEllipse(centre, 3, 3)


def _enemy_elixir(painter: QPainter, data: dict, sx: float, sy: float) -> None:
    amount = data.get("enemy_elixir")
    if amount is None:
        return
    rect = _scaled(ENEMY_BAR, sx, sy)
    painter.fillRect(rect.adjusted(-5, -4, 5, 4), SHADE)
    draw_elixir(painter, rect, amount, ELIXIR)
    painter.setFont(_font(rect.height()))
    _outlined(painter, rect.right() + 12, rect.bottom() - rect.height() * 0.14, f"{amount:.1f}", PAPER)


def _thought(painter: QPainter, data: dict, sx: float, sy: float) -> None:
    text = short_reason(data.get("reason", ""))
    if not text:
        return
    rect = _scaled(THOUGHT_BAR, sx, sy)
    painter.fillRect(rect, SHADE)
    chance = thought(data.get("reason", ""))
    if chance:
        fill = QColor(GOLD)
        fill.setAlpha(120)
        painter.fillRect(QRectF(rect.left(), rect.top(), rect.width() * min(1.0, chance[0]), rect.height()), fill)
        text = f"{text}, {chance[0] * 100:.0f} % de jouer"
    painter.setFont(_font(rect.height() * 0.56))
    painter.setPen(PAPER)
    room = rect.adjusted(8, 0, -8, 0)
    painter.drawText(room, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                     painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(room.width())))


class Hud(QWidget):
    """Transparent, click-through layer over MuMu's render surface."""

    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
                         | Qt.WindowType.WindowTransparentForInput
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.data: Optional[dict] = None
        self.mode = "complet"
        self.follower = BoxFollower()

    @property
    def enabled(self) -> bool:
        return self.mode != "masque"

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        if not self.enabled:
            self.hide()
        self.update()

    def place(self, rect: Optional[tuple[int, int, int, int]]) -> None:
        """Lay it on `rect` (logical pixels), or hide it when there is none."""
        if not self.enabled or rect is None or rect[2] <= 0 or rect[3] <= 0:
            self.hide()
            return
        if self.geometry().getRect() != tuple(rect):
            self.setGeometry(*rect)
        if not self.isVisible():
            self.show()

    def set_data(self, data: Optional[dict], changed: bool, now: float) -> None:
        if changed and data is not None:
            self.follower.update(data, received=now)
        self.data = data
        if self.isVisible():
            self.update()

    def paintEvent(self, event) -> None:      # noqa: N802 - Qt naming
        if not self.data or self.data.get("screen") != "in_game":
            return
        painter = QPainter(self)
        paint(painter, self.data, self.follower.frame(time.time()), self.width(), self.height(),
              self.mode == "minimal")
        painter.end()
