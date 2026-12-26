"""The window beside MuMu: the match as the bot believes it to be, and its controls."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (QButtonGroup, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                             QVBoxLayout, QWidget)

from .hud import ALLY, ELIXIR, ENEMY, GOLD, NAVY, PAPER, QUIET, _font, draw_elixir
from .hud_model import (MODE_LABELS, MODES, RELIABLE, SeenUnits, pretty, recent_plays, short_reason, thought)

START_SETTLE_MS = 5000
PHASE_COLOURS = {"lancement": "#ffd34a", "push": "#ff9f45", "défense": "#ff5d52", "économie": "#56b8ff"}
STYLE = """
QWidget { background: #13213c; color: #f2f6ff; font-family: 'Bahnschrift SemiCondensed'; font-size: 11pt; }
QLabel#quiet { color: #9fb2d4; }
QLabel#phase { font-size: 19pt; font-weight: bold; }
QLabel#card { background: #1d3055; padding: 7px 4px; border-radius: 4px; color: #9fb2d4; }
QLabel#card[ready="true"] { background: #2c4a83; color: #f2f6ff; font-weight: bold; }
QPushButton { background: #1d3055; border: 2px solid transparent; border-radius: 4px; padding: 8px 10px; }
QPushButton:hover { background: #2c4a83; }
QPushButton:focus { border-color: #ffd34a; }
QPushButton:disabled { color: #5d7096; }
QPushButton:checked { background: #f2f6ff; color: #13213c; font-weight: bold; }
QPushButton#start { background: #ffd34a; color: #13213c; font-weight: bold; }
QPushButton#start:hover { background: #ffe07d; }
QPushButton#start:disabled { background: #1d3055; color: #5d7096; }
QPushButton#stop:hover { background: #ff5d52; color: #13213c; }
"""
TOWER_SPOTS = {"enemy_left": (3.5, 25.5), "enemy_right": (14.5, 25.5),
               "ally_left": (3.5, 6.5), "ally_right": (14.5, 6.5)}


class ArenaMap(QWidget):
    """The 18x32 tiles with every unit where the bot has it: its picture of the match."""

    def __init__(self):
        super().__init__()
        self.data: dict = {}
        self.setFixedSize(225, 400)

    def show_data(self, data: dict) -> None:
        self.data = data
        self.update()

    def paintEvent(self, event) -> None:      # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        tile = self.width() / 18
        at = lambda x, y: QPointF(x * tile, self.height() - y * tile)  # noqa: E731
        painter.fillRect(self.rect(), QColor("#1d3055"))
        painter.fillRect(QRectF(0, 15 * tile, self.width(), 2 * tile), QColor("#2f6fb0"))
        for x in (2.5, 13.5):
            painter.fillRect(QRectF(x * tile, 15 * tile, 2 * tile, 2 * tile), QColor("#8a6b45"))
        painter.setFont(_font(11))
        for key, (x, y) in TOWER_SPOTS.items():
            share = self.data.get("towers", {}).get(key)
            box = QRectF(0, 0, 3 * tile, 3 * tile)
            box.moveCenter(at(x, y))
            painter.setPen(QPen(ENEMY if key.startswith("enemy") else ALLY, 1.5))
            painter.setBrush(NAVY)
            painter.drawRect(box)
            if share is not None:
                painter.setPen(PAPER if share > 0 else QUIET)
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, f"{share * 100:.0f}" if share > 0 else "×")
        target = self.data.get("target_tile")
        if target:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(GOLD, 2))
            painter.drawEllipse(at(target[0] + 0.5, target[1] + 0.5), 8, 8)
        for key, colour in (("allies", ALLY), ("enemies", ENEMY)):
            for unit in self.data.get(key, []):
                sure = unit.get("conf", 0) >= RELIABLE
                painter.setPen(QPen(colour, 1.5))
                painter.setBrush(colour if sure else Qt.BrushStyle.NoBrush)
                painter.drawEllipse(at(unit["x"] + 0.5, unit["y"] + 0.5), 5.5, 5.5)
        painter.end()


class ElixirBar(QWidget):
    def __init__(self):
        super().__init__()
        self.amount = 0.0
        self.setFixedHeight(14)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_amount(self, amount: float) -> None:
        self.amount = amount
        self.update()

    def paintEvent(self, event) -> None:      # noqa: N802 - Qt naming
        painter = QPainter(self)
        draw_elixir(painter, QRectF(self.rect()), self.amount, ELIXIR)
        painter.end()


def _label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


class DecisionPanel(QWidget):
    message = pyqtSignal(str)          # from worker threads: shown above the buttons

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision du bot")
        self.setStyleSheet(STYLE)
        self.seen_units = SeenUnits()
        self.message.connect(self._done)
        page = QVBoxLayout(self)
        page.setContentsMargins(14, 12, 14, 12)
        page.setSpacing(8)
        page.addLayout(self._mode_row())
        page.addLayout(self._match_row())
        page.addLayout(self._players())
        self.recent = _label("Aucune carte jouée", "quiet", wrap=True)
        page.addSpacing(4)
        page.addWidget(QLabel("Dernières cartes jouées"))
        page.addWidget(self.recent)
        page.addStretch(1)
        self.notice = _label("", "quiet", wrap=True)
        page.addWidget(self.notice)
        page.addLayout(self._controls())
        self.status = _label("", "quiet", wrap=True)
        page.addWidget(self.status)

    def _mode_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        self.modes = QButtonGroup(self)
        self.mode_buttons = {}
        for mode in MODES:
            button = QPushButton(MODE_LABELS[mode])
            button.setCheckable(True)
            self.modes.addButton(button)
            self.mode_buttons[mode] = button
            row.addWidget(button)
        self.mode_buttons["minimal"].setToolTip(
            "Seulement les cadres sur le jeu. Pour revenir : icône près de l'horloge.")
        return row

    def _match_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)
        self.map = ArenaMap()
        self.phase = _label("En attente", "phase", wrap=True)
        self.reason = _label("", wrap=True)
        self.thought = _label("", "quiet", wrap=True)
        side = QVBoxLayout()
        for widget in (self.phase, self.reason, self.thought):
            side.addWidget(widget)
        side.addStretch(1)
        row.addWidget(self.map)
        row.addLayout(side, 1)
        return row

    def _players(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setVerticalSpacing(5)
        self.enemy_text, self.my_text = _label(), _label()
        self.enemy_bar, self.my_bar = ElixirBar(), ElixirBar()
        self.enemy_seen = _label("", "quiet", wrap=True)
        self.hand = [_label("", "card", wrap=True) for _ in range(4)]
        self.next_card = _label("", "quiet")
        hand = QHBoxLayout()
        hand.setSpacing(4)
        for card in self.hand:
            card.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hand.addWidget(card, 1)
        grid.setRowMinimumHeight(2, 28)
        for row, widget in enumerate((self.enemy_text, self.enemy_bar, self.enemy_seen, self.my_text, self.my_bar)):
            grid.addWidget(widget, row, 0)
        grid.addLayout(hand, 5, 0)
        grid.addWidget(self.next_card, 6, 0)
        return grid

    def _controls(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setSpacing(4)
        self.start_button = QPushButton("Lancer le bot")
        self.start_button.setObjectName("start")
        self.after_button = QPushButton("Arrêter après la partie")
        self.after_button.setCheckable(True)
        self.stop_button = QPushButton("Arrêter maintenant")
        self.stop_button.setObjectName("stop")
        grid.addWidget(self.start_button, 0, 0, 1, 2)
        grid.addWidget(self.after_button, 1, 0)
        grid.addWidget(self.stop_button, 1, 1)
        return grid

    def set_controls_enabled(self, enabled: bool) -> None:
        self.start_button.setEnabled(enabled)
        self.stop_button.setEnabled(enabled)

    def _done(self, text: str) -> None:
        """A background control finished (queued here from its thread)."""
        self.notice.setText(text)
        # A launched runner needs a few seconds to appear in the process list:
        # keep Start greyed that long, or a second click would not see it.
        QTimer.singleShot(START_SETTLE_MS, lambda: self.set_controls_enabled(True))

    def show_stop_pending(self, pending: bool) -> None:
        self.after_button.setChecked(pending)
        self.after_button.setText("Arrêt prévu, annuler" if pending else "Arrêter après la partie")

    def show_mode(self, mode: str) -> None:
        self.mode_buttons[mode].setChecked(True)

    def show_view(self, view) -> None:
        if view is None:
            self.status.setText("Le bot n'a encore rien publié. Lance-le pour voir ce qu'il voit.")
            return
        data = view.data
        self._show_status(view)
        playing = data.get("screen") == "in_game" and not view.stale
        phase = data.get("phase") or ""
        self.phase.setText(pretty(phase) if playing else "Hors match")
        self.phase.setStyleSheet(f"color: {PHASE_COLOURS.get(phase, '#f2f6ff') if playing else '#9fb2d4'};")
        self.reason.setText(short_reason(data.get("reason", "")) if playing else "")
        chance = thought(data.get("reason", "")) if playing else None
        self.thought.setText(f"{chance[0] * 100:.0f} % de jouer maintenant\n"
                             f"Se voit {'devant' if chance[1] > 0.1 else 'derrière' if chance[1] < -0.1 else 'à égalité'}"
                             f" ({chance[1]:+.2f})" if chance else "")
        self.map.show_data(data if playing else {})
        self._show_players(data, playing)
        plays = recent_plays(data.get("recent", []))[:6]
        self.recent.setText("\n".join(f"{when}  {card}  ({tile})" for when, card, tile in plays)
                            or "Aucune carte jouée")

    def _show_players(self, data: dict, playing: bool) -> None:
        enemy = data.get("enemy_elixir") if playing else None
        self.enemy_text.setText("Adversaire" if enemy is None else f"Adversaire, environ {enemy:.1f} d'élixir")
        self.enemy_bar.set_amount(enemy or 0.0)
        seen = self.seen_units.update(data)
        self.enemy_seen.setText("A montré : " + ", ".join(pretty(n) for n in seen) if seen
                                else "Aucune troupe reconnue pour l'instant")
        mine = data.get("elixir", 0) if playing else 0
        self.my_text.setText(f"Moi, {mine} d'élixir" if playing else "Moi")
        self.my_bar.set_amount(mine)
        for label, card in zip(self.hand, data.get("hand", [])):
            name = card["name"]
            label.setText(pretty(name) if playing and name != "blank" else "illisible" if playing else "")
            label.setProperty("ready", "true" if playing and card["ready"] else "false")
            label.style().unpolish(label)
            label.style().polish(label)
        upcoming = data.get("next_card", "blank")
        self.next_card.setText(f"Ensuite : {pretty(upcoming)}" if playing and upcoming != "blank" else "")

    def _show_status(self, view) -> None:
        data = view.data
        record = data.get("record") or {}
        tally = f"{record.get('victoire', 0)} V, {record.get('défaite', 0)} D"
        self.status.setText(f"Bot arrêté depuis {_ago(view.age)}. Dernière série : {tally}" if view.stale
                            else f"En direct, stratégie {data.get('strategy', '?')}. {tally}, "
                                 f"{data.get('actions', 0)} cartes jouées")


def _ago(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.0f} h"
