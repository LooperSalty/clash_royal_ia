"""'Vision du bot': what the bot sees, drawn over MuMu, and a panel beside it.

Two windows read the JSON the native runner publishes after each frame it
decided on (tmp/live/native_view.json):

* the HUD (hud.py) - a transparent, click-through layer laid exactly over
  MuMu's render surface;
* the panel (decision_panel.py) - docked beside MuMu: the arena as the bot has
  it, its reasoning, both elixirs, the hand, and the buttons that run the bot.

Three modes, from the panel or the icon near the clock: `complet`, `minimal`
(the unit frames alone, no panel) and `masque` (the panel alone).

The bot publishes ~10 times a second; the HUD redraws at 60 Hz and moves
each box along the course it was last seen on (live_view_model.BoxFollower),
so boxes glide with their troop instead of jumping from read to read.

Nothing here talks to the emulator and the bot's own capture (PrintWindow on
MuMu's surface) never sees this layer, so watching costs it nothing.

    python -m control_panel.live_view [--minimal]     (from scripts/), or vision.cmd
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QSettings, QTimer
from PyQt6.QtGui import QActionGroup, QColor, QGuiApplication, QIcon, QPixmap
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import bot_control
from .decision_panel import DecisionPanel
from .hud import GOLD, Hud
from .hud_model import MODE_LABELS, MODES
from .live_view_model import ViewReader, dock_geometry, read_view

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "tmp" / "live"
INSTANCE = os.environ.get("HASTYCR_INSTANCE", "Android Device")
PANEL_WIDTH = 420
PANEL_MS, HUD_MS, SURFACE_MS = 250, 16, 500
# The bot publishes every ~0.1 s while it plays: older than this, it is not
# playing any more (stopped, frozen) and its boxes would be lies.
HUD_STALE_SECONDS = 1.5


def mumu_window_rect() -> Optional[tuple[int, int, int, int]]:
    """The biggest visible top-level window whose title names the MuMu instance."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    found: list[tuple[int, tuple[int, int, int, int]]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _param):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length:
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            if INSTANCE in buffer.value or "MuMu" in buffer.value:
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                area = (rect.right - rect.left) * (rect.bottom - rect.top)
                if area > 0:
                    found.append((area, (rect.left, rect.top, rect.right, rect.bottom)))
        return True

    user32.EnumWindows(visit, 0)
    return max(found)[1] if found else None


def surface_rect() -> Optional[tuple[int, int, int, int]]:
    """MuMu's Android render surface (left, top, width, height), physical pixels."""
    try:
        from studio.capture import _rect, find_surface
        return _rect(find_surface(instance=INSTANCE).hwnd)
    except Exception:
        return None


def to_logical(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Win32 rects are physical pixels; Qt places windows in logical ones.

    With screens of different scaling Qt keeps each screen's top-left where it
    is and scales from there, so the screen holding the rect decides: the
    user's MuMu sits on a 150% 4K screen beside a 100% primary, and scaling by
    the primary's ratio put the HUD off the game (2026-11-06).
    """
    x, y, w, h = rect
    for screen in QGuiApplication.screens():
        area, ratio = screen.geometry(), screen.devicePixelRatio()
        if (area.x() <= x < area.x() + area.width() * ratio
                and area.y() <= y < area.y() + area.height() * ratio):
            return (round(area.x() + (x - area.x()) / ratio), round(area.y() + (y - area.y()) / ratio),
                    round(w / ratio), round(h / ratio))
    screen = QGuiApplication.primaryScreen()
    ratio = screen.devicePixelRatio() if screen else 1.0
    return tuple(round(value / ratio) for value in rect)


class LiveView:
    """Owns both windows, the tray icon and the timers that feed them."""

    def __init__(self, folder: Path = LIVE, mode: Optional[str] = None):
        self.folder = folder
        self.reader = ViewReader(folder)
        self.settings = QSettings("HastyCR", "live_view")
        self.hud = Hud()
        self.panel = DecisionPanel()
        self._wire_buttons()
        self.tray = self._tray()
        self._timers = []
        for interval, slot in ((HUD_MS, self.refresh_hud), (PANEL_MS, self.refresh_panel),
                               (SURFACE_MS, self.follow_mumu)):
            timer = QTimer()
            timer.timeout.connect(slot)
            timer.start(interval)
            self._timers.append(timer)
        self.follow_mumu()
        self.dock_panel()
        self.set_mode(mode or self._saved_mode())

    def _wire_buttons(self) -> None:
        panel = self.panel
        panel.start_button.clicked.connect(
            lambda: self._background(lambda: bot_control.start_climb(ROOT), "Lancement…"))
        panel.stop_button.clicked.connect(
            lambda: self._background(lambda: bot_control.stop_now(self.folder).message(),
                                     "Arrêt du bot…"))
        panel.after_button.clicked.connect(self.toggle_stop_after_match)
        for mode, button in panel.mode_buttons.items():
            button.clicked.connect(lambda _checked, mode=mode: self.set_mode(mode))
        panel.show_stop_pending(bot_control.stop_after_match_pending(self.folder))

    def _background(self, work, busy: str) -> None:
        """Run a blocking control (process scan, kill, adb) off the UI thread.

        Start and stop stay disabled until it is done: a double click must not
        launch two bots, nor a stop race a start that has not shown up yet.
        """
        panel = self.panel
        panel.notice.setText(busy)
        panel.set_controls_enabled(False)

        def run():
            try:
                text = work()
            except Exception as error:              # shown, never raised into Qt
                text = f"Erreur : {error}"
            panel.message.emit(text)

        threading.Thread(target=run, daemon=True).start()

    def toggle_stop_after_match(self) -> None:
        if bot_control.stop_after_match_pending(self.folder):
            bot_control.cancel_stop_after_match(self.folder)
            self.panel.notice.setText("Arrêt après la partie annulé.")
        else:
            bot_control.request_stop_after_match(self.folder)
            self.panel.notice.setText("Le bot s'arrêtera à la fin de la partie en cours "
                                      "(ou tout de suite s'il est au menu).")
        self.panel.show_stop_pending(bot_control.stop_after_match_pending(self.folder))

    def _saved_mode(self) -> str:
        """The last mode, except minimal: opened by vision.cmd, the panel must show."""
        mode = self.settings.value("mode", "complet")
        return mode if mode in ("complet", "masque") else "complet"

    def _tray(self) -> QSystemTrayIcon:
        """The way back from minimal mode, which leaves nothing to click on."""
        picture = QPixmap(32, 32)
        picture.fill(QColor(GOLD))
        tray = QSystemTrayIcon(QIcon(picture))
        tray.setToolTip("Vision du bot")
        menu, group = QMenu(), QActionGroup(tray)
        self.mode_actions = {}
        for mode in MODES:
            action = menu.addAction(MODE_LABELS[mode])
            action.setCheckable(True)
            group.addAction(action)
            action.triggered.connect(lambda _checked, mode=mode: self.set_mode(mode))
            self.mode_actions[mode] = action
        menu.addSeparator()
        menu.addAction("Quitter").triggered.connect(QApplication.quit)
        tray.setContextMenu(menu)
        tray.activated.connect(lambda reason: self.set_mode("complet")
                               if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None)
        self.tray_menu = menu               # Qt does not own a tray's menu
        tray.show()
        return tray

    def set_mode(self, mode: str) -> None:
        self.hud.set_mode(mode)
        self.settings.setValue("mode", mode)
        self.panel.show_mode(mode)
        self.mode_actions[mode].setChecked(True)
        self.panel.setVisible(mode != "minimal")
        self.follow_mumu()

    def follow_mumu(self) -> None:
        surface = surface_rect() if self.hud.enabled else None
        self.hud.place(to_logical(surface) if surface else None)

    def dock_panel(self) -> None:
        screen = QApplication.primaryScreen().availableGeometry()
        area = (screen.left(), screen.top(), screen.right(), screen.bottom())
        mumu = mumu_window_rect()
        x, y, w, h = dock_geometry(to_logical(mumu) if mumu else None, area, PANEL_WIDTH)
        self.panel.setGeometry(x, y, w, h)

    def refresh_hud(self) -> None:
        if not self.hud.enabled:
            return
        now = time.time()
        poll = self.reader.poll(now)
        view = poll.view
        live = view is not None and view.age <= HUD_STALE_SECONDS
        self.hud.set_data(view.data if live else None, poll.changed, now)

    def refresh_panel(self) -> None:
        self.panel.show_view(read_view(self.folder, now=time.time()))
        # The runner deletes the flag when it acts on it: follow that.
        self.panel.show_stop_pending(bot_control.stop_after_match_pending(self.folder))


def main() -> int:
    parser = argparse.ArgumentParser(description="La vision du bot par-dessus MuMu")
    parser.add_argument("--minimal", action="store_true", help="seulement les cadres sur le jeu")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(True)
    view = LiveView(mode="minimal" if args.minimal else None)
    app.view = view                            # keep a reference for the app's lifetime
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
