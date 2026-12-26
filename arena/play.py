"""Play against an AI, offline: `python -m arena.play` (or arena.cmd).

Click a card (or press 1-4), then the tile. The result of every game is added to
tmp/arena/human.jsonl, which is how the AI's level against a human is measured.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor

from arena.engine import DECISION_TICKS, HOG, HOG_BARREL, HOG_EVO, HOG_HERO, ROOT, TICKS_PER_S, WAIT, Engine, Match

TILE, PANEL = 26, 150
WIDTH, HEIGHT = 18 * TILE, 32 * TILE
RECORD = ROOT / "tmp" / "arena" / "human.jsonl"
FRENCH = {"HogRider": "Cochon", "Musketeer": "Mousquetaire", "IceGolemite": "Golem de glace",
          "IceSpirits": "Esprit de glace", "Skeletons": "Squelettes", "Cannon": "Canon",
          "Fireball": "Boule de feu", "Log": "Bûche", "BarbLog": "Fût de barbare"}
MINE, ENEMY = "#3b82f6", "#ef4444"
TOWERS = {("mine", "left"): (3.5, 6.5, 3), ("mine", "right"): (14.5, 6.5, 3), ("mine", "king"): (9, 3, 4),
          ("enemy", "left"): (3.5, 25.5, 3), ("enemy", "right"): (14.5, 25.5, 3), ("enemy", "king"): (9, 29, 4)}


class Game:
    def __init__(self, root: tk.Tk, ai_name: str, base: bool, speed: float):
        from arena.players import PLAYERS
        self.root, self.ai_name, self.base = root, ai_name, base
        self.engine, self.ai = Engine(), PLAYERS[ai_name]()
        self.pool = ThreadPoolExecutor(1)           # the AI thinks beside the window
        self.frame_s = DECISION_TICKS / TICKS_PER_S / speed
        root.title(f"Toi contre {ai_name} - Hog 2.6")
        root.resizable(False, False)
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT + PANEL, bg="#1f2937", highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.click)
        root.bind("<Key>", self.key)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.match = None
        self.start()

    def start(self):
        if self.match:
            self.match.close()
        cards = HOG_BARREL if self.base else HOG
        deck = self.engine.deck(cards) if self.base else self.engine.deck(cards, HOG_EVO, HOG_HERO)
        self.seed = random.randrange(1 << 30)
        self.match = Match(self.engine, deck, deck, self.seed)
        self.ai.reset(1, cards, self.seed)
        self.chosen, self.order, self.message, self.done = None, None, "", False
        self.thought = None
        self.due = time.monotonic()
        self.tick()

    def tick(self):
        view = self.view = self.engine.view(self.match.packet(0)[0])
        if self.match.over():
            return self.finish(view)
        if self.order:
            slot, tile = self.order
            if not self.match.play(0, (slot + 1, tile), view):
                self.message = "Pose refusée"
            self.order = None
        # the AI answers from the packet of this very frame; the clock waits for it
        words, effects = self.match.packet(1)
        self.ai_view = self.engine.view(words)
        self.thought = self.pool.submit(self.ai.act, self.match, words, effects, self.ai_view)
        self.draw(view)
        self.root.after(1, self.advance)

    def advance(self):
        if not self.thought.done():
            self.root.after(2, self.advance)
            return
        action = self.thought.result()
        if action != WAIT:
            self.match.play(1, action, self.ai_view)
        self.match.step()
        self.due = max(self.due + self.frame_s, time.monotonic())
        self.root.after(max(1, int(1000 * (self.due - time.monotonic()))), self.tick)

    def finish(self, view):
        self.done = True
        winner, lead = self.match.result()
        self.message = {1: "VICTOIRE", 0: "ÉGALITÉ", -1: "DÉFAITE"}[winner] + " - clique pour rejouer"
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        with RECORD.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"ai": self.ai_name, "base": self.base, "human": winner, "lead": round(lead, 3),
                                  "seconds": view.tick / TICKS_PER_S, "seed": self.seed,
                                  "plays": self.match.plays}) + "\n")
        self.draw(view)

    def key(self, event):
        if event.char in "1234" and event.char:
            self.choose(int(event.char) - 1)

    def choose(self, slot):
        self.chosen, self.message = (None if self.chosen == slot else slot), ""
        self.draw(self.view)

    def click(self, event):
        if self.done:
            return self.start()
        if event.y >= HEIGHT:
            return self.choose(min(3, event.x * 4 // WIDTH))
        if self.chosen is None:
            return
        x, y = min(17, event.x // TILE), 31 - event.y // TILE
        if self.view.tiles[self.chosen, y, x]:
            self.order, self.chosen = (self.chosen, y * 18 + x), None
        else:
            self.message = "Pas ici, ou pas assez d'élixir"
        self.draw(self.view)

    def draw(self, view):
        c = self.canvas
        c.delete("all")
        for y in range(32):
            for x in range(18):
                river = y in (15, 16) and x not in (3, 14)
                shade = "#2563a8" if river else ("#3f7d3a", "#478a41")[(x + y) % 2]
                if self.chosen is not None and view.tiles[self.chosen, y, x]:
                    shade = "#7db4d8" if river else "#86c57f"
                c.create_rectangle(x * TILE, (31 - y) * TILE, (x + 1) * TILE, (32 - y) * TILE, fill=shade, width=0)
        for key, (x, y, size) in TOWERS.items():
            hp, _share = view.towers[key]
            if hp <= 0:
                continue
            px, py, r = x * TILE, HEIGHT - y * TILE, size * TILE / 2
            c.create_rectangle(px - r, py - r, px + r, py + r, fill="#9ca3af",
                               outline=MINE if key[0] == "mine" else ENEMY, width=4)
            c.create_text(px, py, text=str(hp), font=("Segoe UI", 11, "bold"))
        for u in view.units:
            px, py, colour = u.x * TILE, HEIGHT - u.y * TILE, MINE if u.mine else ENEMY
            if u.kind in ("projectile", "area"):
                c.create_oval(px - 5, py - 5, px + 5, py + 5, outline=colour, width=2)
                continue
            r = 14 if u.kind == "building" else 7 if u.card == "Skeletons" else 11
            shape = c.create_rectangle if u.kind == "building" else c.create_oval
            shape(px - r, py - r, px + r, py + r, fill="#d1d5db" if u.deploying else colour, outline="white")
            c.create_text(px, py - r - 12, text=FRENCH.get(u.card, u.card), fill="white", font=("Segoe UI", 8))
            c.create_rectangle(px - 12, py - r - 5, px - 12 + 24 * min(1.0, u.hp), py - r - 2, fill="#22c55e", width=0)
        left = max(0, (300 if view.overtime else 180) - view.tick / TICKS_PER_S)
        c.create_text(WIDTH - 6, 4, anchor="ne", fill="white", font=("Segoe UI", 14, "bold"),
                      text=f"{int(left // 60)}:{int(left % 60):02d}" + (" prolongation" if view.overtime else ""))
        for slot, card in enumerate(view.hand):
            x0 = slot * WIDTH // 4
            c.create_rectangle(x0 + 4, HEIGHT + 8, x0 + WIDTH // 4 - 4, HEIGHT + 84, width=3,
                               fill="#e5e7eb" if view.playable[slot] else "#6b7280",
                               outline="#facc15" if self.chosen == slot else "#374151")
            c.create_text(x0 + WIDTH // 8, HEIGHT + 46, width=WIDTH // 4 - 14, justify="center",
                          text=f"{slot + 1}\n{FRENCH.get(card, card)}", font=("Segoe UI", 10, "bold"))
        c.create_rectangle(4, HEIGHT + 92, WIDTH - 4, HEIGHT + 110, fill="#111827", width=0)
        c.create_rectangle(4, HEIGHT + 92, 4 + (WIDTH - 8) * view.elixir / 10, HEIGHT + 110, fill="#c026d3", width=0)
        c.create_text(12, HEIGHT + 101, anchor="w", fill="white", font=("Segoe UI", 10, "bold"),
                      text=f"{int(view.elixir)}   suivante : {FRENCH.get(view.next_card, view.next_card or '-')}")
        c.create_text(WIDTH // 2, HEIGHT + 130, text=self.message, fill="#facc15", font=("Segoe UI", 13, "bold"))

    def quit(self):
        self.pool.shutdown(wait=True)       # never free a battle the AI is still reading
        self.match.close()
        self.root.destroy()


def main() -> int:
    from arena.players import PLAYERS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ai", choices=list(PLAYERS), default="apex")
    parser.add_argument("--base", action="store_true", help="no evolutions or hero, Barbarian Barrel for The Log")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    root = tk.Tk()
    Game(root, args.ai, args.base, args.speed)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
