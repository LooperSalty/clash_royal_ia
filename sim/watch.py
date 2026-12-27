"""Film a policy playing in the Rust battles.

    python -m sim.watch --checkpoint tmp/rl/hogr_s1_best.pt --out docs/assets/simulator --seed 3

Writes <out>.mp4, <out>.gif and <out>.png. Our side is at the bottom, in blue.
The drawing is ours: discs the size of the units, no picture of the game.
"""

from __future__ import annotations

import argparse
import re
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

TILE = 26
EDGE, BAR = 14, 58                         # around the board; above and below it
WIDTH, HEIGHT = 18 * TILE + 2 * EDGE, 32 * TILE + 2 * BAR
FONTS = "C:/Windows/Fonts/"
OURS, THEIRS = (64, 156, 255), (255, 72, 88)
INK, PALE = (14, 18, 28), (226, 232, 240)
GRASS = ((101, 163, 82), (94, 154, 76))
WATER, WOOD, ELIXIR = (62, 132, 196), (160, 118, 76), (208, 92, 232)
TOWERS = {"king": (9.0, 29.0), "left": (3.5, 25.5), "right": (14.5, 25.5)}     # our side, tiles
SHORT = {"SkeletonWarriors": "Guards", "IceGolemite": "Ice Golem", "BarbLog": "Barrel", "AngryBarbarian": "Elite Barb",
         "AxeMan": "Executioner", "RageBarbarian": "Lumberjack"}


@cache
def font(size: int, bold: bool = True):
    return ImageFont.truetype(FONTS + ("seguisb.ttf" if bold else "segoeui.ttf"), size)


def spot(x: float, y: float) -> tuple[float, float]:
    return EDGE + x * TILE, BAR + y * TILE


@cache
def board() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), INK)
    pen = ImageDraw.Draw(image)
    for row in range(32):
        for column in range(18):
            x, y = spot(column, row)
            pen.rectangle((x, y, x + TILE, y + TILE), fill=GRASS[(row + column) % 2])
    pen.rectangle((*spot(0, 15), *spot(18, 17)), fill=WATER)
    for bridge in (3.5, 14.5):
        pen.rounded_rectangle((*spot(bridge - 1.1, 14.8), *spot(bridge + 1.1, 17.2)), 5, fill=WOOD)
    return image


def life(pen, x: float, y: float, width: float, share: float, colour) -> None:
    pen.rounded_rectangle((x - width / 2, y, x + width / 2, y + 6), 3, fill=INK)
    if share > 0:
        pen.rounded_rectangle((x - width / 2 + 1, y + 1, x - width / 2 + 1 + (width - 2) * min(1, share), y + 5), 2, fill=colour)


def tower(pen, name: str, share: float, ours: bool) -> None:
    x, y = TOWERS[name]
    x, y = spot(x if ours else 18 - x, y if ours else 32 - y)
    half = TILE * (1.9 if name == "king" else 1.45)
    colour = OURS if ours else THEIRS
    if share <= 0:
        pen.rounded_rectangle((x - half, y - half, x + half, y + half), 9, outline=(80, 92, 84), width=3)
        return
    pen.rounded_rectangle((x - half, y - half, x + half, y + half), 9, fill=(58, 66, 82), outline=colour, width=4)
    pen.text((x, y - 3), "KING" if name == "king" else "TOWER", font=font(12), fill=PALE, anchor="mm")
    life(pen, x, y + 10, half * 1.6, share, colour)


def unit(image: Image.Image, seen: tuple) -> None:
    name, ours, x, y, share, radius, flies, building, landing = seen
    x, y = spot(x, y)
    size, colour = max(radius, 0.42) * TILE, OURS if ours else THEIRS
    pen = ImageDraw.Draw(image, "RGBA")
    shade = 120 if landing else 255
    if flies:
        pen.ellipse((x - size * 0.8, y + size * 0.6, x + size * 0.8, y + size * 1.2), fill=(0, 0, 0, 70))
        y -= 8
    shape = pen.rounded_rectangle if building else pen.ellipse
    extra = {"radius": 6} if building else {}
    shape((x - size, y - size, x + size, y + size), fill=(*colour, shade), outline=(*INK, shade), width=2, **extra)
    label = SHORT.get(name) or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.split("_")[0])
    pen.text((x, y + size + 7), label, font=font(12), fill="white", anchor="mm", stroke_width=2, stroke_fill=INK)
    if share < 0.995:
        life(pen, x, y - size - 9, max(22, size * 2), share, colour)


def draw(picture: tuple, title: str) -> Image.Image:
    seconds, elixir, towers, crowns, units = picture
    image = board().copy()
    pen = ImageDraw.Draw(image)
    for ours, shares in ((True, towers[0]), (False, towers[1])):
        # Their towers come with left and right as we see them; ours are drawn as they are.
        king, left, right = shares
        for name, share in (("king", king), ("left", left if ours else right), ("right", right if ours else left)):
            tower(pen, name, share, ours)
    for seen in sorted(units, key=lambda u: (u[6], u[3])):
        unit(image, seen)
    pen = ImageDraw.Draw(image)
    for ours, y, count in ((False, 10, crowns[1]), (True, HEIGHT - BAR + 14, crowns[0])):
        colour, amount = (OURS, elixir[0]) if ours else (THEIRS, elixir[1])
        pen.text((EDGE, y + 13), title if ours else "Scripted opponent", font=font(17), fill=colour, anchor="lm")
        for drop in range(10):
            left = WIDTH - EDGE - 180 + drop * 18
            pen.rounded_rectangle((left, y + 18, left + 15, y + 28), 3, fill=(44, 50, 66))
            if amount > drop:
                pen.rounded_rectangle((left, y + 18, left + 15 * min(1, amount - drop), y + 28), 3, fill=ELIXIR)
        pen.text((WIDTH - EDGE, y + 6), f"{count} crown{'s' * (count != 1)}   elixir {int(amount)}", font=font(13, False),
                 fill=PALE, anchor="rm")
    clock = f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
    pen.text((WIDTH / 2, 22), clock, font=font(20), fill="white", anchor="mm")
    return image


def play(checkpoint: Path, seed: int, levels: tuple[int, int], opponent: str, every: int) -> tuple[list, int]:
    """(pictures, 1 won / -1 lost / 0 drawn) of one battle, played greedily on the CPU."""
    import torch
    from sim.env import ACTIONS, DECK_26, NUM_PLANES, NUM_SCALARS
    from sim.fastenv import RustVecEnv
    from sim.train_ppo import build_network, masked_distribution
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network = build_network(NUM_PLANES, NUM_SCALARS, ACTIONS)
    network.load_state_dict(blob["state_dict"])
    network.eval()
    vec = RustVecEnv(num_envs=1, deck=blob.get("deck") or DECK_26, base_seed=seed, opponent=opponent,
                     opponent_levels=levels, threads=1)
    pictures, ended, result = [], False, 0
    while not ended:
        obs, masks = vec.reset()
        with torch.no_grad():
            logits, _ = network(torch.from_numpy(obs["planes"]), torch.from_numpy(obs["scalars"]))
        action = masked_distribution(logits, torch.from_numpy(masks)).probs.argmax().item()
        new, ended, result = vec.film(action, every)
        pictures += new
    return pictures, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--levels", default="4-7", help="lowest-highest level of the opponent's cards")
    parser.add_argument("--opponent", choices=("live", "meta"), default="live")
    parser.add_argument("--title", default="Our policy")
    parser.add_argument("--gif-at", type=float, default=30, help="second of the video the gif starts at")
    parser.add_argument("--still-at", type=float, default=40, help="second of the video the picture is taken at")
    args = parser.parse_args()
    from film_vision import write_video
    low, _, high = args.levels.partition("-")
    # One picture every 2 ticks (0.1 s), shown 20 a second: twice the speed of the game.
    pictures, result = play(args.checkpoint, args.seed, (int(low), int(high or low)), args.opponent, every=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(pictures[min(len(pictures) - 1, int(args.still_at * 20))], args.title).save(f"{args.out}.png", optimize=True)
    write_video((draw(p, args.title) for p in pictures + pictures[-1:] * 30), args.out, 20, 10, 330, args.gif_at, 12)
    print(f"{ {1: 'won', -1: 'lost'}.get(result, 'drawn') } {pictures[-1][3]}, {pictures[-1][0]:.0f} s -> {args.out}.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
