"""Film what the vision sees in a recorded match, for the README or a video.

    python scripts/film_vision.py tmp/dataset/live/match_20261227_100824 --out docs/assets/vision

Writes <out>.mp4, <out>.gif and <out>.png. Matches are recorded at one frame a
second (climb.ps1 -Record) and played here at --fps. Only the arena is kept:
the top of the screen names the opponent.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "vendor" / "ClashRoyaleBuildABot")]

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ARENA = (84, 176, 996, 1487)
COLOURS = {"ally": (64, 156, 255), "enemy": (255, 72, 88)}
INK = (14, 18, 28)
FONT = "C:/Windows/Fonts/seguisb.ttf"
NO_PLATE_CONF = 0.5              # as native_perception: a faint enemy without a plate is not shown


def boxes(vision, frame: Image.Image) -> list:
    ours, theirs = vision.detect(frame)
    if vision.error:
        raise SystemExit(vision.error)
    kept = ours + [s for s in theirs if s.plate or s.confidence >= NO_PLATE_CONF]
    return [SimpleNamespace(name=s.name, conf=s.confidence, rect=s.box, side="enemy" if s.side else "ally")
            for s in kept if s.name != "dagger_duchess_tower"]


def draw(frame: Image.Image, seen: list, font) -> Image.Image:
    from control_panel.hud_model import stack, tags
    canvas = frame.copy()
    pen = ImageDraw.Draw(canvas)
    for box in seen:
        pen.rounded_rectangle(box.rect, 8, outline=INK, width=7)
        pen.rounded_rectangle(box.rect, 8, outline=COLOURS[box.side], width=4)
    named = tags(seen, 13, 34)
    texts = [f"{tag.text}  {tag.conf:.0%}" for tag in named]
    widths = [font.getlength(text) + 20 for text in texts]
    places = stack([(tag.x - w / 2, tag.y - 42, w, 34) for tag, w in zip(named, widths)])
    for tag, text, (x, y, w, h) in zip(named, texts, places):
        x = min(max(x, ARENA[0] + 4), ARENA[2] - w - 4)
        pen.rounded_rectangle((x, y, x + w, y + h), 9, fill=INK, outline=COLOURS[tag.side], width=2)
        pen.text((x + 10, y + h / 2), text, font=font, fill="white", anchor="lm")
    return canvas.crop(ARENA)


def write_video(frames, out: Path, fps: float, gif_fps: float, gif_width: int,
                gif_start: float, gif_seconds: float) -> None:
    """<out>.mp4 with every frame (through ffmpeg) and <out>.gif with some seconds of it."""
    encoder = None
    for frame in frames:                       # one at a time: a battle is over 2 GB of pixels
        if encoder is None:
            width, height = (value // 2 * 2 for value in frame.size)
            encoder = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "25", "-preset", "slow", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", f"{out}.mp4"], stdin=subprocess.PIPE)
        encoder.stdin.write(np.asarray(frame.convert("RGB").crop((0, 0, width, height))).tobytes())
    if encoder is None:
        raise ValueError("no frame to film")
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError(f"ffmpeg could not write {out}.mp4")
    write_gif(Path(f"{out}.mp4"), Path(f"{out}.gif"), fps, gif_fps, gif_width, gif_start, gif_seconds)


def write_gif(video: Path, out: Path, fps: float, gif_fps: float, width: int, start: float, seconds: float) -> None:
    import cv2
    source, step, kept = cv2.VideoCapture(str(video)), max(1, round(fps / gif_fps)), []
    source.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    for index in range(int(seconds * fps)):
        read, frame = source.read()
        if not read:
            break
        if index % step == 0:
            image = Image.fromarray(frame[:, :, ::-1])
            kept.append(image.resize((width, image.height * width // image.width), Image.Resampling.LANCZOS))
    # One palette for all, drawn from frames all along: the last seconds turn half the arena red.
    samples = kept[:: max(1, len(kept) // 10)]
    sheet = Image.new("RGB", (width, sum(image.height for image in samples)))
    for index, image in enumerate(samples):
        sheet.paste(image, (0, index * image.height))
    palette = sheet.quantize(256)
    kept = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in kept]
    kept[0].save(out, save_all=True, append_images=kept[1:], duration=round(1000 / gif_fps), loop=0, optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("match", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start", type=int, default=0, help="first recorded frame of the gif")
    parser.add_argument("--still", type=int, default=0, help="recorded frame of the picture")
    args = parser.parse_args()
    from brain.vision import YoloVision
    vision = YoloVision(confidence=0.2, device=args.device)
    font = ImageFont.truetype(FONT, 24)
    paths = sorted(args.match.glob("*.jpg"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for path in paths:
        frame = Image.open(path).convert("RGB")
        frames.append(draw(frame, boxes(vision, frame), font))
    frames[args.still].save(f"{args.out}.png", optimize=True)
    small = [f.resize((f.width * 3 // 5, f.height * 3 // 5), Image.Resampling.LANCZOS) for f in frames]
    write_video(small, args.out, args.fps, args.fps, 330, args.start / args.fps, 14)
    print(f"{len(frames)} frames -> {args.out}.mp4, .gif, .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
