"""A few frames of many TV Royale matches, every arena, without downloading the matches.

chrisrca/clash-royale-tv-replays (Hugging Face, MIT) holds about 1.8 TB of 540x960
frames in one parquet per match. Twelve slices spread over each match are read,
over HTTP ranges. Pictures only: decoded and written as jpg.

    python scripts/fetch_tv_arenas.py --matches 3 --frames 48
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "external" / "tv_arenas"
REPO = "chrisrca/clash-royale-tv-replays"
HEADERS = {"User-Agent": "dataset-fetch/1.0"}
FRAME = (540, 960)
SLICES, SLICE_BYTES = 12, 4 << 20      # read this many places of a match, this much each
RAW_BLOCK = b"\x00\x00\x10"             # zstd: a raw block of 128 KB
PNG, PNG_END = b"\x89PNG\r\n\x1a\n", b"IEND\xaeB`\x82"


class Remote(io.RawIOBase):
    """A read-only file over HTTP ranges, enough for pyarrow."""

    def __init__(self, url: str, size: int):
        import requests
        self.url, self.size, self.at, self.http = url, size, 0, requests.Session()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, count=-1):
        count = self.size - self.at if count is None or count < 0 else min(count, self.size - self.at)
        if count <= 0:
            return b""
        ranged = {**HEADERS, "Range": f"bytes={self.at}-{self.at + count - 1}"}
        for attempt in range(4):
            try:
                reply = self.http.get(self.url, headers=ranged, timeout=60)
                if reply.status_code == 206 and len(reply.content) == count:
                    self.at += count
                    return reply.content
            except OSError:
                pass
        raise OSError(f"range read failed: {self.url} at {self.at}")


def listing() -> dict[str, list[tuple[str, int]]]:
    """arena -> [(path, size)] of its matches."""
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true&limit=1000"
    arenas = defaultdict(list)
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as reply:
            for item in json.load(reply):
                if item["type"] == "file" and re.match(r"arena_\d+/.*/frames\.parquet$", item["path"]):
                    arenas[item["path"].split("/")[0]].append((item["path"], item["size"]))
            following = re.search(r'<([^>]+)>; rel="next"', reply.headers.get("Link", ""))
            url = following and following[1]
    return arenas


def pictures(piece: bytes):
    """The whole PNGs inside a slice of the image column.

    The column is one zstd frame per match. PNG does not compress, so zstd keeps
    it as raw 128 KB blocks, each behind the same 3-byte header: take those out
    and the pictures are whole again (a wrong cut fails the PNG checksum).
    """
    step = len(RAW_BLOCK) + (1 << 17)
    at = piece.find(RAW_BLOCK)
    while 0 <= at < step and any(piece[i:i + 3] != RAW_BLOCK for i in range(at, len(piece) - 2, step)):
        at = piece.find(RAW_BLOCK, at + 1)
    if not 0 <= at < step:
        return
    data = b"".join(piece[i + 3:i + step] for i in range(at, len(piece), step))
    start = data.find(PNG)
    while start >= 0 and (end := data.find(PNG_END, start)) >= 0:
        yield data[start:end + len(PNG_END)]
        start = data.find(PNG, end)


def fetch(path: str, size: int, frames: int) -> str:
    import pyarrow.parquet as pq
    from PIL import Image
    arena, match = path.split("/")[:2]
    folder = OUT / f"{arena}_{match[:8]}"
    if folder.exists() and len(list(folder.glob("*.jpg"))) >= SLICES:
        return f"{folder.name} already there"
    remote = Remote(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}", size)
    group = pq.ParquetFile(remote).metadata.row_group(0)
    column = next(group.column(i) for i in range(group.num_columns)
                  if group.column(i).path_in_schema.endswith("bytes") or group.column(i).path_in_schema == "image")
    first = column.dictionary_page_offset or column.data_page_offset
    length = column.total_compressed_size
    folder.mkdir(parents=True, exist_ok=True)
    saved = 0
    for i in range(SLICES):
        remote.seek(first + int(i * max(0, length - SLICE_BYTES) / (SLICES - 1)))
        for n, data in enumerate(pictures(remote.read(SLICE_BYTES))):
            if n >= -(-frames // SLICES):
                break
            try:
                image = Image.open(io.BytesIO(data)).convert("RGB")
            except OSError:                       # a page cut by the slice
                continue
            if image.size == FRAME:
                image.save(folder / f"{i:02d}_{n:02d}.jpg", quality=93)
                saved += 1
    return f"{folder.name} {saved} frames"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matches", type=int, default=3, help="per arena")
    parser.add_argument("--frames", type=int, default=48, help="per match, at most")
    parser.add_argument("--arenas", nargs="*", help="only these, e.g. arena_31")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    rng, jobs = random.Random(7), []
    for arena, matches in sorted(listing().items()):
        if not args.arenas or arena in args.arenas:
            jobs += rng.sample(sorted(matches), min(args.matches, len(matches)))
    print(f"{len(jobs)} matches", flush=True)

    def job(item):
        try:
            print(fetch(*item, args.frames), flush=True)
            return True
        except Exception as exc:                       # one bad match must not stop the rest
            print(f"FAILED {item[0]}: {type(exc).__name__}: {exc}", flush=True)
            return False
    with ThreadPoolExecutor(args.threads) as pool:
        done = sum(pool.map(job, jobs))
    print(f"{done}/{len(jobs)} matches fetched")
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
