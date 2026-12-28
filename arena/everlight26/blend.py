"""Everlight moved a small part of the way to what the human games taught -> blend_<part>.pt.

    python -m arena.everlight26.blend tmp/rl/ev26/best.pt --part 15

The imitation alone foresees humans better and plays far worse (6.5% of its duels);
15% of it plays a little better than Everlight itself (2026-12-27).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EVERLIGHT = ROOT / "vendor/FirstLight_CR_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt"


def between(start: dict, end: dict, share: float) -> dict:
    """Weights `share` of the way from `start` to `end`; whole numbers stay as they are."""
    return {k: v + share * (end[k] - v) if v.is_floating_point() else v for k, v in start.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("taught", type=Path)
    parser.add_argument("--part", type=int, default=15, help="per cent")
    args = parser.parse_args()
    # Our own files and the vendored checkpoint: both hold more than weights.
    checkpoint = torch.load(EVERLIGHT, map_location="cpu", weights_only=False)
    taught = torch.load(args.taught, map_location="cpu", weights_only=False)["model_state_dict"]
    checkpoint["model_state_dict"] = between(checkpoint["model_state_dict"], taught, args.part / 100)
    out = args.taught.with_name(f"blend_{args.part}.pt")
    torch.save(checkpoint, out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
