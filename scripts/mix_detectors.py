"""Average a fine-tuned detector with the one it came from.

A fine-tune on our matches gains our arenas and forgets the cards they lack;
the average of both weights keeps nearly all of both, at no cost in speed.
Check the result with class_recall.py and eval_truth.py before choosing it.

    python scripts/mix_detectors.py cr_detector_y26 cr_detector_ours3_last --share 0.7 --out cr_detector_mix70
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "tmp" / "yolo" / "runs"


def main() -> int:
    import torch
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base")
    parser.add_argument("tuned")
    parser.add_argument("--share", type=float, default=0.7, help="weight of the fine-tuned one")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    # Our own checkpoints: weights_only=False runs what is pickled inside.
    base, tuned = (torch.load(RUNS / run / "weights" / "best.pt", map_location="cpu", weights_only=False)
                   for run in (args.base, args.tuned))
    old, model = ((c.get("ema") or c["model"]).float() for c in (base, tuned))
    a, b = old.state_dict(), model.state_dict()
    if old.names != model.names or a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        raise SystemExit("not the same network: nothing to average")
    model.load_state_dict({k: (1 - args.share) * a[k] + args.share * b[k] if a[k].is_floating_point() else b[k]
                           for k in a})
    folder = RUNS / args.out / "weights"
    folder.mkdir(parents=True)                       # refuses to overwrite a run
    torch.save({**tuned, "model": model.half(), "ema": None}, folder / "best.pt")
    shutil.copy(RUNS / args.tuned / "framing.json", folder.parent)
    print(folder / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
