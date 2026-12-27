"""BuildABot's card reader, with more than one picture per card.

BuildABot compares each hand slot with one picture per card. The game draws a
card differently once it is evolved or wears another illustration, and the
nearest picture is then another card's: live on 2026-12-26 the account's
Musketeer read ice_spirit all match and the evolved Skeletons read musketeer,
so the model played a 4-elixir card thinking it cost 1.

Extra pictures of a card: BuildABot's own `<card>_ev1.jpg`, and
`scripts/assets/cards/<card>_*.png`, cut from our 368x652 frames.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from clashroyalebuildabot.constants import CARD_CONFIG, IMAGES_DIR
from clashroyalebuildabot.detectors.card_detector import CardDetector

ASSETS = Path(__file__).resolve().parent / "assets" / "cards"


def extra_pictures(card: str) -> list[Path]:
    evolved = Path(IMAGES_DIR) / "cards" / f"{card}_ev1.jpg"
    # `ice_*` must not pick up another card's picture: the suffix has no "_".
    ours = [p for p in sorted(ASSETS.glob(f"{card}_*.png")) if "_" not in p.stem[len(card) + 1:]]
    return ([evolved] if evolved.exists() else []) + ours


class HandReader(CardDetector):
    def __init__(self, cards, **options):
        super().__init__(cards, **options)
        self._extra = [(i, self._calculate_multi_hash(Image.open(path)))
                       for i, card in enumerate(self.cards) for path in extra_pictures(card.name)]

    def _detect_cards(self, image):
        crops = [image.crop(position) for position in CARD_CONFIG]
        hashes = np.array([self._calculate_hash(crop) for crop in crops]).T
        diffs = np.mean(np.amin(np.abs(hashes - self.card_hashes), axis=1), axis=1).T
        for i, multi_hash in self._extra:
            other = np.mean(np.amin(np.abs(hashes - multi_hash[:, :, None]), axis=0), axis=0)
            diffs[:, i] = np.minimum(diffs[:, i], other)
        _, chosen = linear_sum_assignment(diffs)
        return [self.cards[i] for i in chosen], crops
