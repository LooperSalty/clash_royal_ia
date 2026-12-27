"""AIs behind one interface: `reset(seat, deck, seed)`, `act(match, words, effects, view) -> (slot, tile)`.

slot 0 waits, 1-4 plays that hand card on tile y * 18 + x (own frame), 5-6 uses an ability.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np

from arena.engine import ACTOR, HOG, KIT, ROOT, WAIT

COMMAND_DELAY = 20          # an enemy card is public once it lands
HOG_SPECIALIST = "FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist2.pt"
SCREEN_COPY = ROOT / "tmp" / "rl" / "apex_live" / "best.npz"      # arena/live/train.py
EVERLIGHT = "FirstLight_CR_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt"


class Apex:
    """CR-Kata-v2's Apex-18M with its `gate_sharp` decision rule."""

    def __init__(self, device: str = "cpu", weights=ACTOR):
        from apex18m_decision import Settings
        from apex18m_torch import Apex18MActor
        meta = json.loads((KIT / "weights" / "decision.json").read_text(encoding="utf-8"))
        self.actor = Apex18MActor(weights, device=device)
        self.settings = Settings(**meta["settings"])

    def reset(self, seat, deck, seed):
        from apex18m_torch import init_seat_rng
        self.rng = init_seat_rng(seed, seat)

    def act(self, match, words, effects, view):
        from apex18m_decision import sample_action
        slot, tile, self.rng = sample_action(self.actor, words, effects, self.rng, self.settings)
        return slot, tile


class ApexLive(Apex):
    """Apex fed only what the live bot sees (arena/live/mask.py)."""

    def __init__(self, noisy: bool = True, effects: bool = False, device: str = "cpu", weights=ACTOR):
        super().__init__(device, weights)
        self.noisy, self.effects = noisy, effects

    def reset(self, seat, deck, seed):
        super().reset(seat, deck, seed)
        self.errors = np.random.default_rng(seed * 2 + seat) if self.noisy else None

    def act(self, match, words, effects, view):
        from arena.live.mask import live_view
        return super().act(match, live_view(words, self.errors), effects if self.effects else np.zeros_like(effects), view)


class FirstLight:
    """A FirstLight model on Hog 2.6, through the live bot's observation code.

    Its two branches are the same Python package, so one process holds only one.
    """

    def __init__(self, checkpoint: str, sample: bool = False, play_delay: int = 0):
        folder = checkpoint.split("/")[0]
        if "native_runner" in sys.modules and os.environ.get("FIRSTLIGHT_DIR", "FirstLight_CR") != folder:
            raise RuntimeError("two FirstLight branches cannot meet in one process; use a common opponent")
        os.environ["FIRSTLIGHT_DIR"] = folder
        self.play_delay = play_delay
        sys.path.insert(0, str(ROOT / "scripts"))
        import torch
        from brain import firstlight_obs, firstlight_v4_adapter
        from brain.royalefish_adapter import NAME_MAP, UNIT_MAP
        self.torch, self.obs = torch, firstlight_obs
        self.slug = {sim: slug for slug, sim in NAME_MAP.items()
                     if slug not in UNIT_MAP and firstlight_obs.card_id(slug) is not None}
        self.policy = firstlight_v4_adapter.load_specialist(str(ROOT / "vendor" / checkpoint))
        self.policy.sample = sample

    def _ours(self, card):
        # an empty hand slot (its card just left) reads as unreadable
        return "barbarian_barrel" if card in ("Log", "BarbLog") else self.slug.get(card, "blank")

    def reset(self, seat, deck, seed):
        if sorted(self._ours(c) for c in deck) != sorted(self._ours(c) for c in HOG):
            raise ValueError("only wired for Hog 2.6")
        self.seat, self.deck, self.episode = seat, [self._ours(c) for c in deck], f"{seed}-{seat}"
        self.forms = [{"musketeer": 2, "cannon": 1, "skeletons": 1}.get(c, 0) for c in self.deck]
        self.state, self.tracks, self.next_id = self.policy.initial_state(), [], 1000
        self.torch.manual_seed(seed * 2 + seat)

    def _identify(self, units):
        """Stable ids: the nearest unit of the same card and side in the last view."""
        free, tracks = list(self.tracks), []
        for unit in units:
            near = [t for t in free if t[1].card == unit.card and t[1].mine == unit.mine
                    and abs(t[1].x - unit.x) + abs(t[1].y - unit.y) < 1.5]
            if near:
                best = min(near, key=lambda t: abs(t[1].x - unit.x) + abs(t[1].y - unit.y))
                free.remove(best)
                tracks.append((best[0], unit))
            else:
                tracks.append((self.next_id, unit))
                self.next_id += 1
        self.tracks = tracks

    def act(self, match, words, effects, view):
        if view.tick < 90:                  # the model was trained to start deciding there
            return WAIT
        units = [u for u in view.units if u.kind in ("troop", "building") and u.card in self.slug]
        self._identify(sorted(units, key=lambda u: not u.mine))
        seen = [NS(unit=NS(name=self.slug[u.card]), hp_left=u.hp,
                   position=NS(tile_x=u.x - 0.5, tile_y=u.y - 0.5)) for _, u in self.tracks]
        ours = sum(u.mine for _, u in self.tracks)
        history = [(tick, 0 if seat == self.seat else 1,
                    self._ours(card) if seat == self.seat else self.slug[card], 0,
                    x if seat == self.seat else 17 - x, y if seat == self.seat else 31 - y)
                   for tick, seat, card, x, y in match.plays
                   if card in self.slug and (seat == self.seat or tick + COMMAND_DELAY <= view.tick)]
        towers = {f"{side}_{who}": view.towers[key, side][1]
                  for who, key in (("ally", "mine"), ("enemy", "enemy")) for side in ("left", "right")}
        obs = self.obs.build_observation_v1(
            allies=seen[:ours], enemies=seen[ours:], our_elixir=int(view.elixir), elapsed_s=view.tick / 20,
            overtime=view.overtime, tower_hp=towers, hand=[self._ours(c) for c in view.hand],
            next_card=self._ours(view.next_card) if view.next_card else None, history=history,
            deck_names=self.deck, forms=self.forms, episode_id=self.episode,
            play_delay=self.play_delay)
        if len(obs.entities) == len(self.tracks):
            obs = replace(obs, entities=tuple(replace(e, entity_id=i) for e, (i, _) in zip(obs.entities, self.tracks)))
        action, self.state, _info = self.policy.act(obs, self.state)
        if action is None:
            return WAIT
        slot, x, y = action
        return (slot + 1, y * 18 + x) if view.playable[slot] and view.tiles[slot, y, x] else WAIT


def _rebuilt(**options):
    from arena.live.players import ApexRebuilt
    return ApexRebuilt(**options)


PLAYERS = {
    "apex-rebuilt": _rebuilt,                                              # our vision, the position set up in the engine
    "apex-rebuilt-calm": lambda: _rebuilt(enemy_floor=7.0),
    "apex-rebuilt-perfect": lambda: _rebuilt(noisy=False),
    "apex": Apex,
    "apex-blind-future": lambda: ApexLive(noisy=False, effects=True),      # the masked packet, simulation kept
    "apex-screen": lambda: ApexLive(noisy=False),                          # a perfect eye
    "apex-untaught": ApexLive,                                             # our vision, the published weights
    "apex-live": lambda: ApexLive(weights=SCREEN_COPY),                    # our vision, taught to play from it
    "firstlight-hog": lambda: FirstLight(HOG_SPECIALIST),
    "firstlight-hog-sample": lambda: FirstLight(HOG_SPECIALIST, sample=True),
    "everlight": lambda: FirstLight(EVERLIGHT, play_delay=COMMAND_DELAY),
    "everlight-sample": lambda: FirstLight(EVERLIGHT, sample=True, play_delay=COMMAND_DELAY),
}
