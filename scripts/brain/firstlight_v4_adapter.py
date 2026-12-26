"""FirstLight V4 Hog 2.6 specialist, one decision per call, pure torch.

    policy = load_specialist()
    state = policy.initial_state()                        # once per match
    action, state, info = policy.act(observation, state)  # every 5 ticks (0.25 s)

``action``: ``None`` (wait) or ``(card_slot, tile_x, tile_y)``.
  card_slot  0..3, the value of ``metadata["hand_slot_by_card"][card_id]``.
  tile_x     0..17, left to right.   tile_y  0..31, 0 = our back line.
``info``: ``p_act`` (gate probability of playing), ``value`` (critic),
  ``card_id``, ``inference_ms``, and ``actions``: up to TWO plays of this turn,
  each ``{kind, slot, card_id, tile_x, tile_y, delay_ms}`` (``action`` is the
  first card play), and ``forced``.

Env ``HASTYCR_FL_PACT`` (float, unset = off): when the gate says wait but
``p_act`` >= this value, the model's best card and tile are played anyway.
Env ``HASTYCR_FL_SAMPLE=1``: draw gate, card and tile from the model's own
probabilities (FirstLight's ``--sample``) instead of taking the most likely.

ObservationV1 required from the caller (native_runner.contracts). We are always
owner 0; positions are world units = tiles * 1000 (18000 x 32000), y=0 our side.
  tier="fair", owner=0, episode_id=<str, new one per match>
  tick      20 per second since match start, never decreasing (training
            starts deciding at tick 90)
  phase     "regulation" | "overtime"
  time      {"remaining_ms": max(0, 6000 - tick) * 50, "elixir_multiplier": 1/2/3}
  players   two PlayerStateV1:
    owner=0: private_state_visible=True, elixir_exact, elixir_visible, deck
             (8 raw card ids), hand (4 ids), next_card, cycle (the deck cards
             not in hand), crowns, metadata={
               "hand_slot_by_card": {str(card_id): slot} for the hand,
               "hand_runtime_by_slot": {str(slot): {"form_code": f}},
               "form_availability": 8 ints aligned on deck (0 base, 1 evo,
                                    2 hero), optional, default all 0}
    owner=1: revealed_cards (ids seen so far, at most 8), crowns
  towers    TowerStateV1: entity_id, owner, tower_kind ("king" |
            "princess_left" | "princess_right"), position, hitpoints,
            max_hitpoints, tower_troop_id=159000000 (None for the king)
  entities  EntityStateV1: entity_id (stable across frames), owner, card_id
            (card that spawned it), entity_kind ("troop" | "building" |
            "projectile"), position, hitpoints, max_hitpoints
  action_mask ActionMaskV1:
    kinds={"wait": True, "play_card": True}
    hand_slots=4 bools
    placement_masks={str(slot): {"card_id", "effective_cost", "form_code"
        (same as hand_runtime_by_slot), "row_major": 32 rows (y) x 18 (x) bools}}
        for every slot that is True; buildings (cannon) also need
        "footprint_width_tiles" and "footprint_height_tiles" (3, 3)
    reasons={"effective_elixir": elixir, "reserved_elixir": 0.0}
    ability_sources=() : abilities are not wired here
events and every other field may stay empty.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor" / os.environ.get("FIRSTLIGHT_DIR", "FirstLight_CR")))

import torch  # noqa: E402

from native_runner.contracts import ActionKind  # noqa: E402
from native_runner.training.v4 import factory  # noqa: E402
from native_runner.training.v4.decoding import ShadowCandidateLegality, decode_action_sequence_v4  # noqa: E402
from native_runner.training.v4.policy_session import load_policy_v4  # noqa: E402
from native_runner.training.v4.tensorizer import UniversalObservationTensorizerV4  # noqa: E402
from native_runner.training.v4.tensors import CANDIDATE_DEPLOY  # noqa: E402

CHECKPOINT = "vendor/FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist2.pt"
OWNER = 0


def load_specialist(path: str = CHECKPOINT, device: str = "cpu") -> V4Policy:
    file = Path(path)
    if not file.is_absolute() and not file.exists():
        file = ROOT / file
    return V4Policy(load_policy_v4(file, device=device), device)


def _tensorizer(deck: tuple[int, ...], forms: tuple[int, ...]) -> UniversalObservationTensorizerV4:
    bundle = factory.production_semantic_bundle()
    # shortcut: no public tracker (it needs the opponent's 8 cards), so enemy elixir and
    # enemy cycle are fed as "unknown"; add one once the opponent deck is identified.
    return UniversalObservationTensorizerV4(
        actor_owner=OWNER,
        card_catalog=bundle.card_catalog,
        ability_catalog=bundle.ability_catalog,
        entity_archetype_catalog=bundle.entity_archetype_catalog,
        effect_catalog=bundle.effect_catalog,
        card_specs=bundle.card_specs,
        deck=deck,
        deck_roles=factory.deck_roles_from_form_availability(deck, forms),
    )


class V4Policy:
    """One match at a time: card memory lives here, LSTM memory in ``state``."""

    def __init__(self, loaded, device: str) -> None:
        self.model = loaded.model
        self.sha256: str = loaded.checkpoint_sha256
        self.device = torch.device(device)
        self._tensorizer: UniversalObservationTensorizerV4 | None = None
        self._episode_id: str | None = None
        threshold = os.environ.get("HASTYCR_FL_PACT")
        self.force_p_act = float(threshold) if threshold else None
        self.sample = os.environ.get("HASTYCR_FL_SAMPLE") == "1"

    def initial_state(self):
        self._tensorizer = None
        return self.model.initial_state(1, device=self.device)

    @torch.inference_mode()
    def act(self, obs_v1, state):
        if obs_v1.owner != OWNER:
            raise ValueError("this adapter only plays owner 0 (our side at y=0)")
        started = time.perf_counter()
        first = self._tensorizer is None or obs_v1.episode_id != self._episode_id
        if first:
            me = next(p for p in obs_v1.players if p.owner == OWNER)
            tensorizer = _tensorizer(me.deck, tuple(me.metadata.get("form_availability", (0,) * 8)))
            tensorizer.start_episode(obs_v1)
            self._tensorizer, self._episode_id = tensorizer, obs_v1.episode_id
        tensorizer = self._tensorizer
        batch = tensorizer.tensorize(obs_v1, validate=False)
        model_batch = batch.to_model_input(self.device)
        context = self.model.forward(
            model_batch, state, episode_start=torch.tensor([first], device=self.device), validate=False
        )
        output = self.model._select_action(model_batch, context, sample=self.sample, validate=False)
        acted = bool(output.actions.gate[0])
        gate_probability = math.exp(float(output.action_components.gate_log_prob[0]))
        p_act = gate_probability if acted else 1.0 - gate_probability
        forced = False
        if not acted and self.force_p_act is not None and p_act >= self.force_p_act:
            deploy = batch.candidates.variant == CANDIDATE_DEPLOY  # cards only, never abilities
            legal = ShadowCandidateLegality(batch.candidates, tensorizer.config).candidate_mask()
            if (legal & deploy).any():
                batch = replace(batch, candidates=replace(batch.candidates, mask=batch.candidates.mask & deploy))
                output = self.model.act_after_preselected_act(
                    batch.to_model_input(self.device), context, validate=False  # heads only, no re-encoding
                )
                forced = True
        decoded = decode_action_sequence_v4(
            output.actions,
            batch.candidates,
            row=0,
            observation=obs_v1,
            catalog=tensorizer.catalog,
            deck=tensorizer.deck,
            card_costs=tensorizer.card_costs,
            ability_id_by_vocab_id=tensorizer.ability_id_by_vocab_id,
            config=tensorizer.config,
        )
        tensorizer.record_action(output.actions, batch, validate=False)

        plays = [
            {
                "kind": a.kind.value,
                "slot": a.hand_slot,
                "card_id": a.card_id,
                "tile_x": a.target_grid[0],
                "tile_y": a.target_grid[1],
                "delay_ms": a.metadata["policy_delay_offset_ms"],
            }
            if a.kind == ActionKind.PLAY_CARD
            else {"kind": a.kind.value, "source_entity": a.source_entity}
            for a in decoded.actions
            if a.kind != ActionKind.WAIT
        ]
        card = next((p for p in plays if p["kind"] == ActionKind.PLAY_CARD.value), None)
        info = {
            "p_act": p_act,
            "forced": forced,
            "value": float(output.value[0]),
            "card_id": card and card["card_id"],
            "actions": plays,
            "inference_ms": (time.perf_counter() - started) * 1000.0,
        }
        action = card and (card["slot"], card["tile_x"], card["tile_y"])
        return action, output.next_state, info
