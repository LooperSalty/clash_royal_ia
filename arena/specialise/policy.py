"""Drawing actions, on the GPU, for a whole batch of seats."""
from __future__ import annotations

import json

import torch

from arena.engine import KIT
from apex18m_decision import Settings

SETTINGS = Settings(**json.loads((KIT / "weights" / "decision.json").read_text(encoding="utf-8"))["settings"])


def _log_probs(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().log_softmax(-1)


def log_prob(act: torch.Tensor, tile: torch.Tensor, slot: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Log-probability of a drawn action: its option, and its tile when it is a card."""
    card = (slot >= 1) & (slot <= 4)
    hand = (slot - 1).clamp(0, 3)
    chosen = _log_probs(tile[torch.arange(len(slot), device=slot.device), hand])
    return (_log_probs(act).gather(1, slot[:, None]).squeeze(1)
            + chosen.gather(1, cell[:, None]).squeeze(1) * card)


def draw(act: torch.Tensor, tile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    slot = torch.multinomial(act.float().softmax(-1), 1).squeeze(1)
    hand = (slot - 1).clamp(0, 3)
    cells = tile[torch.arange(len(slot), device=slot.device), hand]
    cell = torch.multinomial(cells.float().softmax(-1), 1).squeeze(1)
    return slot, cell * ((slot >= 1) & (slot <= 4))


def calibrate(act: torch.Tensor, tile: torch.Tensor, words: torch.Tensor, cfg: Settings = SETTINGS):
    """`gate_sharp`, the published way to play: apex18m_decision.gate_logits and its temperatures, batched.

    Its spell-finish rule is left out: it is a fixed script, the same for both players.
    """
    options = act[:, 1:].float()
    legal = options > -1e8
    mass = torch.logsumexp(options.masked_fill(~legal, -1e9), 1)
    sharp = (options / cfg.o).masked_fill(~legal, -1e9)
    sharp = (sharp - torch.logsumexp(sharp, 1, keepdim=True) + mass[:, None]).masked_fill(~legal, -1e9)
    mana = words[:, 186].float() * 1e-4
    push = cfg.b + cfg.u * ((mana - 9.2) / 0.7).clamp(0, 1) + cfg.q * ((mana - 6) / 3).clamp(-1, 1)
    wait = act[:, 0].float() - (cfg.g - 1) * (mass - act[:, 0] - cfg.p) - push
    wait = torch.where(legal.any(1), wait, act[:, 0].float())
    spell = (words[:, 176:177] >> torch.arange(12, 16, device=words.device)) & 1
    heat = torch.where(spell.bool(), cfg.s, cfg.t)
    return torch.cat((wait[:, None], sharp), 1), torch.where(tile > -1e8, tile / heat[..., None], tile)
