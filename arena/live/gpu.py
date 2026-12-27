"""mask.live_view on the GPU, and a network that only ever sees through it."""
from __future__ import annotations

import torch

from arena.live import mask as M

NOWHERE = -1                                    # 0xFFFFFFFF as int32


def _bf16(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.bfloat16).view(torch.int16)


def live_words(words: torch.Tensor, errors: M.Errors | None = M.Errors(),
               generator: torch.Generator | None = None) -> torch.Tensor:
    """[B, 3712] int32 packets as the live bot would have built them. `errors` None: a perfect eye."""
    batch, device = words.clone(), words.device
    f = batch[:, M.DYNAMIC:M.DYNAMIC + 88 * 32].contiguous().view(torch.int16).view(len(batch), 88, 64)
    one = _bf16(torch.ones((), device=device))
    draw = lambda shape: torch.rand(shape, device=device, generator=generator)  # noqa: E731
    units, heads = f[:, M.UNITS], batch[:, M.UNITS]
    xy = batch[:, M.NOW_XY + 6:M.NOW_XY + 48]
    gone = (units[..., 9] == 0) | ((heads >> 16) & 1 == 0) | (xy == NOWHERE)
    if errors is not None:
        gone = gone | (draw(gone.shape) < errors.missed)
        flip = draw(gone.shape) < errors.flipped
        units[..., 0] = torch.where(flip, torch.where(units[..., 0] == 0, one, 0), units[..., 0])
        shift = torch.randn((*xy.shape, 2), device=device, generator=generator) * errors.shift * 1000
        x = ((xy & 0xFFFF) + shift[..., 0]).clamp(0, 18000).int()
        y = (((xy >> 16) & 0xFFFF) + shift[..., 1]).clamp(0, 32000).int()
        xy.copy_(x | y << 16)
        units[..., 1], units[..., 2] = _bf16((x / 9000.0 - 1).abs()), _bf16(y / 32000.0)
    units[gone], heads[gone], xy[gone] = 0, 0, NOWHERE
    for tokens, kept in ((units, M.UNIT_KEPT), (f[:, M.ENTITY:M.ENTITY + 6], M.TOWER_KEPT)):
        away = torch.ones(64, dtype=torch.bool, device=device)
        away[list(kept)] = False
        tokens[..., away] = 0
        there = tokens[..., 9] != 0
        for column, source in M.LATER_COLUMNS:
            tokens[..., column] = tokens[..., source]
        for column in M.ALIVE_COLUMNS:
            tokens[..., column] = torch.where(there, one, 0)
    everywhere = batch[:, M.NOW_XY:M.NOW_XY + 48].clone()
    present = everywhere != NOWHERE
    all_heads = batch[:, M.ENTITY:M.ENTITY + 48]
    all_heads &= 0x1FFFF
    all_heads |= present.int() << 17 | (present & ((everywhere & 0xFFFF) > 9000)).int() << 18
    batch[:, M.LATER_XY:M.LATER_XY + 48] = everywhere
    batch[:, M.LATER_XY + 48:M.LATER_XY + 96] = everywhere
    kept = torch.zeros(64, dtype=torch.bool, device=device)
    kept[list(M.GLOBAL_KEPT)] = True
    f[:, 0, ~kept] = 0
    for column, value in M.OPPONENT_ELIXIR.items():
        f[:, 0, column] = _bf16(torch.tensor(value, device=device))
    if errors is not None:
        missed = draw((len(batch), 16)) < errors.event
        f[:, M.RECENT][missed] = 0
        batch[:, M.RECENT][missed] = 0
        batch[:, M.RECENT_XY][missed] = NOWHERE
    for tokens, places in ((M.PENDING, M.PENDING_XY), (M.CYCLE, M.CYCLE_XY)):
        f[:, tokens] = 0
        batch[:, tokens] = 0
        batch[:, places] = NOWHERE
    batch[:, 185] = 0
    elixir = batch[:, 186] // 10000
    batch[:, 186] = elixir * 10000
    f[:, 0, 4] = f[:, 0, 5] = _bf16(elixir.float() / 10.0)
    f[:, 0, 6] = 0
    hand = f[:, M.HAND]
    costs = hand[..., 0].contiguous().view(torch.bfloat16).float()
    hand[..., 4] = _bf16(((costs * 10).round() - elixir[:, None]).clamp_min(0) / 10.0)
    hand[..., 2] = 0
    f[:, M.QUEUE, 3] = f[:, M.QUEUE, 11] = 0
    flags = batch[:, 176] & ~(1 << 16 | 1 << 17 | 1 << 19)
    playable = (flags & 0x3F) != 0
    batch[:, 176] = (flags | (elixir >= 10).int() << 16 | ((elixir >= 8) & playable).int() << 17
                     | ((elixir >= 10) & playable).int() << 19)
    f[:, M.META, list(M.META_HIDDEN)] = 0
    batch[:, M.DYNAMIC:M.DYNAMIC + 88 * 32] = f.reshape(len(batch), -1).contiguous().view(torch.int32)
    return batch


class Screen(torch.nn.Module):
    """`net` behind the screen: full packets in, the simulated future never reaches it."""

    def __init__(self, net, errors: M.Errors | None = M.Errors()):
        super().__init__()
        self.net, self.errors = net, errors

    def forward(self, words, effects):
        return self.net(live_words(words, self.errors), torch.zeros_like(effects))
