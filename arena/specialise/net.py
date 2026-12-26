"""Apex-18M as trainable parameters, with a value head, saved back in its own format.

The forward pass is the published one (vendor/CR-Kata-v2/runtime/apex18m_torch.py). It
works on expanded copies of its mirrored weights; here the stored halves are the
parameters and are expanded on every pass, so left-right symmetry survives training.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from arena.engine import ACTOR, ROOT


def _published():
    """The repository's model file: the kit's older one has no forward pass on tensors."""
    path = ROOT / "vendor" / "CR-Kata-v2" / "runtime" / "apex18m_torch.py"
    spec = importlib.util.spec_from_file_location("apex18m_torch_repo", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module             # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


_model = _published()
VALUE_BINS, VALUE_KEY, Apex18MActor = _model.VALUE_BINS, _model.VALUE_KEY, _model.Apex18MActor

CENTRES = torch.arange(VALUE_BINS) * 0.06 - 1.5
_forward = Apex18MActor.forward_tensors.__wrapped__       # without its inference_mode


def _expand(name: str, w: torch.Tensor) -> torch.Tensor:
    """The mirrored weight a stored half stands for, as Apex18MActor builds it."""
    if name.endswith("_half") and name.startswith("2_grid/"):
        if w.ndim == 1:
            return w.repeat(2)
        if w.ndim == 4:
            return torch.cat((w, w.roll(w.size(2) // 2, 2).flip(1)), 3).permute(3, 2, 0, 1)
        if "_lb_" not in name:
            return torch.cat((w, w.roll(w.size(0) // 2, 0)), 1)
    elif name == "4_heads/fine_sym_dw":
        return torch.cat((w, w[:, :1]), 1).permute(3, 2, 0, 1)
    return w


class ApexNet(torch.nn.Module):
    def __init__(self, actor: Path = ACTOR, device: str = "cuda"):
        super().__init__()
        self.actor = Apex18MActor(actor, device=device, compensated_bf16=False)
        for name in ("static", "geo", "xc", "yc", "even_ok"):       # built in inference mode: unusable in autograd
            setattr(self.actor, name, getattr(self.actor, name).clone())
        with np.load(actor) as archive:
            stored = {k: archive[k].copy() for k in archive.files if k != "STATIC_TAB"}
            self.table = archive["STATIC_TAB"].copy()
        self.names = list(stored)
        self.weights = torch.nn.ParameterList(
            torch.nn.Parameter(torch.tensor(stored[k], device=device)) for k in self.names)
        self.value = torch.nn.Parameter(torch.zeros(self.actor.cfg.d_plan, VALUE_BINS + 3, device=device))
        # The value head reads the network without teaching it: on 2026-12-25 its gradient
        # alone moved the policy, and the copy fell from 57% to 3% in 160 updates.
        linear = self.actor._lin
        self.actor._lin = lambda x, key: x.detach() @ self.value if key == VALUE_KEY else linear(x, key)
        self.register_buffer("centres", CENTRES.to(device), persistent=False)

    def forward(self, words: torch.Tensor, effects: torch.Tensor):
        """(option logits [B, 7], tile logits [B, 4, 576], value logits [B, 51]); illegal ones are -1e9."""
        self.actor.p = {k: _expand(k, w) for k, w in zip(self.names, self.weights)}
        self.actor.p[VALUE_KEY] = self.value
        act, tile, value = _forward(self.actor, words, effects.flatten(1), return_value=True)
        return act, tile, value[:, :VALUE_BINS]

    def expected(self, value_logits: torch.Tensor) -> torch.Tensor:
        return (value_logits.softmax(-1) * self.centres).sum(-1)

    def export(self, path: Path, note: str) -> None:
        """An actor file Apex18MActor loads and checks like the published one."""
        path = Path(path)
        arrays = {k: np.ascontiguousarray(w.detach().float().cpu().numpy(), "<f4")
                  for k, w in zip(self.names, self.weights)}
        digest = hashlib.sha256()
        for key in sorted(arrays):
            digest.update(memoryview(arrays[key]).cast("B"))
        part = path.with_suffix(".part.npz")
        np.savez(part, **arrays, STATIC_TAB=self.table)
        manifest = {**json.loads(ACTOR.with_suffix(".json").read_text(encoding="utf-8")),
                    "actor_sha256": digest.hexdigest(), "npz_sha256": hashlib.sha256(part.read_bytes()).hexdigest(),
                    "update": 0, "derived_from": ACTOR.name, "note": note}
        path.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        part.replace(path)
