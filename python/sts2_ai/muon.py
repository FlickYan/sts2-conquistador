"""Newton-Schulz Muon Optimizer for 2D Hidden Transformer/MLP Weights (Hybrid Muon + AdamW).

Inspired by Jordan et al. (2024), Liu et al. (2025, Moonlight RMS scaling `0.2 * sqrt(max(m, n))`),
and AlphaDefect's hybrid PPO setup:
  - Orthogonalizes Nesterov momentum updates for 2D hidden Linear weights & MultiheadAttention
    `in_proj_weight` (chunked cleanly into Q/K/V matrices).
  - Keeps embeddings, output heads, biases, LayerNorm, and ReZero scalar gates on fused AdamW.
  - Zero-sync GPU-side non-finite gradient guard (`ok` 0-D tensor) prevents NaN parameter corruption.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch import nn


def select_muon_params(net: nn.Module, min_dim: int = 64) -> list[tuple[str, nn.Parameter, int]]:
    """Select 2D hidden weights `(name, param, chunks)` for Muon; everything else stays on AdamW."""
    seq_last_linears: set[str] = set()
    for mn, m in net.named_modules():
        if isinstance(m, nn.Sequential):
            lins = [f"{mn}.{cn}" if mn else cn for cn, c in m.named_children() if isinstance(c, nn.Linear)]
            if lins:
                seq_last_linears.add(lins[-1])

    out: list[tuple[str, nn.Parameter, int]] = []
    for mn, m in net.named_modules():
        if isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None and m.in_proj_weight.requires_grad:
            out.append((f"{mn}.in_proj_weight", m.in_proj_weight, 3))
        elif (
            isinstance(m, nn.Linear)
            and mn not in seq_last_linears
            and min(m.weight.shape) >= min_dim
            and m.weight.requires_grad
            and not mn.endswith("out_proj")
            and not mn.endswith("value_head")
            and not mn.endswith("aux_head")
            and not mn.endswith("aux_hp_head")
            and not mn.startswith("card_sem_")  # zero-init semantic adapters: AdamW (Muon's fixed-norm step would shock them)
        ):
            out.append((f"{mn}.weight", m.weight, 1))
    return out


def newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration in bf16/fp32 approximating U * V^T."""
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = g.is_cuda and torch.cuda.is_bf16_supported()
    x = g.bfloat16() if use_bf16 else g.float()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * (s @ s)) @ x
    return x.mT if tall else x


class MuonOptimizer:
    """Lightweight batched Muon optimizer paired with AdamW for non-hidden parameters."""

    def __init__(
        self,
        items: list[tuple[str, nn.Parameter, int]],
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms: float = 0.2,
        weight_decay: float = 1e-4,
    ) -> None:
        self.items = items
        self.param_ids = {id(p) for _, p, _ in items}
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.rms = float(rms)
        self.weight_decay = float(weight_decay)
        self.buf: dict[str, torch.Tensor] = {n: torch.zeros_like(p, dtype=torch.float32) for n, p, _ in items}
        self.by_shape: dict[tuple[int, int], list[tuple[str, nn.Parameter, int]]] = defaultdict(list)
        for n, p, k in items:
            self.by_shape[(p.shape[0] // k, p.shape[1])].append((n, p, k))

    @torch.no_grad()
    def step(self, ok: torch.Tensor) -> None:
        """Apply orthogonalized momentum step gated by GPU 0-D bool/float `ok` (zero host sync)."""
        okf = ok.float()
        mu = self.momentum
        for (m, n), group in self.by_shape.items():
            active = [x for x in group if x[1].grad is not None]
            if not active:
                continue
            us: list[torch.Tensor] = []
            for name, p, k in active:
                g = torch.nan_to_num(p.grad.float(), nan=0.0, posinf=0.0, neginf=0.0)
                buf = self.buf[name]
                buf.lerp_(g, okf * (1.0 - mu))
                u = g.lerp(buf, mu) if self.nesterov else buf
                us.append(u.view(k, m, n))
            orth = newton_schulz_orthogonalize(torch.cat(us, dim=0), self.ns_steps)
            step_scale = okf * (-self.lr * self.rms * (max(m, n) ** 0.5))
            wd_factor = 1.0 - okf * (self.lr * self.weight_decay)
            off = 0
            for _name, p, k in active:
                if self.weight_decay > 0.0:
                    p.mul_(wd_factor.to(p.dtype))
                p.add_(orth[off : off + k].reshape(p.shape).to(p.dtype) * step_scale.to(p.dtype))
                p.grad = None  # Clear grad so paired AdamW skips Muon-owned params automatically
                off += k

    def state_dict(self) -> dict[str, Any]:
        return {
            "buf": {n: b.detach().cpu() for n, b in self.buf.items()},
            "lr": self.lr,
            "momentum": self.momentum,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> int:
        n_ok = 0
        for n, b in (sd.get("buf") or {}).items():
            if n in self.buf and self.buf[n].shape == b.shape:
                self.buf[n].copy_(b.to(self.buf[n].device))
                n_ok += 1
        return n_ok
