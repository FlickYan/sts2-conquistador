"""Version-Adaptive Entity-Attention Macro Value Network V_theta(s).

Predicts:
  1. Calibrated win probability P(Victory | s)
  2. Act 1 / Act 2 / Act 3 clear probabilities [P(Act1), P(Act2), P(Act3)]
  3. Expected normalized final floor E[FinalFloor / 52 | s]

Uses permutation-invariant multi-head attention over card entity features
derived dynamically from `data/meta/latest.json` (no hardcoded card IDs),
so it survives STS2 balance patches and generalizes to new cards.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .features import CARD_FEAT_DIM, GLOBAL_FEAT_DIM, MACRO_RELIC_DIM, encode_card, encode_global_state, encode_relic_features
from .metadata import GameMetadata

MAX_DECK_TOKENS = 48
MACRO_GLOBAL_DIM = GLOBAL_FEAT_DIM + MACRO_RELIC_DIM  # 22 + 20 = 42


def encode_entity_macro_sample(state: dict[str, Any], meta: GameMetadata) -> tuple[list[float], list[list[float]]]:
    """Return (global_vec[42], card_vecs[N x 28]) for Entity-Attention Value Network."""
    g = encode_global_state(state) + encode_relic_features(state, meta, for_combat=False)
    deck = (state.get("player") or {}).get("deck") or []
    cards = [encode_card(c, meta) for c in deck[:MAX_DECK_TOKENS]]
    if not cards:
        cards = [[0.0] * CARD_FEAT_DIM]
    return g, cards


def collate_entity_batch(
    samples: list[tuple[list[float], list[list[float]]]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length deck entity lists into (global_t, cards_t, key_padding_mask)."""
    bsz = len(samples)
    max_len = max(len(s[1]) for s in samples)
    g_tensor = torch.tensor([s[0] for s in samples], dtype=torch.float32, device=device)
    c_tensor = torch.zeros((bsz, max_len, CARD_FEAT_DIM), dtype=torch.float32, device=device)
    pad_mask = torch.ones((bsz, max_len), dtype=torch.bool, device=device)
    for i, (_, cards) in enumerate(samples):
        n = len(cards)
        c_tensor[i, :n, :] = torch.tensor(cards, dtype=torch.float32, device=device)
        pad_mask[i, :n] = False
    return g_tensor, c_tensor, pad_mask


class Sts2EntityValueNet(nn.Module):
    """Lightweight (~550K param) Entity-Attention Value Network for STS2 Macro Rating."""

    def __init__(
        self,
        card_dim: int = CARD_FEAT_DIM,
        global_dim: int = MACRO_GLOBAL_DIM,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.card_proj = nn.Sequential(
            nn.Linear(card_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.deck_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        # Attention pooling query conditioned on global state
        self.pool_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.05, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 5),  # [win_logit, act1_logit, act2_logit, act3_logit, progress_logit]
        )

    def forward(
        self,
        g: torch.Tensor,
        cards: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        g_emb = self.global_proj(g)              # [B, D]
        c_emb = self.card_proj(cards)            # [B, L, D]
        enc = self.deck_encoder(c_emb, src_key_padding_mask=pad_mask)  # [B, L, D]

        # Global-conditioned attention pooling over deck cards
        q = g_emb.unsqueeze(1)                   # [B, 1, D]
        attn_pool, _ = self.pool_attn(q, enc, enc, key_padding_mask=pad_mask, need_weights=False)
        attn_pool = attn_pool.squeeze(1)         # [B, D]

        # Masked mean pooling over deck cards
        valid = (~pad_mask).unsqueeze(-1).float()  # [B, L, 1]
        mean_pool = (enc * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        fused = torch.cat([g_emb, attn_pool, mean_pool], dim=-1)  # [B, 3D]
        return self.head(fused)

    @torch.no_grad()
    def score_states(
        self,
        samples: list[tuple[list[float], list[list[float]]]],
        device: torch.device,
    ) -> list[dict[str, float]]:
        """Batch-evaluate candidate states into expected win rate, act clears, and composite rating."""
        self.eval()
        g, c, mask = collate_entity_batch(samples, device)
        logits = self.forward(g, c, mask)
        probs = torch.sigmoid(logits).cpu().tolist()
        out = []
        for row in probs:
            win_p, a1, a2, a3, prog = row
            # Composite expected value blends calibrated win rate with multi-act progression
            # (crucial when win_p is still climbing on A10!)
            composite = 0.45 * win_p + 0.25 * a3 + 0.15 * a2 + 0.10 * a1 + 0.05 * prog
            out.append({
                "win_prob": win_p,
                "act1_clear": a1,
                "act2_clear": a2,
                "act3_clear": a3,
                "progress": prog,
                "composite": composite,
            })
        return out
