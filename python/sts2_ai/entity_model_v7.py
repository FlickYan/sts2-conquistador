"""Brain v7 Decoupled Entity Transformer Actor-Critic (~8.5M params).

Fuses StS-Apotheosis's architectural breakthroughs with STS2-Conquistador's entity representation:
  1. Scaled Shared Entity Transformer Backbone (d_model=256, n_heads=8, n_layers=6, ff_dim=768).
  2. Physically Decoupled Combat vs. Macro Action Heads (π_combat vs. π_macro):
     - Separate act_proj, act_v5_proj, Cross-Attention, Candidate Self-Attention, FFN & logit head.
     - Mathematically prevents macro/card_select supervision gradients from leaking into
       combat play or other macro heads (permanently eliminating the v6.00-v6.02 collapse mode).
  3. Physically Decoupled Dual Value Critics (V_macro(y) & W_combat(x)):
     - V_macro(y): Trained strictly on 30-55 step macro-only trajectories to predict full-run win
       probability & calibrated Act/Progress auxiliary targets.
     - W_combat(x): Trained strictly on combat steps, bootstrapping at combat exit directly from
       V_macro(y_post_combat) so HP loss / potion expenditure automatically maps to win-rate cost.
  4. 100% drop-in compatible with `EntityVocab`, `collate_v4_obs`, and all 5 STS2 characters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
except ImportError:
    torch = None  # type: ignore
    nn = None     # type: ignore
    Categorical = None  # type: ignore

from .entity_obs import (
    ACT_V5_DIM,
    ACTION_NUM_DIM,
    CARD_NUM_DIM,
    ENEMY_NUM_DIM,
    G_V5_DIM,
    GLOBAL_NUM_DIM,
    MAX_ENEMY_POWERS,
    POTION_NUM_DIM,
    RELIC_NUM_DIM,
)
from .entity_vocab import ACTION_TYPE_TO_IDX, ACTION_TYPES, ENTITY_KIND_TO_IDX, ENTITY_KINDS, EntityVocab


@dataclass
class V7ForwardOut:
    logits: Any        # [B, 64] routed legal action logits (masked to -1e9)
    v_macro: Any       # [B] macro state value V(y)
    w_combat: Any      # [B] combat state value W(x)
    value: Any         # [B] routed active value (w_combat in combat, v_macro in macro)
    aux_logits: Any    # [B, 5] calibrated [win, act1, act2, act3, progress] from macro critic
    hp_logit: Any      # [B] post-combat HP fraction logit from combat critic
    in_combat: Any     # [B] bool mask (g_num[:, 22] > 0.5)


if nn is not None:

    class _CandidateActionHead(nn.Module):
        """Dedicated Cross-Attention + Candidate Self-Attention Action Scorer (Combat or Macro)."""

        def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.05) -> None:
            super().__init__()
            self.act_proj = nn.Sequential(
                nn.Linear(32 + 16 + 64 + 48 + ACTION_NUM_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.act_v5_proj = nn.Sequential(
                nn.Linear(ACT_V5_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.act_v5_gate = nn.Parameter(torch.zeros(1))
            self.norm1 = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.self_norm = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.self_gate = nn.Parameter(torch.zeros(1))
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, ff_dim // 2),
                nn.GELU(),
                nn.Linear(ff_dim // 2, d_model),
            )
            self.out_proj = nn.Linear(d_model, 1)

        def forward(
            self,
            a_in: torch.Tensor,
            act_v5: torch.Tensor | None,
            enc: torch.Tensor,
            pad_mask: torch.Tensor,
            act_mask: torch.Tensor,
        ) -> torch.Tensor:
            a_tok = self.act_proj(a_in)
            if act_v5 is not None:
                a_tok = a_tok + self.act_v5_gate * self.act_v5_proj(act_v5)

            a_q = self.norm1(a_tok)
            a_attn, _ = self.cross_attn(a_q, enc, enc, key_padding_mask=pad_mask, need_weights=False)
            a_tok = a_tok + a_attn

            a_sq = self.self_norm(a_tok)
            safe_kpm = ~act_mask
            all_masked = safe_kpm.all(dim=-1, keepdim=True)
            if all_masked.any():
                safe_kpm = safe_kpm.clone()
                safe_kpm[all_masked.squeeze(-1), 0] = False
            a_self, _ = self.self_attn(a_sq, a_sq, a_sq, key_padding_mask=safe_kpm, need_weights=False)
            a_tok = a_tok + self.self_gate * a_self

            a_tok = a_tok + self.ffn(self.norm2(a_tok))
            logits = self.out_proj(a_tok).squeeze(-1)
            return logits.masked_fill(~act_mask, -1e9)


    class _AttentionValueCritic(nn.Module):
        """Dedicated Attention-Pooling Critic Trunk for either Macro V(y) or Combat W(x)."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
            super().__init__()
            self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.pool_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.pool_gate = nn.Parameter(torch.zeros(1))
            self.trunk = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.value_head = nn.Linear(d_model, 1)

        def forward(
            self,
            enc: torch.Tensor,
            pad_mask: torch.Tensor,
            g_out: torch.Tensor,
            mean_out: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = enc.shape[0]
            q = self.pool_query.expand(bsz, -1, -1)
            pooled, _ = self.pool_attn(q, enc, enc, key_padding_mask=pad_mask, need_weights=False)
            hid = self.trunk(torch.cat([g_out, mean_out + self.pool_gate * pooled.squeeze(1)], dim=-1))
            val = self.value_head(hid).squeeze(-1)
            return val, hid


    class Sts2UnifiedEntityAgentV7(nn.Module):
        """Brain v7 Decoupled Entity Transformer (~8.5M params at default d=256, 6L)."""

        ARCH_TAG = "v7_decoupled"

        def __init__(
            self,
            vocab_sizes: dict[str, int],
            d_model: int = 256,
            n_heads: int = 8,
            n_layers: int = 6,
            ff_dim: int = 1024,
            dropout: float = 0.05,
            card_sem_dim: int = 0,
        ) -> None:
            super().__init__()
            self.vocab_sizes = dict(vocab_sizes)
            self.d_model = d_model
            self.n_heads = n_heads
            self.n_layers = n_layers
            self.ff_dim = ff_dim
            self.dropout = dropout

            # Learned entity ID embeddings (0 = PAD, 1 = UNK) — shared across all 5 STS2 characters
            self.card_emb = nn.Embedding(vocab_sizes["cards"], 64, padding_idx=0)
            self.zone_emb = nn.Embedding(5, 16, padding_idx=0)
            self.monster_emb = nn.Embedding(vocab_sizes["monsters"], 48, padding_idx=0)
            self.relic_emb = nn.Embedding(vocab_sizes["relics"], 48, padding_idx=0)
            self.power_emb = nn.Embedding(vocab_sizes["powers"], 32, padding_idx=0)
            self.potion_emb = nn.Embedding(vocab_sizes["potions"], 32, padding_idx=0)
            self.event_emb = nn.Embedding(vocab_sizes["events"], 32, padding_idx=0)
            self.char_emb = nn.Embedding(10, 16, padding_idx=0)
            self.act_type_emb = nn.Embedding(len(ACTION_TYPES) + 2, 32, padding_idx=0)
            self.ent_kind_emb = nn.Embedding(len(ENTITY_KINDS) + 2, 16, padding_idx=0)

            # Segment type embedding for state tokens: 0=global, 1=card, 2=enemy, 3=player_pw, 4=relic, 5=potion
            self.seg_emb = nn.Embedding(6, d_model)

            # Per-entity projections into shared d_model
            self.global_proj = nn.Sequential(
                nn.Linear(GLOBAL_NUM_DIM + 16, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.g_v5_proj = nn.Sequential(
                nn.Linear(G_V5_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.g_v5_gate = nn.Parameter(torch.zeros(1))

            self.card_proj = nn.Sequential(
                nn.Linear(64 + 16 + CARD_NUM_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.enemy_proj = nn.Sequential(
                nn.Linear(48 + ENEMY_NUM_DIM + 33, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.enemy_pw_slot_proj = nn.Sequential(
                nn.Linear(MAX_ENEMY_POWERS * 33, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.enemy_pw_gate = nn.Parameter(torch.zeros(1))
            self.boss_pw_preview_gate = nn.Parameter(torch.zeros(1))
            self.event_relic_gate = nn.Parameter(torch.zeros(1))

            self.player_pw_proj = nn.Sequential(
                nn.Linear(32 + 1, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.relic_proj = nn.Sequential(
                nn.Linear(48 + RELIC_NUM_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.potion_proj = nn.Sequential(
                nn.Linear(32 + POTION_NUM_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

            # Shared Pre-LN Entity Transformer Backbone (6 layers, d=256, 8 heads)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.state_encoder = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )

            # Action entity projection adapters (shared embedding lookup, separate scoring heads)
            self.act_potion_up = nn.Linear(32, 64)
            self.act_relic_up = nn.Linear(48, 64)
            self.act_event_up = nn.Linear(32, 64)

            # Decoupled Combat vs. Macro Action Scorers (π_combat and π_macro)
            self.combat_actor = _CandidateActionHead(d_model, n_heads, ff_dim, dropout=dropout)
            self.macro_actor = _CandidateActionHead(d_model, n_heads, ff_dim, dropout=dropout)

            # Decoupled Macro Critic V(y) and Combat Critic W(x)
            self.macro_critic = _AttentionValueCritic(d_model, n_heads, dropout=dropout)
            self.combat_critic = _AttentionValueCritic(d_model, n_heads, dropout=dropout)

            # Auxiliary calibrated heads anchored to their matching critic trunk
            self.aux_head = nn.Linear(d_model, 5)      # [win, act1, act2, act3, progress] from macro_critic
            self.aux_hp_head = nn.Linear(d_model, 1)   # post-combat hp_frac from combat_critic
            nn.init.zeros_(self.aux_hp_head.weight)
            nn.init.zeros_(self.aux_hp_head.bias)

            # v9.07 LLM Semantic Cards (optional, zero-shock): fixed per-card semantic table + 2 zero-init adapters.
            self.card_sem_dim = 0
            if card_sem_dim > 0:
                self._init_card_sem(int(card_sem_dim))

        # ------------------------------------------------------------------ v9.07 semantic cards
        def _init_card_sem(self, dim: int) -> None:
            """Create `card_sem_table` [n_cards, dim] (buffer) + zero-init `card_sem_state_proj` / `card_sem_macro_proj`.

            * `card_sem_state_proj` is added to EVERY card embedding lookup (state tokens + action candidates),
              so at export time it folds exactly into `card_emb.weight` (no C# change for this part).
            * `card_sem_macro_proj` is added ONLY to card-kind action candidates in non-combat (macro) states,
              so combat logits stay bit-exact while Stage-B (trunk frozen) can still learn from card text.
            Both start at exactly 0 -> outputs are bit-identical to the pre-surgery checkpoint.
            """
            dev = self.card_emb.weight.device
            self.card_sem_dim = int(dim)
            self.register_buffer("card_sem_table", torch.zeros(self.vocab_sizes["cards"], dim, device=dev), persistent=True)
            self.card_sem_state_proj = nn.Linear(dim, 64, bias=False).to(dev)
            self.card_sem_macro_proj = nn.Linear(dim, 64, bias=False).to(dev)
            nn.init.zeros_(self.card_sem_state_proj.weight)
            nn.init.zeros_(self.card_sem_macro_proj.weight)

        def attach_card_semantics(self, table: Any, allow_resize: bool = False) -> dict[str, Any]:
            """Load an `[n_vocab_cards, D]` semantic table (NumPy / Tensor) into the model.

            First attach creates the zero-init adapters (zero-shock). Re-attaching the same D just refreshes the
            table (e.g. a re-run of the LLM); a different D needs `allow_resize=True` and re-zeros the adapters.
            """
            tab = torch.as_tensor(table, dtype=torch.float32)
            if tab.ndim != 2:
                raise ValueError(f"card semantic table must be 2D, got {tuple(tab.shape)}")
            d = int(tab.shape[1])
            status = "refreshed"
            if self.card_sem_dim == 0:
                self._init_card_sem(d)
                status = "attached"
            elif d != self.card_sem_dim:
                if not allow_resize:
                    raise ValueError(f"card_sem_dim mismatch: model={self.card_sem_dim} table={d} (pass allow_resize=True)")
                del self.card_sem_table
                self._init_card_sem(d)
                status = "resized"
            n = min(int(tab.shape[0]), int(self.card_sem_table.shape[0]))
            with torch.no_grad():
                self.card_sem_table.zero_()
                self.card_sem_table[:n].copy_(tab[:n].to(self.card_sem_table.device))
                self.card_sem_table[0].zero_()  # PAD row
            covered = int((self.card_sem_table[:, 0] > 0.5).sum().item()) if d > 0 else 0
            return {"status": status, "dim": d, "rows_with_semantics": covered}

        def _card_vec(self, ids: torch.Tensor) -> torch.Tensor:
            ids_c = ids.clamp(0, self.vocab_sizes["cards"] - 1)
            e = self.card_emb(ids_c)
            if self.card_sem_dim > 0:
                e = e + self.card_sem_state_proj(self.card_sem_table[ids_c]).to(e.dtype)
            return e

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def _embed_action_primary(self, ent_kinds: torch.Tensor, ent_ids: torch.Tensor) -> torch.Tensor:
            bsz, k = ent_kinds.shape
            out = torch.zeros((bsz, k, 64), dtype=self.card_emb.weight.dtype, device=ent_kinds.device)

            k_card = ENTITY_KIND_TO_IDX["card"]
            k_pot = ENTITY_KIND_TO_IDX["potion"]
            k_rel = ENTITY_KIND_TO_IDX["relic"]
            k_ev = ENTITY_KIND_TO_IDX["event"]

            m_card = ent_kinds == k_card
            if m_card.any():
                out[m_card] = self._card_vec(ent_ids[m_card]).to(out.dtype)

            m_pot = ent_kinds == k_pot
            if m_pot.any():
                pe = self.potion_emb(ent_ids[m_pot].clamp(0, self.vocab_sizes["potions"] - 1))
                out[m_pot] = self.act_potion_up(pe).to(out.dtype)

            m_rel = ent_kinds == k_rel
            if m_rel.any():
                re = self.relic_emb(ent_ids[m_rel].clamp(0, self.vocab_sizes["relics"] - 1))
                out[m_rel] = self.act_relic_up(re).to(out.dtype)

            m_ev = ent_kinds == k_ev
            if m_ev.any():
                ee = self.event_emb(ent_ids[m_ev].clamp(0, self.vocab_sizes["events"] - 1))
                out[m_ev] = self.act_event_up(ee).to(out.dtype)

            return out

        def _encode_state(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            g_num = batch["g_num"]
            char_id = batch["char_id"]
            card_ids = batch["card_ids"]
            card_zones = batch["card_zones"]
            card_feats = batch["card_feats"]
            enemy_ids = batch["enemy_ids"]
            enemy_feats = batch["enemy_feats"]
            enemy_pw_ids = batch["enemy_pw_ids"]
            enemy_pw_amts = batch["enemy_pw_amts"]
            p_pw_ids = batch["player_pw_ids"]
            p_pw_amts = batch["player_pw_amts"]
            relic_ids = batch["relic_ids"]
            relic_feats = batch["relic_feats"]
            pot_ids = batch["potion_ids"]
            pot_feats = batch["potion_feats"]

            bsz = g_num.shape[0]
            dev = g_num.device
            in_combat = g_num[:, 22] > 0.5
            in_combat_f = in_combat.float().view(bsz, 1, 1, 1)

            # Dynamic active-length trimming (100% bit-exact: all entities are left-packed, so
            # slicing pure-padding trailing slots cuts O(L^2) attention FLOPs 2x-4x with 0.000000 diff!)
            def _active_len(valid_mask: torch.Tensor) -> int:
                any_b = valid_mask.any(dim=0)
                idx_nz = torch.nonzero(any_b, as_tuple=False)
                return int(idx_nz[-1].item()) + 1 if idx_nz.numel() > 0 else 1

            lc = _active_len(card_zones != 0)
            le = _active_len(enemy_feats[:, :, 0] >= 0.5)
            lpp = _active_len(p_pw_ids != 0)
            lr_ = _active_len(relic_feats[:, :, 0] >= 0.5)
            lp = _active_len(pot_feats[:, :, 0] >= 0.5)

            card_ids = card_ids[:, :lc]
            card_zones = card_zones[:, :lc]
            card_feats = card_feats[:, :lc]
            enemy_ids = enemy_ids[:, :le]
            enemy_feats = enemy_feats[:, :le]
            enemy_pw_ids = enemy_pw_ids[:, :le]
            enemy_pw_amts = enemy_pw_amts[:, :le]
            p_pw_ids = p_pw_ids[:, :lpp]
            p_pw_amts = p_pw_amts[:, :lpp]
            relic_ids = relic_ids[:, :lr_]
            relic_feats = relic_feats[:, :lr_]
            pot_ids = pot_ids[:, :lp]
            pot_feats = pot_feats[:, :lp]

            g_tok = self.global_proj(torch.cat([g_num, self.char_emb(char_id.clamp(0, 9))], dim=-1)).unsqueeze(1)
            if "g_v5" in batch and batch["g_v5"] is not None:
                g_tok = g_tok + self.g_v5_gate * self.g_v5_proj(batch["g_v5"]).unsqueeze(1)
            g_tok = g_tok + self.seg_emb(torch.zeros((bsz, 1), dtype=torch.long, device=dev))
            g_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)

            c_in = torch.cat([
                self._card_vec(card_ids),
                self.zone_emb(card_zones.clamp(0, 4)),
                card_feats,
            ], dim=-1)
            c_tok = self.card_proj(c_in) + self.seg_emb(torch.full((bsz, card_ids.shape[1]), 1, dtype=torch.long, device=dev))
            c_pad = card_zones == 0

            epw_e = self.power_emb(enemy_pw_ids.clamp(0, self.vocab_sizes["powers"] - 1))
            epw_valid_all = (enemy_pw_ids > 0).unsqueeze(-1).float()
            epw_valid_combat = epw_valid_all * in_combat_f
            epw_pool = (epw_e * epw_valid_combat).sum(dim=2) / epw_valid_combat.sum(dim=2).clamp(min=1.0)
            epw_amt_pool = (enemy_pw_amts.unsqueeze(-1) * epw_valid_combat).sum(dim=2) / epw_valid_combat.sum(dim=2).clamp(min=1.0)
            e_in = torch.cat([
                self.monster_emb(enemy_ids.clamp(0, self.vocab_sizes["monsters"] - 1)),
                enemy_feats,
                epw_pool,
                epw_amt_pool,
            ], dim=-1)
            epw_slot_combat = torch.cat([epw_e * epw_valid_combat, enemy_pw_amts.unsqueeze(-1) * epw_valid_combat], dim=-1).flatten(2)
            epw_valid_preview = epw_valid_all * (1.0 - in_combat_f)
            epw_slot_preview = torch.cat([epw_e * epw_valid_preview, enemy_pw_amts.unsqueeze(-1) * epw_valid_preview], dim=-1).flatten(2)
            e_tok = (
                self.enemy_proj(e_in)
                + self.enemy_pw_gate * self.enemy_pw_slot_proj(epw_slot_combat)
                + self.boss_pw_preview_gate * self.enemy_pw_slot_proj(epw_slot_preview)
                + self.seg_emb(torch.full((bsz, enemy_ids.shape[1]), 2, dtype=torch.long, device=dev))
            )
            e_pad = enemy_feats[:, :, 0] < 0.5

            ppw_in = torch.cat([
                self.power_emb(p_pw_ids.clamp(0, self.vocab_sizes["powers"] - 1)),
                p_pw_amts.unsqueeze(-1),
            ], dim=-1)
            ppw_tok = self.player_pw_proj(ppw_in) + self.seg_emb(torch.full((bsz, p_pw_ids.shape[1]), 3, dtype=torch.long, device=dev))
            ppw_pad = p_pw_ids == 0

            r_in = torch.cat([
                self.relic_emb(relic_ids.clamp(0, self.vocab_sizes["relics"] - 1)),
                relic_feats,
            ], dim=-1)
            r_tok = self.relic_proj(r_in) + self.seg_emb(torch.full((bsz, relic_ids.shape[1]), 4, dtype=torch.long, device=dev))
            r_pad = relic_feats[:, :, 0] < 0.5

            p_in = torch.cat([
                self.potion_emb(pot_ids.clamp(0, self.vocab_sizes["potions"] - 1)),
                pot_feats,
            ], dim=-1)
            p_tok = self.potion_proj(p_in) + self.seg_emb(torch.full((bsz, pot_ids.shape[1]), 5, dtype=torch.long, device=dev))
            p_pad = pot_feats[:, :, 0] < 0.5

            seq = torch.cat([g_tok, c_tok, e_tok, ppw_tok, r_tok, p_tok], dim=1)
            pad_mask = torch.cat([g_pad, c_pad, e_pad, ppw_pad, r_pad, p_pad], dim=1)
            enc = self.state_encoder(seq, src_key_padding_mask=pad_mask)
            return enc, pad_mask, in_combat

        def forward(
            self,
            batch: dict[str, torch.Tensor],
            return_hp: bool = False,
            return_v7: bool = False,
        ) -> Any:
            enc, pad_mask, in_combat = self._encode_state(batch)

            act_types = batch["act_types"]
            act_kinds = batch["act_ent_kinds"]
            act_eids = batch["act_ent_ids"]
            act_tids = batch["act_tgt_ids"]
            act_feats = batch["act_feats"]
            act_mask = batch["act_mask"]
            act_v5 = batch.get("act_v5")

            # Dynamic active-action trimming (cuts 64x64 candidate self-attn down to actual max legal actions!)
            bsz, k_act = act_mask.shape
            any_a = act_mask.any(dim=0)
            a_nz = torch.nonzero(any_a, as_tuple=False)
            la = int(a_nz[-1].item()) + 1 if a_nz.numel() > 0 else 1

            act_types_t = act_types[:, :la]
            act_kinds_t = act_kinds[:, :la]
            act_eids_t = act_eids[:, :la]
            act_tids_t = act_tids[:, :la]
            act_feats_t = act_feats[:, :la]
            act_mask_t = act_mask[:, :la]
            act_v5_t = act_v5[:, :la] if act_v5 is not None else None

            prim_emb = self._embed_action_primary(act_kinds_t, act_eids_t)
            is_ev_opt = act_types_t == ACTION_TYPE_TO_IDX["event_option"]
            monster_tids = act_tids_t.masked_fill(is_ev_opt, 0)
            tgt_emb = self.monster_emb(monster_tids.clamp(0, self.vocab_sizes["monsters"] - 1))
            ev_rel_mask = is_ev_opt & (act_tids_t > 0)
            if ev_rel_mask.any():
                ev_rel_e = self.relic_emb(act_tids_t[ev_rel_mask].clamp(0, self.vocab_sizes["relics"] - 1))
                ev_rel_up = self.act_relic_up(ev_rel_e).to(prim_emb.dtype)
                prim_emb = prim_emb.clone()
                prim_emb[ev_rel_mask] = prim_emb[ev_rel_mask] + self.event_relic_gate * ev_rel_up

            # v9.07 macro-only semantic card residual (card_reward / shop / card_select candidates outside combat)
            if self.card_sem_dim > 0:
                macro_card = (act_kinds_t == ENTITY_KIND_TO_IDX["card"]) & (~in_combat).unsqueeze(1)
                if macro_card.any():
                    sem_ids = act_eids_t[macro_card].clamp(0, self.vocab_sizes["cards"] - 1)
                    delta = self.card_sem_macro_proj(self.card_sem_table[sem_ids]).to(prim_emb.dtype)
                    prim_emb = prim_emb.clone()
                    prim_emb[macro_card] = prim_emb[macro_card] + delta

            a_in = torch.cat([
                self.act_type_emb(act_types_t.clamp(0, len(ACTION_TYPES) + 1)),
                self.ent_kind_emb(act_kinds_t.clamp(0, len(ENTITY_KINDS) + 1)),
                prim_emb,
                tgt_emb,
                act_feats_t,
            ], dim=-1)

            # Sub-batch physical routing so combat_actor & macro_actor NEVER cross-contaminate gradients
            logits = torch.full((bsz, k_act), -1e9, dtype=enc.dtype, device=enc.device)
            c_idx = torch.nonzero(in_combat, as_tuple=False).squeeze(-1)
            m_idx = torch.nonzero(~in_combat, as_tuple=False).squeeze(-1)

            if c_idx.numel() > 0:
                c_v5 = act_v5_t[c_idx] if act_v5_t is not None else None
                c_logits = self.combat_actor(a_in[c_idx], c_v5, enc[c_idx], pad_mask[c_idx], act_mask_t[c_idx])
                logits[c_idx, :la] = c_logits.to(logits.dtype)
            if m_idx.numel() > 0:
                m_v5 = act_v5_t[m_idx] if act_v5_t is not None else None
                m_logits = self.macro_actor(a_in[m_idx], m_v5, enc[m_idx], pad_mask[m_idx], act_mask_t[m_idx])
                logits[m_idx, :la] = m_logits.to(logits.dtype)

            # Shared token summaries for both decoupled critics
            g_out = enc[:, 0, :]
            valid_f = (~pad_mask).unsqueeze(-1).float()
            mean_out = (enc * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)

            # Compute V_macro(y) and W_combat(x) independently with strict sub-batch routing for active value
            v_macro = torch.zeros(bsz, dtype=enc.dtype, device=enc.device)
            w_combat = torch.zeros(bsz, dtype=enc.dtype, device=enc.device)
            aux_logits = torch.zeros((bsz, 5), dtype=enc.dtype, device=enc.device)
            hp_logit = torch.zeros(bsz, dtype=enc.dtype, device=enc.device)

            if m_idx.numel() > 0:
                vm, m_hid = self.macro_critic(enc[m_idx], pad_mask[m_idx], g_out[m_idx], mean_out[m_idx])
                v_macro[m_idx] = vm.to(v_macro.dtype)
                aux_logits[m_idx] = self.aux_head(m_hid).to(aux_logits.dtype)
            if c_idx.numel() > 0:
                wc, c_hid = self.combat_critic(enc[c_idx], pad_mask[c_idx], g_out[c_idx], mean_out[c_idx])
                w_combat[c_idx] = wc.to(w_combat.dtype)
                hp_logit[c_idx] = self.aux_hp_head(c_hid).to(hp_logit.dtype).squeeze(-1)

            value = torch.where(in_combat, w_combat, v_macro)

            if return_v7:
                return V7ForwardOut(
                    logits=logits,
                    v_macro=v_macro,
                    w_combat=w_combat,
                    value=value,
                    aux_logits=aux_logits,
                    hp_logit=hp_logit,
                    in_combat=in_combat,
                )
            if return_hp:
                return logits, value, aux_logits, hp_logit
            return logits, value, aux_logits

        @torch.no_grad()
        def evaluate_macro_value(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            """Explicitly score V_macro(y) and aux_logits on post-combat / macro states (used for bootstrapping)."""
            enc, pad_mask, _ = self._encode_state(batch)
            g_out = enc[:, 0, :]
            valid_f = (~pad_mask).unsqueeze(-1).float()
            mean_out = (enc * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            vm, m_hid = self.macro_critic(enc, pad_mask, g_out, mean_out)
            return vm, self.aux_head(m_hid)

        @torch.no_grad()
        def evaluate_combat_value(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            """Explicitly score W_combat(x) and hp_logit on combat states (used for No-SL lookahead search)."""
            enc, pad_mask, _ = self._encode_state(batch)
            g_out = enc[:, 0, :]
            valid_f = (~pad_mask).unsqueeze(-1).float()
            mean_out = (enc * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            wc, c_hid = self.combat_critic(enc, pad_mask, g_out, mean_out)
            return wc, self.aux_hp_head(c_hid).squeeze(-1)

        def act_single(
            self,
            obs: dict[str, Any],
            device: torch.device,
            deterministic: bool = False,
        ) -> tuple[int, float, float]:
            from .entity_model import collate_v4_obs

            with torch.no_grad():
                batch = collate_v4_obs([obs], device)
                logits, val, _ = self.forward(batch)
                dist = Categorical(logits=logits[0])
                if deterministic:
                    aid = int(logits[0].argmax().item())
                    logp = float(dist.log_prob(torch.tensor(aid, device=device)).item())
                else:
                    a_t = dist.sample()
                    aid = int(a_t.item())
                    logp = float(dist.log_prob(a_t).item())
                return aid, logp, float(val[0].item())


def save_v7_checkpoint(
    path: Any,
    model: Any,
    vocab: EntityVocab,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "config": {
            "arch": Sts2UnifiedEntityAgentV7.ARCH_TAG,
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "ff_dim": model.ff_dim,
            "dropout": model.dropout,
            "vocab_sizes": model.vocab_sizes,
            "v8_conseq": True,
            "card_sem_dim": int(getattr(model, "card_sem_dim", 0)),
        },
        "vocab": vocab.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_v7_checkpoint(path: Any, device: Any, upgrade_v8_conseq: bool = True) -> tuple[Any, EntityVocab, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    vocab = EntityVocab(ckpt["vocab"])
    model = Sts2UnifiedEntityAgentV7(
        vocab_sizes=cfg["vocab_sizes"],
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        ff_dim=int(cfg["ff_dim"]),
        dropout=float(cfg.get("dropout", 0.05)),
        card_sem_dim=int(cfg.get("card_sem_dim", 0) or 0),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    # Zero-shock v8 surgery: when loading a pre-v8 checkpoint (where combat act_v5 cols 5..11 were always 0.0),
    # zero out ONLY columns 5..11 of combat_actor.act_v5_proj.0.weight so Step-0 outputs are 100% bit-exact!
    if upgrade_v8_conseq and not cfg.get("v8_conseq", False):
        with torch.no_grad():
            w = model.combat_actor.act_v5_proj[0].weight
            if w.shape[1] >= 12:
                w[:, 5:12].zero_()
    return model, vocab, ckpt
