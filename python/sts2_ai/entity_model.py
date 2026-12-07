"""v4 Unified End-to-End Entity Transformer Actor-Critic (~3.1M params).

Controls EVERY STS2 decision (combat_play, card_reward, map_select, rest_site,
shop, event_choice, card_select, reward_screen) through:
  1. Hybrid Entity Embeddings (Card / Monster / Relic / Power / Potion / Event IDs
     + continuous semantic attributes) -> zero entity blindness + patch adaptability.
  2. 4-layer Pre-LN Transformer Encoder over all active board/deck/relic/enemy/power tokens.
  3. Cross-Attention Candidate Action Actor scoring variable-length legal actions (1..64).
  4. Shared RL Value Critic V_theta(s) + Auxiliary Calibrated Win/Act/Progress Head.
"""
from __future__ import annotations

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
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_ENEMIES,
    MAX_ENEMY_POWERS,
    MAX_PLAYER_POWERS,
    MAX_POTIONS,
    MAX_RELICS,
    POTION_NUM_DIM,
    RELIC_NUM_DIM,
)
from .entity_vocab import ACTION_TYPE_TO_IDX, ACTION_TYPES, ENTITY_KIND_TO_IDX, ENTITY_KINDS, EntityVocab


if nn is not None:

    class Sts2UnifiedEntityAgent(nn.Module):
        def __init__(
            self,
            vocab_sizes: dict[str, int],
            d_model: int = 192,
            n_heads: int = 6,
            n_layers: int = 4,
            ff_dim: int = 512,
        ) -> None:
            super().__init__()
            self.vocab_sizes = dict(vocab_sizes)
            self.d_model = d_model
            self.n_heads = n_heads
            self.n_layers = n_layers
            self.ff_dim = ff_dim

            # Learned entity ID embeddings (0 = PAD, 1 = UNK)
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
            # v5.1 Zero-Shock ReZero macro context residual (deck purity, map lookahead, Pantograph/Tent/MawBank)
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
            # Enemy token = monster_emb(48) + enemy_feats(12) + pooled top-4 enemy power embs(32+1 -> 33)
            self.enemy_proj = nn.Sequential(
                nn.Linear(48 + ENEMY_NUM_DIM + 33, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            # v4.7 Boss-Breaker: Per-slot exact (power_emb, amount) encoder (ReZero-gated for 0-shock v4.6 warm-start)
            # Preserves exact stack counts per Boss gimmick/buff/debuff instead of averaging amounts together!
            self.enemy_pw_slot_proj = nn.Sequential(
                nn.Linear(MAX_ENEMY_POWERS * 33, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.enemy_pw_gate = nn.Parameter(torch.zeros(1))
            # v4.10 Zero-Shock ReZero gate for out-of-combat Act Boss signature power preview
            self.boss_pw_preview_gate = nn.Parameter(torch.zeros(1))
            # v4.10 Zero-Shock ReZero gate for Ancient Relic identity (passed in event_option act_tgt_ids)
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

            # Shared Pre-LN Entity Transformer Encoder over all 87 state tokens
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=0.05,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.state_encoder = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )

            # Candidate Action Projection -> Cross-Attention over encoded state -> Scalar Logit
            # Primary entity emb unified to 64-dim via small projections where needed
            self.act_potion_up = nn.Linear(32, 64)
            self.act_relic_up = nn.Linear(48, 64)
            self.act_event_up = nn.Linear(32, 64)
            self.act_proj = nn.Sequential(
                nn.Linear(32 + 16 + 64 + 48 + ACTION_NUM_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            # v5.1 Zero-Shock ReZero action semantic context (rest heal overflow/Pantograph, shop removal purity, unblockable curses)
            self.act_v5_proj = nn.Sequential(
                nn.Linear(ACT_V5_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.act_v5_gate = nn.Parameter(torch.zeros(1))
            self.act_norm1 = nn.LayerNorm(d_model)
            self.act_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.05, batch_first=True)
            # v4.7 Boss-Breaker: Candidate-vs-Candidate Self-Attention (ReZero-gated) so actions directly
            # compare combos in hand, multi-boss targets (Crusher/Rocket, Queen), card rewards & shop budgets!
            self.act_self_norm = nn.LayerNorm(d_model)
            self.act_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.05, batch_first=True)
            self.act_self_gate = nn.Parameter(torch.zeros(1))
            self.act_norm2 = nn.LayerNorm(d_model)
            self.act_ffn = nn.Sequential(
                nn.Linear(d_model, ff_dim // 2),
                nn.GELU(),
                nn.Linear(ff_dim // 2, d_model),
            )
            self.act_head = nn.Linear(d_model, 1)

            # Shared Critic + Calibrated Aux Win/Act/Progress Head (with v4.7 Attention Pooling over Boss/Powers/Relics)
            self.critic_pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.critic_pool_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.05, batch_first=True)
            self.critic_pool_gate = nn.Parameter(torch.zeros(1))
            self.critic_trunk = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.value_head = nn.Linear(d_model, 1)
            self.aux_head = nn.Linear(d_model, 5)  # [win, act1, act2, act3, progress]
            # v6.0 Zero-Shock Post-Combat HP Auxiliary Head (predicts post-combat hp_frac on combat steps)
            self.aux_hp_head = nn.Linear(d_model, 1)
            nn.init.zeros_(self.aux_hp_head.weight)
            nn.init.zeros_(self.aux_hp_head.bias)

        def _embed_action_primary(
            self, ent_kinds: torch.Tensor, ent_ids: torch.Tensor
        ) -> torch.Tensor:
            """Route candidate action primary entity ID to its matching entity embedding table (64-dim)."""
            bsz, k = ent_kinds.shape
            out = torch.zeros((bsz, k, 64), dtype=self.card_emb.weight.dtype, device=ent_kinds.device)

            k_card = ENTITY_KIND_TO_IDX["card"]
            k_pot = ENTITY_KIND_TO_IDX["potion"]
            k_rel = ENTITY_KIND_TO_IDX["relic"]
            k_ev = ENTITY_KIND_TO_IDX["event"]

            m_card = ent_kinds == k_card
            if m_card.any():
                out[m_card] = self.card_emb(ent_ids[m_card].clamp(0, self.vocab_sizes["cards"] - 1)).to(out.dtype)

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

        def forward(
            self,
            batch: dict[str, torch.Tensor],
            return_hp: bool = False,
        ) -> tuple[Any, ...]:
            g_num = batch["g_num"]                 # [B, 44]
            char_id = batch["char_id"]             # [B]
            card_ids = batch["card_ids"]           # [B, 48]
            card_zones = batch["card_zones"]       # [B, 48]
            card_feats = batch["card_feats"]       # [B, 48, 32]
            enemy_ids = batch["enemy_ids"]         # [B, 5]
            enemy_feats = batch["enemy_feats"]     # [B, 5, 12]
            enemy_pw_ids = batch["enemy_pw_ids"]   # [B, 5, 4]
            enemy_pw_amts = batch["enemy_pw_amts"] # [B, 5, 4]
            p_pw_ids = batch["player_pw_ids"]      # [B, 12]
            p_pw_amts = batch["player_pw_amts"]    # [B, 12]
            relic_ids = batch["relic_ids"]         # [B, 16]
            relic_feats = batch["relic_feats"]     # [B, 16, 4]
            pot_ids = batch["potion_ids"]          # [B, 5]
            pot_feats = batch["potion_feats"]      # [B, 5, 8]

            bsz = g_num.shape[0]
            dev = g_num.device

            # 1. Global token [B, 1, D] (+ v5.1 zero-shock ReZero macro context)
            g_tok = self.global_proj(torch.cat([g_num, self.char_emb(char_id.clamp(0, 9))], dim=-1)).unsqueeze(1)
            if "g_v5" in batch and batch["g_v5"] is not None:
                g_tok = g_tok + self.g_v5_gate * self.g_v5_proj(batch["g_v5"]).unsqueeze(1)
            g_tok = g_tok + self.seg_emb(torch.zeros((bsz, 1), dtype=torch.long, device=dev))
            g_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)

            # 2. Card tokens [B, N_c, D]
            c_in = torch.cat([
                self.card_emb(card_ids.clamp(0, self.vocab_sizes["cards"] - 1)),
                self.zone_emb(card_zones.clamp(0, 4)),
                card_feats,
            ], dim=-1)
            c_tok = self.card_proj(c_in) + self.seg_emb(torch.full((bsz, card_ids.shape[1]), 1, dtype=torch.long, device=dev))
            c_pad = card_zones == 0

            # 3. Enemy tokens [B, N_e, D] (legacy pooled + v4.7 exact per-slot (power, amount) encoder
            #    + v4.10 zero-shock ReZero-gated out-of-combat Act Boss signature power preview!)
            in_combat_f = (g_num[:, 22] > 0.5).float().view(bsz, 1, 1, 1)
            epw_e = self.power_emb(enemy_pw_ids.clamp(0, self.vocab_sizes["powers"] - 1))  # [B, N_e, 4, 32]
            epw_valid_all = (enemy_pw_ids > 0).unsqueeze(-1).float()                       # [B, N_e, 4, 1]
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

            # 4. Player power tokens [B, N_pw, D]
            ppw_in = torch.cat([
                self.power_emb(p_pw_ids.clamp(0, self.vocab_sizes["powers"] - 1)),
                p_pw_amts.unsqueeze(-1),
            ], dim=-1)
            ppw_tok = self.player_pw_proj(ppw_in) + self.seg_emb(torch.full((bsz, p_pw_ids.shape[1]), 3, dtype=torch.long, device=dev))
            ppw_pad = p_pw_ids == 0

            # 5. Relic tokens [B, N_r, D]
            r_in = torch.cat([
                self.relic_emb(relic_ids.clamp(0, self.vocab_sizes["relics"] - 1)),
                relic_feats,
            ], dim=-1)
            r_tok = self.relic_proj(r_in) + self.seg_emb(torch.full((bsz, relic_ids.shape[1]), 4, dtype=torch.long, device=dev))
            r_pad = relic_feats[:, :, 0] < 0.5

            # 6. Potion tokens [B, N_pot, D]
            p_in = torch.cat([
                self.potion_emb(pot_ids.clamp(0, self.vocab_sizes["potions"] - 1)),
                pot_feats,
            ], dim=-1)
            p_tok = self.potion_proj(p_in) + self.seg_emb(torch.full((bsz, pot_ids.shape[1]), 5, dtype=torch.long, device=dev))
            p_pad = pot_feats[:, :, 0] < 0.5

            # Concatenate all 87 entity tokens & run 4-layer Entity Transformer
            seq = torch.cat([g_tok, c_tok, e_tok, ppw_tok, r_tok, p_tok], dim=1)  # [B, 87, D]
            pad_mask = torch.cat([g_pad, c_pad, e_pad, ppw_pad, r_pad, p_pad], dim=1)  # [B, 87]
            enc = self.state_encoder(seq, src_key_padding_mask=pad_mask)

            # Candidate Action Cross-Attention Actor [B, 64, D]
            act_types = batch["act_types"]         # [B, 64]
            act_kinds = batch["act_ent_kinds"]     # [B, 64]
            act_eids = batch["act_ent_ids"]        # [B, 64]
            act_tids = batch["act_tgt_ids"]        # [B, 64]
            act_feats = batch["act_feats"]         # [B, 64, 16]
            act_mask = batch["act_mask"]           # [B, 64] bool

            prim_emb = self._embed_action_primary(act_kinds, act_eids)  # [B, 64, 64]
            # v4.10 Zero-Shock Ancient Relic Identity: for `event_option`, `act_tgt_ids` carries
            # the Relic vocab ID (0 if non-relic) — masked out of monster_emb and injected via
            # zero-initialized ReZero gate `event_relic_gate` for 0.00% shock from v4.9 checkpoints!
            is_ev_opt = act_types == ACTION_TYPE_TO_IDX["event_option"]
            monster_tids = act_tids.masked_fill(is_ev_opt, 0)
            tgt_emb = self.monster_emb(monster_tids.clamp(0, self.vocab_sizes["monsters"] - 1))  # [B, 64, 48]
            ev_rel_mask = is_ev_opt & (act_tids > 0)
            if ev_rel_mask.any():
                ev_rel_e = self.relic_emb(act_tids[ev_rel_mask].clamp(0, self.vocab_sizes["relics"] - 1))
                ev_rel_up = self.act_relic_up(ev_rel_e).to(prim_emb.dtype)
                prim_emb = prim_emb.clone()
                prim_emb[ev_rel_mask] = prim_emb[ev_rel_mask] + self.event_relic_gate * ev_rel_up
            a_in = torch.cat([
                self.act_type_emb(act_types.clamp(0, len(ACTION_TYPES) + 1)),
                self.ent_kind_emb(act_kinds.clamp(0, len(ENTITY_KINDS) + 1)),
                prim_emb,
                tgt_emb,
                act_feats,
            ], dim=-1)
            a_tok = self.act_proj(a_in)
            if "act_v5" in batch and batch["act_v5"] is not None:
                a_tok = a_tok + self.act_v5_gate * self.act_v5_proj(batch["act_v5"])

            a_q = self.act_norm1(a_tok)
            a_attn, _ = self.act_cross_attn(a_q, enc, enc, key_padding_mask=pad_mask, need_weights=False)
            a_tok = a_tok + a_attn

            # v4.7 Candidate-vs-Candidate Self-Attention (NaN-safe mask even if a synthetic row has all-False act_mask)
            a_sq = self.act_self_norm(a_tok)
            safe_act_kpm = ~act_mask
            all_masked = safe_act_kpm.all(dim=-1, keepdim=True)
            if all_masked.any():
                safe_act_kpm = safe_act_kpm.clone()
                safe_act_kpm[all_masked.squeeze(-1), 0] = False
            a_self, _ = self.act_self_attn(a_sq, a_sq, a_sq, key_padding_mask=safe_act_kpm, need_weights=False)
            a_tok = a_tok + self.act_self_gate * a_self

            a_tok = a_tok + self.act_ffn(self.act_norm2(a_tok))
            logits = self.act_head(a_tok).squeeze(-1)  # [B, 64]
            logits = logits.masked_fill(~act_mask, -1e9)

            # Shared Critic + Aux Calibrated Head (v4.7 Attention Pooling over Boss/Powers/Relics + mean_out)
            g_out = enc[:, 0, :]
            valid_f = (~pad_mask).unsqueeze(-1).float()
            mean_out = (enc * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            c_q = self.critic_pool_query.expand(bsz, -1, -1)
            c_pool, _ = self.critic_pool_attn(c_q, enc, enc, key_padding_mask=pad_mask, need_weights=False)
            c_hid = self.critic_trunk(torch.cat([g_out, mean_out + self.critic_pool_gate * c_pool.squeeze(1)], dim=-1))
            value = self.value_head(c_hid).squeeze(-1)
            aux_logits = self.aux_head(c_hid)
            if return_hp:
                hp_logit = self.aux_hp_head(c_hid).squeeze(-1)
                return logits, value, aux_logits, hp_logit
            return logits, value, aux_logits

        def act_single(
            self,
            obs: dict[str, Any],
            device: torch.device,
            deterministic: bool = False,
        ) -> tuple[int, float, float]:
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


def collate_v4_obs(obs_list: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    """Pack a list of `encode_v4_obs` dicts into batched PyTorch tensors."""
    out = {
        "g_num": torch.tensor([o["g_num"] for o in obs_list], dtype=torch.float32, device=device),
        "char_id": torch.tensor([o["char_id"] for o in obs_list], dtype=torch.long, device=device),
        "card_ids": torch.tensor([o["card_ids"] for o in obs_list], dtype=torch.long, device=device),
        "card_zones": torch.tensor([o["card_zones"] for o in obs_list], dtype=torch.long, device=device),
        "card_feats": torch.tensor([o["card_feats"] for o in obs_list], dtype=torch.float32, device=device),
        "enemy_ids": torch.tensor([o["enemy_ids"] for o in obs_list], dtype=torch.long, device=device),
        "enemy_feats": torch.tensor([o["enemy_feats"] for o in obs_list], dtype=torch.float32, device=device),
        "enemy_pw_ids": torch.tensor([o["enemy_pw_ids"] for o in obs_list], dtype=torch.long, device=device),
        "enemy_pw_amts": torch.tensor([o["enemy_pw_amts"] for o in obs_list], dtype=torch.float32, device=device),
        "player_pw_ids": torch.tensor([o["player_pw_ids"] for o in obs_list], dtype=torch.long, device=device),
        "player_pw_amts": torch.tensor([o["player_pw_amts"] for o in obs_list], dtype=torch.float32, device=device),
        "relic_ids": torch.tensor([o["relic_ids"] for o in obs_list], dtype=torch.long, device=device),
        "relic_feats": torch.tensor([o["relic_feats"] for o in obs_list], dtype=torch.float32, device=device),
        "potion_ids": torch.tensor([o["potion_ids"] for o in obs_list], dtype=torch.long, device=device),
        "potion_feats": torch.tensor([o["potion_feats"] for o in obs_list], dtype=torch.float32, device=device),
        "act_types": torch.tensor([o["act_types"] for o in obs_list], dtype=torch.long, device=device),
        "act_ent_kinds": torch.tensor([o["act_ent_kinds"] for o in obs_list], dtype=torch.long, device=device),
        "act_ent_ids": torch.tensor([o["act_ent_ids"] for o in obs_list], dtype=torch.long, device=device),
        "act_tgt_ids": torch.tensor([o["act_tgt_ids"] for o in obs_list], dtype=torch.long, device=device),
        "act_feats": torch.tensor([o["act_feats"] for o in obs_list], dtype=torch.float32, device=device),
        "act_mask": torch.tensor([o["act_mask"] for o in obs_list], dtype=torch.bool, device=device),
    }
    if "g_v5" in obs_list[0]:
        out["g_v5"] = torch.tensor([o["g_v5"] for o in obs_list], dtype=torch.float32, device=device)
    if "act_v5" in obs_list[0]:
        out["act_v5"] = torch.tensor([o["act_v5"] for o in obs_list], dtype=torch.float32, device=device)
    return out


def load_v4_state_dict_compat(model: Any, state_dict: dict[str, Any]) -> None:
    """Load a v4 state_dict cleanly even when input feature dims grow (zero-padding new columns)."""
    cur = model.state_dict()
    patched: dict[str, Any] = {}
    for k, target_t in cur.items():
        if k not in state_dict:
            patched[k] = target_t
            continue
        src_t = state_dict[k]
        if src_t.shape == target_t.shape:
            patched[k] = src_t
        elif src_t.ndim == 2 and target_t.ndim == 2 and src_t.shape[0] == target_t.shape[0] and src_t.shape[1] < target_t.shape[1]:
            new_t = torch.zeros_like(target_t)
            new_t[:, : src_t.shape[1]] = src_t.to(new_t.dtype)
            patched[k] = new_t
        else:
            raise RuntimeError(f"Incompatible shape for {k}: ckpt={tuple(src_t.shape)} vs model={tuple(target_t.shape)}")
    model.load_state_dict(patched)


def save_v4_checkpoint(
    path: Any,
    model: Any,
    vocab: EntityVocab,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "config": {
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "ff_dim": model.ff_dim,
            "vocab_sizes": model.vocab_sizes,
        },
        "vocab": vocab.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
