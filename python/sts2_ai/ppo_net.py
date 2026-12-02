"""Version-Adaptive Entity-Attention Combat Actor-Critic for MaskablePPO.

Strictly No-SL: only observes human-visible combat state (hand, canonically
unordered draw/discard piles, alive enemies & intents, held potions, powers,
HP/block/energy).

Discrete Action Space (76 actions with exact legal-action masking):
  0         : end_turn
  1  .. 50  : play_card(card_slot=0..9, target_slot=0..4)
  51 .. 75  : use_potion(potion_slot=0..4, target_slot=0..4)
"""
from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
except ImportError:  # Allow pure-Python obs/mask encoding & tests without PyTorch
    torch = None  # type: ignore
    nn = None     # type: ignore
    Categorical = None  # type: ignore

from .features import (
    CARD_FEAT_DIM,
    COMBAT_RELIC_DIM,
    GLOBAL_FEAT_DIM,
    PLAYER_POWER_DIM,
    encode_card,
    encode_deck_pooled,
    encode_global_state,
    encode_player_powers,
    encode_relic_features,
)
from .metadata import GameMetadata
from .potions import profile_potion

MAX_HAND = 10
MAX_ENEMIES = 5
MAX_POTIONS = 5
NUM_COMBAT_ACTIONS = 1 + MAX_HAND * MAX_ENEMIES + MAX_POTIONS * MAX_ENEMIES  # 76

HAND_TOK_DIM = CARD_FEAT_DIM + 4   # 32
ENEMY_TOK_DIM = 14
POTION_TOK_DIM = 12
COMBAT_GLOBAL_DIM = (
    GLOBAL_FEAT_DIM + CARD_FEAT_DIM * 4 + PLAYER_POWER_DIM + COMBAT_RELIC_DIM
)  # 22 + 56 (draw) + 56 (discard) + 26 (player buffs) + 28 (relics/counters) = 188


def _enemy_intent_vals(enemy: dict[str, Any]) -> tuple[float, float, float]:
    dmg = 0.0
    hits = 0.0
    has_non_atk = 0.0
    for intent in enemy.get("intents") or []:
        if "total_damage" in intent:
            dmg += float(intent["total_damage"])
            hits += float(intent.get("hits", 1))
        elif "damage" in intent:
            h = float(intent.get("hits", 1))
            dmg += float(intent["damage"]) * h
            hits += h
        else:
            has_non_atk = 1.0
    return dmg, hits, has_non_atk


def _power_amt(powers: list[dict[str, Any]] | None, substr: str) -> float:
    for pw in powers or []:
        if substr in (pw.get("id") or "").upper():
            return float(pw.get("amount", 0))
    return 0.0


def encode_combat_obs(state: dict[str, Any], meta: GameMetadata) -> dict[str, Any]:
    """Encode a strict No-SL combat_play state into fixed-size float arrays + 76-dim action mask."""
    p = state.get("player") or {}
    g_base = encode_global_state(state)
    draw_pool = encode_deck_pooled(state.get("draw_pile") or [], meta)
    disc_pool = encode_deck_pooled(state.get("discard_pile") or [], meta)
    pw_vec = encode_player_powers(state, meta)
    rel_vec = encode_relic_features(state, meta, for_combat=True)
    g_vec = g_base + draw_pool + disc_pool + pw_vec + rel_vec  # 176

    energy = int(state.get("energy", 0))
    hand = state.get("hand") or []
    enemies = [e for e in (state.get("enemies") or []) if int(e.get("hp", 0)) > 0]
    potions = p.get("potions") or []

    hand_mat = [[0.0] * HAND_TOK_DIM for _ in range(MAX_HAND)]
    hand_valid = [False] * MAX_HAND
    hand_idx_map: list[int] = [-1] * MAX_HAND
    hand_target_types: list[str] = [""] * MAX_HAND

    for slot, c in enumerate(hand[:MAX_HAND]):
        base_f = encode_card(c, meta)
        stats = c.get("stats") or {}
        live_cost = float(c.get("cost", 0))
        live_dmg = float(stats.get("calculateddamage") or stats.get("damage") or 0)
        live_blk = float(stats.get("calculatedblock") or stats.get("block") or 0)
        can_play = 1.0 if (c.get("can_play") and int(c.get("cost", 0)) <= energy) else 0.0
        hand_mat[slot] = base_f + [
            can_play,
            min(live_cost, 5.0) / 5.0,
            min(live_dmg, 40.0) / 40.0,
            min(live_blk, 40.0) / 40.0,
        ]
        hand_valid[slot] = True
        hand_idx_map[slot] = int(c["index"])
        hand_target_types[slot] = str(c.get("target_type", "Self"))

    enemy_mat = [[0.0] * ENEMY_TOK_DIM for _ in range(MAX_ENEMIES)]
    enemy_valid = [False] * MAX_ENEMIES
    enemy_idx_map: list[int] = [-1] * MAX_ENEMIES

    for slot, e in enumerate(enemies[:MAX_ENEMIES]):
        hp = float(e.get("hp", 0))
        max_hp = max(1.0, float(e.get("max_hp", hp or 1)))
        blk = float(e.get("block", 0))
        dmg, hits, non_atk = _enemy_intent_vals(e)
        pws = e.get("powers") or []
        enemy_mat[slot] = [
            1.0,
            min(hp, 300.0) / 300.0,
            hp / max_hp,
            min(blk, 60.0) / 60.0,
            min(dmg, 60.0) / 60.0,
            min(hits, 6.0) / 6.0,
            1.0 if e.get("intends_attack") else 0.0,
            non_atk,
            min(_power_amt(pws, "VULNERABLE"), 5.0) / 5.0,
            min(_power_amt(pws, "WEAK"), 5.0) / 5.0,
            max(-1.0, min(_power_amt(pws, "STRENGTH"), 15.0) / 15.0),
            min(_power_amt(pws, "POISON") + _power_amt(pws, "DOOM"), 30.0) / 30.0,
            min(float(len(pws)), 8.0) / 8.0,
            1.0 if len(enemies) == 1 else 0.0,
        ]
        enemy_valid[slot] = True
        enemy_idx_map[slot] = int(e["index"])

    pot_mat = [[0.0] * POTION_TOK_DIM for _ in range(MAX_POTIONS)]
    pot_idx_map: list[int] = [-1] * MAX_POTIONS
    pot_target_types: list[str] = [""] * MAX_POTIONS
    pot_usable: list[bool] = [False] * MAX_POTIONS

    for slot, pot in enumerate(potions[:MAX_POTIONS]):
        prof = profile_potion(str(pot.get("id", "")), meta, pot)
        usable = prof.usage in ("CombatOnly", "AnyTime") and not prof.is_revive
        pot_mat[slot] = [
            1.0,
            1.0 if usable else 0.0,
            min(prof.tier_value, 12.0) / 12.0,
            min(float(prof.damage), 40.0) / 40.0,
            1.0 if prof.is_aoe_damage else 0.0,
            min(float(prof.block), 30.0) / 30.0,
            min(float(prof.strength), 5.0) / 5.0,
            min(float(prof.energy), 3.0) / 3.0,
            min(float(prof.draw), 5.0) / 5.0,
            1.0 if prof.applies_vuln else 0.0,
            1.0 if prof.applies_weak else 0.0,
            1.0 if prof.heal_pct_or_flat > 0 else 0.0,
        ]
        pot_idx_map[slot] = int(pot["index"])
        pot_target_types[slot] = prof.target_type
        pot_usable[slot] = usable

    # Build exact 76-dim legal action mask
    mask = [False] * NUM_COMBAT_ACTIONS
    mask[0] = True  # end_turn is always legal

    n_alive_slots = sum(1 for v in enemy_valid if v)
    for c_slot in range(MAX_HAND):
        if not hand_valid[c_slot]:
            continue
        if hand_mat[c_slot][CARD_FEAT_DIM] < 0.5:  # can_play == 0
            continue
        if hand_target_types[c_slot] == "AnyEnemy":
            for e_slot in range(n_alive_slots):
                mask[1 + c_slot * MAX_ENEMIES + e_slot] = True
        else:
            mask[1 + c_slot * MAX_ENEMIES + 0] = True

    for p_slot in range(MAX_POTIONS):
        if not pot_usable[p_slot]:
            continue
        if pot_target_types[p_slot] == "AnyEnemy":
            for e_slot in range(n_alive_slots):
                mask[51 + p_slot * MAX_ENEMIES + e_slot] = True
        else:
            mask[51 + p_slot * MAX_ENEMIES + 0] = True

    return {
        "g": g_vec,
        "hand": hand_mat,
        "enemies": enemy_mat,
        "potions": pot_mat,
        "mask": mask,
        "hand_idx_map": hand_idx_map,
        "hand_target_types": hand_target_types,
        "enemy_idx_map": enemy_idx_map,
        "pot_idx_map": pot_idx_map,
        "pot_target_types": pot_target_types,
    }


def decode_combat_action(action_id: int, obs: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    if action_id == 0:
        return "end_turn", None
    if 1 <= action_id <= 50:
        rel = action_id - 1
        c_slot = rel // MAX_ENEMIES
        e_slot = rel % MAX_ENEMIES
        card_idx = obs["hand_idx_map"][c_slot]
        if card_idx < 0:
            return "end_turn", None
        args: dict[str, Any] = {"card_index": card_idx}
        if obs["hand_target_types"][c_slot] == "AnyEnemy":
            t_idx = obs["enemy_idx_map"][e_slot]
            if t_idx >= 0:
                args["target_index"] = t_idx
        return "play_card", args
    if 51 <= action_id < NUM_COMBAT_ACTIONS:
        rel = action_id - 51
        p_slot = rel // MAX_ENEMIES
        e_slot = rel % MAX_ENEMIES
        pot_idx = obs["pot_idx_map"][p_slot]
        if pot_idx < 0:
            return "end_turn", None
        args = {"potion_index": pot_idx}
        if obs["pot_target_types"][p_slot] == "AnyEnemy":
            t_idx = obs["enemy_idx_map"][e_slot]
            if t_idx >= 0:
                args["target_index"] = t_idx
        return "use_potion", args
    return "end_turn", None


def encode_expert_combat_action(
    action: str, args: dict[str, Any] | None, obs: dict[str, Any]
) -> int:
    """Map a simulator action tuple back to its 0..75 discrete action ID for BC warm-start."""
    if action == "end_turn" or not args:
        return 0
    if action == "play_card":
        c_idx = int(args.get("card_index", -1))
        if c_idx in obs["hand_idx_map"]:
            c_slot = obs["hand_idx_map"].index(c_idx)
            e_slot = 0
            if obs["hand_target_types"][c_slot] == "AnyEnemy" and "target_index" in args:
                t_idx = int(args["target_index"])
                if t_idx in obs["enemy_idx_map"]:
                    e_slot = obs["enemy_idx_map"].index(t_idx)
            aid = 1 + c_slot * MAX_ENEMIES + e_slot
            if obs["mask"][aid]:
                return aid
    if action == "use_potion":
        p_idx = int(args.get("potion_index", -1))
        if p_idx in obs["pot_idx_map"]:
            p_slot = obs["pot_idx_map"].index(p_idx)
            e_slot = 0
            if obs["pot_target_types"][p_slot] == "AnyEnemy" and "target_index" in args:
                t_idx = int(args["target_index"])
                if t_idx in obs["enemy_idx_map"]:
                    e_slot = obs["enemy_idx_map"].index(t_idx)
            aid = 51 + p_slot * MAX_ENEMIES + e_slot
            if obs["mask"][aid]:
                return aid
    return 0


_BaseModule = nn.Module if nn is not None else object


class Sts2CombatActorCritic(_BaseModule):
    """Entity-Attention Actor-Critic (~900K params) for MaskablePPO combat control."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.g_proj = nn.Sequential(nn.Linear(COMBAT_GLOBAL_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.h_proj = nn.Sequential(nn.Linear(HAND_TOK_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.e_proj = nn.Sequential(nn.Linear(ENEMY_TOK_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.p_proj = nn.Sequential(nn.Linear(POTION_TOK_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())

        # Learned entity-type embeddings: 0=global, 1=hand, 2=enemy, 3=potion
        self.type_emb = nn.Embedding(4, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)

        # Bilinear-style interaction scorers for (card, enemy) and (potion, enemy)
        self.end_turn_head = nn.Linear(d_model, 1)
        self.card_enemy_scorer = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.pot_enemy_scorer = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        g: torch.Tensor,         # [B, 134]
        hand: torch.Tensor,      # [B, 10, 32]
        enemies: torch.Tensor,   # [B, 5, 14]
        potions: torch.Tensor,   # [B, 5, 12]
        mask: torch.Tensor,      # [B, 76] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = g.shape[0]
        device = g.device

        g_t = self.g_proj(g).unsqueeze(1) + self.type_emb(torch.zeros((bsz, 1), dtype=torch.long, device=device))
        h_t = self.h_proj(hand) + self.type_emb(torch.ones((bsz, MAX_HAND), dtype=torch.long, device=device))
        e_t = self.e_proj(enemies) + self.type_emb(torch.full((bsz, MAX_ENEMIES), 2, dtype=torch.long, device=device))
        p_t = self.p_proj(potions) + self.type_emb(torch.full((bsz, MAX_POTIONS), 3, dtype=torch.long, device=device))

        seq = torch.cat([g_t, h_t, e_t, p_t], dim=1)  # [B, 21, D]
        out = self.encoder(seq)

        g_out = out[:, 0, :]                     # [B, D]
        h_out = out[:, 1 : 1 + MAX_HAND, :]      # [B, 10, D]
        e_out = out[:, 1 + MAX_HAND : 1 + MAX_HAND + MAX_ENEMIES, :]  # [B, 5, D]
        p_out = out[:, 1 + MAX_HAND + MAX_ENEMIES :, :]               # [B, 5, D]

        end_logit = self.end_turn_head(g_out)    # [B, 1]

        # Pair every hand slot with every enemy slot + global context -> [B, 10, 5, 3D] -> [B, 50]
        g_ce = g_out.unsqueeze(1).unsqueeze(2).expand(bsz, MAX_HAND, MAX_ENEMIES, self.d_model)
        h_exp = h_out.unsqueeze(2).expand(bsz, MAX_HAND, MAX_ENEMIES, self.d_model)
        e_exp_h = e_out.unsqueeze(1).expand(bsz, MAX_HAND, MAX_ENEMIES, self.d_model)
        ce_logits = self.card_enemy_scorer(torch.cat([h_exp, e_exp_h, g_ce], dim=-1)).squeeze(-1).reshape(bsz, MAX_HAND * MAX_ENEMIES)

        # Pair every potion slot with every enemy slot + global context -> [B, 5, 5, 3D] -> [B, 25]
        g_pe = g_out.unsqueeze(1).unsqueeze(2).expand(bsz, MAX_POTIONS, MAX_ENEMIES, self.d_model)
        p_exp = p_out.unsqueeze(2).expand(bsz, MAX_POTIONS, MAX_ENEMIES, self.d_model)
        e_exp_p = e_out.unsqueeze(1).expand(bsz, MAX_POTIONS, MAX_ENEMIES, self.d_model)
        pe_logits = self.pot_enemy_scorer(torch.cat([p_exp, e_exp_p, g_pe], dim=-1)).squeeze(-1).reshape(bsz, MAX_POTIONS * MAX_ENEMIES)

        logits = torch.cat([end_logit, ce_logits, pe_logits], dim=-1)  # [B, 76]
        masked_logits = logits.masked_fill(~mask, -1e9)

        # Value estimate from global token + mean over all entity tokens
        val = self.value_head(torch.cat([g_out, out.mean(dim=1)], dim=-1)).squeeze(-1)  # [B]
        return masked_logits, val

    def act_single(
        self, obs: dict[str, Any], device: Any, deterministic: bool = False
    ) -> tuple[int, float, float]:
        self.eval()
        with torch.no_grad():
            g = torch.tensor([obs["g"]], dtype=torch.float32, device=device)
            hand = torch.tensor([obs["hand"]], dtype=torch.float32, device=device)
            enemies = torch.tensor([obs["enemies"]], dtype=torch.float32, device=device)
            potions = torch.tensor([obs["potions"]], dtype=torch.float32, device=device)
            mask = torch.tensor([obs["mask"]], dtype=torch.bool, device=device)
            logits, val = self.forward(g, hand, enemies, potions, mask)
            dist = Categorical(logits=logits)
            if deterministic:
                aid = int(torch.argmax(logits, dim=-1).item())
                logp = float(dist.log_prob(torch.tensor([aid], device=device)).item())
            else:
                a_t = dist.sample()
                aid = int(a_t.item())
                logp = float(dist.log_prob(a_t).item())
            return aid, logp, float(val.item())
