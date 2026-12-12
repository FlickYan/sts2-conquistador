"""Brain v9.06 Stage B: Twin-Seed Ascension Ladder (A7/A8/A9/A10) + Macro Draft Icebreaker + Calibrated ΔV_macro + Persistent Winning-Run Replay.

Key scientific pillars:
  1. Strict Combat + Shared-Trunk Freeze (`0.0e+00` drift on `combat_actor`, `combat_critic`, `state_encoder`):
     Preserves 100% of Brain v9.05b's Double-Boss combat prowess (`33%+` synth Double-Boss WR, `8.2:1` potion discipline)
     while updating ONLY `macro_actor`, `macro_critic`, and `aux_head`.
  2. Deterministic Combat + High-Exploration Macro on Twin-Seed Pairs (`A7 / A8 / A9 / A10`):
     Because combat runs greedily (`argmax`) during Stage B rollouts, ANY outcome difference between Twin 1 and
     Twin 2 on the exact same seed is 100% pure macro draft/shop/rest/pathing signal — AND intermediate ascensions
     (`A7 / A8 / A9`, where A9 has 100% identical Floors 1-50 enemy stats to A10!) generate abundant REAL full-run
     victories across diverse scaling & defensive archetypes!
  3. Zero-Shock Macro Logit Softening (`macro_actor.out_proj *= scale`) + Card-Reward Exploration (`T=1.6, eps=0.20`):
     Wakes up 0%-collapsed engine cards (`BARRICADE`, `BODY_SLAM`, `FEEL_NO_PAIN`, `DARK_EMBRACE`, `PYRE`,
     `FLAME_BARRIER`, `TRUE_GRIT`, `UNMOVABLE`, `IMPERVIOUS`) with ZERO change to initial `argmax` ranking.
  4. Rarity-Agnostic Calibrated `ΔV_macro` Instant Credit + Persistent Multi-Archetype Winning-Run Replay Buffer:
     Replaces legacy rarity heuristics with frozen `v9.05b` calibrated `V_macro` potential shaping on card_reward/shop
     steps and permanently retains verified A7-A10 victories (prioritizing A9/A10 + diverse engine decks) so rare
     winning builds are never discarded after 2 PPO epochs.
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .entity_model_v7 import (
    Sts2UnifiedEntityAgentV7,
    V7ForwardOut,
    load_v7_checkpoint,
    save_v7_checkpoint,
)
from .card_semantics import archetype_matrix_from_config, attach_semantics_to_model
from .entity_vocab import ACTION_TYPE_TO_IDX, EntityVocab
from .hf_sync import sync_pull_init_ckpt, sync_pull_run_state, sync_push_run_state
from .metadata import GameMetadata
from .mp_pool import MultiProcSts2Pool, OBS_TENSOR_KEYS
from .muon import MuonOptimizer, select_muon_params
from .ppo_trainer import (
    FLOAT_KEYS,
    LONG_KEYS,
    detect_device,
    packed_np_to_torch_obs,
    summarize_runs,
)
from .v7_trainer import average_v7_checkpoints, score_eval_metrics


def parse_ladder_mix(spec: str) -> list[tuple[int, float]]:
    """Parse ascension ladder mix string like '7:0.25,8:0.25,9:0.30,10:0.20' into normalized [(asc, prob)]."""
    items: list[tuple[int, float]] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a_s, w_s = part.split(":", 1)
            a, w = int(a_s.strip()), float(w_s.strip())
        else:
            a, w = int(part), 1.0
        if w > 0.0:
            items.append((a, w))
    if not items:
        return [(7, 0.25), (8, 0.25), (9, 0.30), (10, 0.20)]
    tot = sum(w for _, w in items)
    return [(a, w / tot) for a, w in items]


def _is_macro_actor_param(name: str) -> bool:
    """`macro_actor` + the v9.07 macro-only semantic card adapter (never touches combat logits)."""
    return name.startswith("macro_actor.") or name.startswith("card_sem_macro_proj.")


def _is_macro_param(name: str) -> bool:
    return _is_macro_actor_param(name) or name.startswith("macro_critic.") or name.startswith("aux_head.")


def freeze_combat_and_trunk(model: Sts2UnifiedEntityAgentV7) -> list[nn.Parameter]:
    """Freeze `state_encoder`, `combat_actor`, `combat_critic`, `aux_hp_head`; train ONLY macro heads."""
    macro_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        is_m = _is_macro_param(name)
        p.requires_grad_(is_m)
        if is_m:
            macro_params.append(p)
    return macro_params


def unfreeze_all(model: Sts2UnifiedEntityAgentV7) -> None:
    for p in model.parameters():
        p.requires_grad_(True)


def soften_macro_actor_head(model: Sts2UnifiedEntityAgentV7, scale: float = 0.60) -> None:
    """Gently scale `macro_actor.out_proj` by `scale` (`0 < scale <= 1`).

    Preserves `argmax` ranking 100% identically while pulling saturated `-9.0` card logits back
    into the non-vanishing gradient & exploration zone.
    """
    if scale <= 0.0 or scale >= 0.999:
        return
    with torch.no_grad():
        model.macro_actor.out_proj.weight.mul_(float(scale))
        if model.macro_actor.out_proj.bias is not None:
            model.macro_actor.out_proj.bias.mul_(float(scale))


def compute_stage_b_behaviour(
    logits_f: torch.Tensor,
    g_num: torch.Tensor,
    act_mask: torch.Tensor,
    card_temp: float = 1.6,
    card_eps: float = 0.20,
    shop_eps: float = 0.08,
    other_eps: float = 0.05,
    explore_arch: torch.Tensor | None = None,
    arch_aff: torch.Tensor | None = None,
    act_types: torch.Tensor | None = None,
    act_eids: torch.Tensor | None = None,
    arch_eps: float = 0.35,
    arch_beta: float = 6.0,
    arch_skip_score: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage-B Behaviour Policy:
      - Combat steps (`g_num[:, 22] > 0.5`): 100% greedy `argmax` (zero combat noise between Twin Seeds!).
      - `card_reward` steps (`g_num[:, 30] > 0.5`): temperature `card_temp` + `card_eps` uniform mixture.
      - `shop` steps (`g_num[:, 33] > 0.5`): `shop_eps` uniform mixture.
      - Other macro steps: `other_eps` uniform mixture.
      - v9.07 Archetype-Consistent Exploration: on `card_reward` steps of episodes that carry an exploration
        goal (`explore_arch > 0`), the uniform component is replaced by an archetype prior
        `softmax(arch_beta * affinity[card, goal])` (skip scores `arch_skip_score`) with weight `arch_eps`.
        The goal is fixed for the WHOLE run, so exploration builds coherent decks instead of random singletons.
    Returns `(aids_t, beh_logp_t)` with exact importance-sampling log-prob for macro steps.
    """
    mask_f = act_mask.float()
    n_legal = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    has_choice = (n_legal > 1.5).float()

    in_combat = g_num[:, 22] > 0.5
    is_card = (g_num[:, 30] > 0.5) & (~in_combat)
    is_shop = (g_num[:, 33] > 0.5) & (~in_combat)

    temp = torch.where(is_card, torch.full_like(g_num[:, 0], float(card_temp)), torch.ones_like(g_num[:, 0])).unsqueeze(-1)
    scaled_logits = (logits_f / temp).masked_fill(~act_mask, -1e9)
    pi_t = torch.softmax(scaled_logits, dim=-1) * mask_f
    pi_t = pi_t / pi_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    eps = torch.where(
        in_combat,
        torch.zeros_like(g_num[:, 0]),
        torch.where(
            is_card,
            torch.full_like(g_num[:, 0], float(card_eps)),
            torch.where(
                is_shop,
                torch.full_like(g_num[:, 0], float(shop_eps)),
                torch.full_like(g_num[:, 0], float(other_eps)),
            ),
        ),
    ).unsqueeze(-1) * has_choice

    u_leg = mask_f / n_legal
    if explore_arch is not None and arch_aff is not None and act_types is not None and act_eids is not None:
        goal = explore_arch.to(device=logits_f.device, dtype=torch.long)
        has_goal = (goal > 0) & is_card & (has_choice.squeeze(-1) > 0.5)
        if bool(has_goal.any()):
            n_vocab, n_arch = int(arch_aff.shape[0]), int(arch_aff.shape[1])
            col = (goal - 1).clamp(0, n_arch - 1).unsqueeze(1).expand_as(act_eids)
            aff = arch_aff[act_eids.clamp(0, n_vocab - 1), col]
            is_pick = act_types == ACTION_TYPE_TO_IDX["select_card_reward"]
            is_skip = act_types == ACTION_TYPE_TO_IDX["skip_card_reward"]
            score = torch.where(is_pick, aff, torch.where(is_skip, torch.full_like(aff, float(arch_skip_score)), torch.zeros_like(aff)))
            prior = torch.softmax((float(arch_beta) * score).masked_fill(~act_mask, -1e9), dim=-1) * mask_f
            prior = prior / prior.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            u_leg = torch.where(has_goal.unsqueeze(-1), prior, u_leg)
            eps = torch.where(has_goal.unsqueeze(-1), torch.full_like(eps, float(arch_eps)), eps)
    beh_p = (1.0 - eps) * pi_t + eps * u_leg
    beh_p = beh_p * mask_f
    beh_p = beh_p / beh_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    greedy_a = logits_f.masked_fill(~act_mask, -1e9).argmax(dim=-1)
    sampled_a = Categorical(probs=beh_p).sample()
    aids = torch.where(in_combat, greedy_a, sampled_a)
    beh_logp = torch.log(beh_p.gather(-1, aids.unsqueeze(-1)).squeeze(-1).clamp(min=1e-8))
    return aids, beh_logp


def apply_calibrated_vmacro_shaping(
    packed_tr: dict[str, Any],
    v_oracle: Sts2UnifiedEntityAgentV7,
    device: Any,
    eta: float = 0.25,
    use_bf16: bool = True,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Add potential-based `eta * clip(V_cal(s_{t+1}) - V_cal(s_t), -2, 2)` to `adv` on card_reward/shop steps."""
    if eta <= 0.0 or not packed_tr or "ep_id" not in packed_tr or "is_card_or_shop" not in packed_tr:
        return {"dv_n": 0, "dv_abs": 0.0}
    n = int(packed_tr["g_num"].shape[0])
    if n < 2:
        return {"dv_n": 0, "dv_abs": 0.0}

    v_oracle.eval()
    v_all = np.zeros(n, dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for i in range(0, n, batch_size):
            sl = {k: packed_tr[k][i : i + batch_size] for k in OBS_TENSOR_KEYS}
            b = packed_np_to_torch_obs(sl, device)
            out: V7ForwardOut = v_oracle(b, return_v7=True)
            v_all[i : i + batch_size] = out.v_macro.float().cpu().numpy()

    ep_ids = packed_tr["ep_id"]
    is_cs = packed_tr["is_card_or_shop"].astype(bool)
    adv = packed_tr["adv"].astype(np.float32, copy=True)

    same_ep = ep_ids[:-1] == ep_ids[1:]
    mask = same_ep & is_cs[:-1]
    cnt = int(mask.sum())
    if cnt > 0:
        dv = np.clip(v_all[1:] - v_all[:-1], -2.0, 2.0)
        adv[:-1][mask] += float(eta) * dv[mask]
        packed_tr["adv"] = adv
        return {"dv_n": cnt, "dv_abs": round(float(np.abs(dv[mask]).mean()), 4)}
    return {"dv_n": 0, "dv_abs": 0.0}


class WinningMacroReplayBuffer:
    """Persistent priority buffer of verified full-run VICTORY macro steps across A7/A8/A9/A10.

    Prioritizes higher Ascension (`A10 > A9 > A8 > A7`) and diverse scaling/defensive builds
    (`ep_diverse == True`) so rare non-aggro victories are retained and reinforced across iterations.
    """

    KEYS = list(OBS_TENSOR_KEYS) + ["a", "ep_asc", "ep_diverse", "is_card_or_shop"]

    def __init__(self, max_steps: int = 8000) -> None:
        self.max_steps = int(max_steps)
        self.data: dict[str, np.ndarray] = {}
        self.prio: np.ndarray = np.zeros(0, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.prio.shape[0])

    def add_from_packed(self, packed_tr: dict[str, Any]) -> int:
        if not packed_tr or "ep_win" not in packed_tr:
            return 0
        win_mask = packed_tr["ep_win"].astype(bool)
        # Keep only choice states (`act_mask.sum(-1) > 1`) from verified victories
        n_leg = packed_tr["act_mask"].sum(axis=-1)
        keep = win_mask & (n_leg > 1)
        n_add = int(keep.sum())
        if n_add == 0:
            return 0

        new_chunk = {k: packed_tr[k][keep] for k in self.KEYS}
        asc = new_chunk["ep_asc"].astype(np.float32)
        div = new_chunk["ep_diverse"].astype(np.float32)
        is_cs = new_chunk["is_card_or_shop"].astype(np.float32)
        # Priority: A10 (+3.0) > A9 (+2.0) > A8 (+1.2) > A7 (+0.7), ×2.0 for diverse engine builds, ×1.4 for draft/shop
        base_p = np.where(asc >= 10, 3.0, np.where(asc >= 9, 2.0, np.where(asc >= 8, 1.2, 0.7)))
        new_prio = (base_p * (1.0 + 1.0 * div) * (1.0 + 0.4 * is_cs)).astype(np.float32)

        if len(self) == 0:
            self.data = new_chunk
            self.prio = new_prio
        else:
            self.data = {k: np.concatenate([self.data[k], new_chunk[k]], axis=0) for k in self.KEYS}
            self.prio = np.concatenate([self.prio, new_prio], axis=0)

        if len(self) > self.max_steps:
            # Keep top-priority + recent diversity without pure FIFO wipeout of A9/A10 diverse wins
            scores = self.prio + np.linspace(0.0, 0.35, len(self), dtype=np.float32)
            top_idx = np.argpartition(scores, -self.max_steps)[-self.max_steps:]
            top_idx.sort()
            self.data = {k: self.data[k][top_idx] for k in self.KEYS}
            self.prio = self.prio[top_idx]
        return n_add

    def sample_batch(self, max_n: int, rng: random.Random) -> dict[str, np.ndarray]:
        n = len(self)
        if n == 0:
            return {}
        k_take = min(n, int(max_n))
        probs = self.prio / max(1e-8, float(self.prio.sum()))
        np_rng = np.random.default_rng(rng.randint(0, 1 << 30))
        idx = np_rng.choice(n, size=k_take, replace=False, p=probs)
        out = {k: self.data[k][idx] for k in self.KEYS}
        out["w"] = self.prio[idx]
        return out


def macro_ladder_gpu_ppo_update(
    model: Sts2UnifiedEntityAgentV7,
    packed_tr: dict[str, Any],
    device: Any,
    ref_model: Sts2UnifiedEntityAgentV7 | None = None,
    use_bf16: bool = True,
    lr: float = 2.0e-5,
    epochs: int = 2,
    batch_size: int = 512,
    clip_eps: float = 0.18,
    kl_coef: float = 0.06,
    target_kl: float = 0.025,
    macro_target_ent: float = 0.65,
    macro_ent_weight: float = 0.03,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.992,
    optimizer_type: str = "adamw",
) -> dict[str, Any]:
    """Macro-only GPU PPO update (`0.0e+00` drift on `combat_actor`, `combat_critic`, `state_encoder`!)."""
    if not packed_tr or "g_num" not in packed_tr or int(packed_tr["g_num"].shape[0]) == 0:
        return {"steps": 0}

    t0 = time.perf_counter()
    macro_params = freeze_combat_and_trunk(model)
    try:
        data = {k: torch.from_numpy(v) for k, v in packed_tr.items() if k in FLOAT_KEYS or k in LONG_KEYS or k in ("act_mask", "a", "logp", "adv", "ret", "y_aux")}
        n = int(data["g_num"].shape[0])

        # Normalize advantages cleanly
        adv_t = data["adv"].float()
        data["adv"] = (adv_t - adv_t.mean()) / adv_t.std().clamp(min=1e-5)

        stage_on_gpu = device.type == "cuda"
        if stage_on_gpu:
            try:
                data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
            except RuntimeError:
                stage_on_gpu = False

        def _slice(idx: torch.Tensor) -> dict[str, Any]:
            b: dict[str, Any] = {}
            nb_c = (device.type == "cuda") and (not stage_on_gpu)
            for k in FLOAT_KEYS:
                t = data[k][idx]
                b[k] = t.float() if stage_on_gpu else t.to(device, dtype=torch.float32, non_blocking=nb_c)
            for k in LONG_KEYS:
                t = data[k][idx]
                b[k] = t.long() if stage_on_gpu else t.to(device, dtype=torch.long, non_blocking=nb_c)
            tm = data["act_mask"][idx]
            b["act_mask"] = tm.bool() if stage_on_gpu else tm.to(device, dtype=torch.bool, non_blocking=nb_c)
            return b

        # Precompute mask-safe float32 ref_logits for KL anchoring
        ref_logits_all: torch.Tensor | None = None
        if ref_model is not None and kl_coef > 0.0:
            ref_model.eval()
            parts: list[torch.Tensor] = []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                for i in range(0, n, batch_size):
                    idx = torch.arange(i, min(i + batch_size, n), device=device if stage_on_gpu else None)
                    b = _slice(idx)
                    ro: V7ForwardOut = ref_model(b, return_v7=True)
                    parts.append(ro.logits.float())
            ref_logits_all = torch.cat(parts, dim=0)

        muon_opt = None
        if optimizer_type == "muon":
            muon_items, adam_p = select_muon_params(model)
            if muon_items:
                muon_opt = MuonOptimizer(muon_items, lr=lr * 3.0, momentum=0.92, weight_decay=1e-4)
            opt_params = adam_p
        else:
            opt_params = macro_params
        opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=1e-4) if opt_params else None

        huber = nn.SmoothL1Loss(reduction="none")
        bce = nn.BCEWithLogitsLoss(reduction="none")
        tgt_ent_t = torch.tensor(macro_target_ent, dtype=torch.float32, device=device)
        zero_t = torch.zeros((), dtype=torch.float32, device=device)

        model.eval()
        model.macro_actor.train()
        model.macro_critic.train()
        model.aux_head.train()

        ema_pairs = [
            (ep, mp)
            for (nm, ep), (_, mp) in zip(ema_model.named_parameters(), model.named_parameters())
            if _is_macro_param(nm)
        ] if ema_model is not None else []
        ema_dst = [p[0] for p in ema_pairs]
        ema_src = [p[1] for p in ema_pairs]

        ep_done = 0
        kl_stopped = False
        last_vals = [0.0] * 6
        nb_copy = (device.type == "cuda") and (not stage_on_gpu)

        for ep in range(epochs):
            perm = torch.randperm(n, device=device if stage_on_gpu else None)
            acc = torch.zeros(6, dtype=torch.float32, device=device)
            nb = 0
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                batch = _slice(idx)
                ba = data["a"][idx].long() if stage_on_gpu else data["a"][idx].to(device, dtype=torch.long, non_blocking=nb_copy)
                bold = data["logp"][idx].float() if stage_on_gpu else data["logp"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                badv = data["adv"][idx].float() if stage_on_gpu else data["adv"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                bret = data["ret"][idx].float() if stage_on_gpu else data["ret"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                byaux = data["y_aux"][idx].float() if stage_on_gpu else data["y_aux"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out: V7ForwardOut = model(batch, return_v7=True)
                    logits_f = out.logits.float()
                    v_m_f = out.v_macro.float()
                    aux_f = out.aux_logits.float()

                    dist = Categorical(logits=logits_f)
                    new_logp = dist.log_prob(ba)
                    # Off-policy importance ratio (beh_logp -> pi_new) safely clamped
                    log_ratio = (new_logp - bold).clamp(-4.0, 4.0)
                    ratio = torch.exp(log_ratio)
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    surr = -torch.min(ratio * badv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv)
                    n_legal = batch["act_mask"].float().sum(dim=-1)
                    has_ch = (n_legal > 1.5).float()
                    ch_cnt = has_ch.sum()
                    pi_loss = torch.where(ch_cnt > 0.5, (surr * has_ch).sum() / ch_cnt.clamp(min=1.0), zero_t)

                    v_loss = huber(v_m_f, bret).mean()
                    aux_loss = bce(aux_f, byaux).mean()

                    m_ent = torch.where(ch_cnt > 0.5, (dist.entropy() * has_ch).sum() / ch_cnt.clamp(min=1.0), tgt_ent_t)
                    ent_pen = macro_ent_weight * ((m_ent - macro_target_ent) ** 2)

                    if ref_logits_all is not None:
                        ref_f = ref_logits_all[idx].float()
                        ref_p = torch.softmax(ref_f, dim=-1)
                        log_p_all = torch.log_softmax(logits_f, dim=-1)
                        kl_terms = torch.where(
                            batch["act_mask"],
                            ref_p * (torch.log_softmax(ref_f, dim=-1) - log_p_all),
                            torch.zeros_like(ref_p),
                        )
                        kl_pen = kl_terms.sum(dim=-1).mean()
                    else:
                        kl_pen = zero_t

                    loss = pi_loss + 0.45 * v_loss + 0.15 * aux_loss + ent_pen + kl_coef * kl_pen

                if opt is not None:
                    opt.zero_grad(set_to_none=True)
                if muon_opt is not None:
                    for _nm, mp_p, _k in muon_opt.items:
                        mp_p.grad = None
                loss.backward()
                gn = nn.utils.clip_grad_norm_(macro_params, 1.0)
                ok = torch.isfinite(gn)
                if muon_opt is not None:
                    muon_opt.step(ok)
                if bool(ok.item()):
                    if opt is not None:
                        opt.step()
                    if ema_dst:
                        with torch.no_grad():
                            torch._foreach_lerp_(ema_dst, ema_src, 1.0 - ema_decay)

                with torch.no_grad():
                    acc[0] += pi_loss.detach()
                    acc[1] += v_loss.detach()
                    acc[2] += aux_loss.detach()
                    acc[3] += m_ent.detach()
                    acc[4] += kl_pen.detach()
                    acc[5] += approx_kl.detach()
                nb += 1

                if nb >= 8 and (nb % 6 == 0) and (float(acc[4].item()) / nb) > 4.0 * target_kl:
                    kl_stopped = True
                    break

            ep_done = ep + 1
            last_vals = (acc / max(1, nb)).cpu().tolist()
            if kl_stopped:
                break

        model.eval()
        return {
            "steps": n,
            "epochs_done": ep_done,
            "kl_stopped": kl_stopped,
            "pi_m": round(last_vals[0], 4),
            "v_m": round(last_vals[1], 4),
            "aux_m": round(last_vals[2], 4),
            "macro_ent": round(last_vals[3], 4),
            "ref_kl": round(last_vals[4], 4),
            "lr": round(lr, 7),
            "gpu_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        unfreeze_all(model)


def sil_macro_wins_update(
    model: Sts2UnifiedEntityAgentV7,
    replay_buf: WinningMacroReplayBuffer,
    device: Any,
    ref_model: Sts2UnifiedEntityAgentV7 | None = None,
    use_bf16: bool = True,
    lr: float = 1.5e-5,
    max_samples: int = 2048,
    batch_size: int = 256,
    kl_coef: float = 0.12,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.992,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """KL-anchored Self-Imitation Learning (SIL) on ONLY `macro_actor` from verified full-run victories."""
    if len(replay_buf) < 64:
        return {"sil_buf": len(replay_buf), "sil_n": 0}
    sample = replay_buf.sample_batch(max_samples, random.Random(rng_seed))
    if not sample:
        return {"sil_buf": len(replay_buf), "sil_n": 0}

    m_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        is_ma = _is_macro_actor_param(name)
        p.requires_grad_(is_ma)
        if is_ma:
            m_params.append(p)
    try:
        data = {k: torch.from_numpy(v) for k, v in sample.items()}
        n = int(data["g_num"].shape[0])
        opt = torch.optim.AdamW(m_params, lr=lr, weight_decay=1e-4)
        model.eval()
        model.macro_actor.train()
        ema_ma = [p for nm, p in (ema_model.named_parameters() if ema_model is not None else []) if _is_macro_actor_param(nm)]
        ce_acc = kl_acc = 0.0
        nb = 0
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            b: dict[str, Any] = {}
            for k in FLOAT_KEYS:
                b[k] = data[k][idx].to(device, dtype=torch.float32)
            for k in LONG_KEYS:
                b[k] = data[k][idx].to(device, dtype=torch.long)
            b["act_mask"] = data["act_mask"][idx].to(device, dtype=torch.bool)
            ba = data["a"][idx].to(device, dtype=torch.long)
            bw = data["w"][idx].to(device, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out: V7ForwardOut = model(b, return_v7=True)
                logits_f = out.logits.float()
                log_p = torch.log_softmax(logits_f, dim=-1)
                nll = -log_p.gather(-1, ba.unsqueeze(-1)).squeeze(-1)
                ce_loss = (nll * bw).sum() / bw.sum().clamp(min=1.0)
                if ref_model is not None and kl_coef > 0.0:
                    with torch.no_grad():
                        ref_f = ref_model(b, return_v7=True).logits.float()
                        ref_p = torch.softmax(ref_f, dim=-1)
                        ref_lp = torch.log_softmax(ref_f, dim=-1)
                    kl_terms = torch.where(b["act_mask"], ref_p * (ref_lp - log_p), torch.zeros_like(ref_p))
                    kl_loss = kl_terms.sum(dim=-1).mean()
                else:
                    kl_loss = torch.zeros((), dtype=torch.float32, device=device)
                loss = ce_loss + kl_coef * kl_loss

            if not loss.requires_grad:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(m_params, 1.0)
            if bool(torch.isfinite(gn).item()):
                opt.step()
                if ema_ma:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_ma, m_params, 1.0 - ema_decay)
            ce_acc += float(ce_loss.detach().item())
            kl_acc += float(kl_loss.detach().item())
            nb += 1
        model.eval()
        return {
            "sil_buf": len(replay_buf),
            "sil_n": n,
            "sil_ce": round(ce_acc / max(1, nb), 4),
            "sil_kl": round(kl_acc / max(1, nb), 4),
        }
    finally:
        unfreeze_all(model)


# Training-ONLY Floor-1 Archetype Seed Cards (Trick 1: 35% of training seed groups start with 1 core engine card)
ARCH_SEED_CARDS: tuple[tuple[str, float], ...] = (
    ("CARD.BARRICADE", 0.22),
    ("CARD.FEEL_NO_PAIN", 0.16),
    ("CARD.DARK_EMBRACE", 0.14),
    ("CARD.UNMOVABLE", 0.14),
    ("CARD.PYRE", 0.12),
    ("CARD.FLAME_BARRIER", 0.08),
    ("CARD.DEMON_FORM", 0.08),
    ("CARD.TRUE_GRIT", 0.06),
)


def run_v9_macro_ladder(
    meta_path: Path,
    out_dir: Path,
    dll_path: Path | None = None,
    init_v7_ckpt: str = "runs/ckpts_v9_05b_arena_a10/v9_05b_arena_latest.pt",
    character: str = "Ironclad",
    iters: int = 24,
    games_per_iter: int = 576,
    group_k: int = 6,
    arch_seed_prob: float = 0.35,
    ladder_mix: str = "7:0.25,8:0.25,9:0.30,10:0.20",
    macro_soften: float = 0.60,
    card_temp: float = 1.6,
    card_eps: float = 0.20,
    dv_eta: float = 0.25,
    eval_every: int = 3,
    eval_a0_games: int = 50,
    eval_a9_games: int = 100,
    eval_a10_games: int = 200,
    eval_a0_prefix: str = "unseen_truth_a0_",
    eval_a9_prefix: str = "fresh_a9_",
    eval_a10_prefix: str = "fresh200_a10_",
    num_workers: int = 8,
    envs_per_worker: int = 6,
    batch_size: int = 512,
    ppo_epochs: int = 2,
    ema_decay: float = 0.992,
    optimizer_type: str = "adamw",
    soup_top_k: int = 5,
    run_tag: str = "v9_06_macro_ladder",
    stage: str = "a10",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    device_req: str = "auto",
    semantics_path: str = "",
    attach_semantics: bool = True,
    arch_explore_frac: float = 0.0,
    arch_eps: float = 0.35,
    arch_beta: float = 6.0,
    arch_skip_score: float = 0.45,
    archetypes_path: str = "",
) -> dict[str, Any]:
    """Full resumable Brain v9.06 Stage B Macro Ascension Ladder trainer.

    v9.07 options:
      * `semantics_path` + `attach_semantics`: zero-shock LLM card semantics (Part A); `card_sem_macro_proj`
        trains together with `macro_actor` while combat stays bit-exact.
      * `arch_explore_frac > 0`: that fraction of each Twin-Seed group gets a fixed archetype goal for the whole
        run (Part B). The prior comes from the LLM affinities in `semantics_path`, or - without it - from the
        core-card lists in `configs/card_archetypes.json`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    soup_dir = out_dir / "soup_pool"
    soup_dir.mkdir(parents=True, exist_ok=True)
    device, use_bf16 = detect_device(device_req)

    meta = GameMetadata(meta_path)
    vocab = EntityVocab.from_metadata(meta)
    ladder_spec = parse_ladder_mix(ladder_mix)

    if hf_repo:
        sync_pull_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    state_p = out_dir / f"{run_tag}_state.json"
    latest_ckpt = out_dir / f"{run_tag}_latest.pt"
    best_ckpt = out_dir / f"{run_tag}_best.pt"
    best_a10_ckpt = out_dir / f"{run_tag}_best_a10.pt"
    soup_ckpt = out_dir / f"{run_tag}_soup.pt"
    hist_p = out_dir / f"sprint_{run_tag}_history.jsonl"

    def _make_eval_fn(net: Sts2UnifiedEntityAgentV7):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = net(batch)
                logits_f = logits.float()
                aids_t = logits_f.argmax(dim=-1)
                logps_t = Categorical(logits=logits_f).log_prob(aids_t)
                packed_out = torch.stack([aids_t.float(), logps_t, vals.float()], dim=0).cpu().tolist()
            return [int(x) for x in packed_out[0]], packed_out[1], packed_out[2]
        return _fn

    arch_state: dict[str, Any] = {"aff": None, "names": []}

    def _make_rollout_fn(net: Sts2UnifiedEntityAgentV7, cur_card_temp: float, cur_card_eps: float, cur_arch_eps: float = 0.0):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = net(batch)
                goal_np = packed_obs.get("explore_arch")
                goal_t = torch.as_tensor(np.asarray(goal_np, dtype=np.int64), device=device) if goal_np is not None else None
                aids_t, beh_lp = compute_stage_b_behaviour(
                    logits.float(),
                    batch["g_num"],
                    batch["act_mask"],
                    card_temp=cur_card_temp,
                    card_eps=cur_card_eps,
                    explore_arch=goal_t,
                    arch_aff=arch_state["aff"],
                    act_types=batch["act_types"],
                    act_eids=batch["act_ent_ids"],
                    arch_eps=cur_arch_eps,
                    arch_beta=arch_beta,
                    arch_skip_score=arch_skip_score,
                )
                packed_out = torch.stack([aids_t.float(), beh_lp, vals.float()], dim=0).cpu().tolist()
            return [int(x) for x in packed_out[0]], packed_out[1], packed_out[2]
        return _fn

    eval_jobs = (
        [(f"{eval_a0_prefix}{i + 1:04d}", 0) for i in range(max(0, eval_a0_games))]
        + [(f"{eval_a9_prefix}{i + 1:04d}", 9) for i in range(max(0, eval_a9_games))]
        + [(f"{eval_a10_prefix}{i + 1:04d}", 10) for i in range(max(0, eval_a10_games))]
    )

    start_iter = 1
    best_score = -1e9
    soup_entries: list[dict[str, Any]] = []

    if state_p.exists() and latest_ckpt.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        start_iter = int(st.get("last_iter", 0)) + 1
        best_score = float(st.get("best_score", -1e9))
        soup_entries = [e for e in (st.get("soup_entries") or []) if (soup_dir / str(e.get("file", ""))).exists()]
        model, vocab, pl = load_v7_checkpoint(latest_ckpt, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in pl:
            ema_model.load_state_dict(pl["ema_state_dict"])
            ema_model.eval()
            model.load_state_dict(ema_model.state_dict())
            model.eval()
        print(f"[STAGE-B RESUME] Resumed {run_tag} from iter {start_iter - 1} (best={best_score:.2f})", flush=True)
    else:
        init_p = Path(init_v7_ckpt)
        if not init_p.exists() and hf_repo:
            dl = sync_pull_init_ckpt(hf_repo, init_v7_ckpt, out_dir / "ladder_init.pt", token=hf_token)
            if dl is not None:
                init_p = dl
        model, vocab, pl = load_v7_checkpoint(init_p, device)
        if "ema_state_dict" in pl:
            model.load_state_dict(pl["ema_state_dict"])
        model.eval()
        ema_model = copy.deepcopy(model).eval()

        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev0 = epool.run_batch(eval_jobs, _make_eval_fn(ema_model), record_transitions=False, mode="eval", character=character, seed_rng=99000)
        ev0_s = ev0["summaries"]
        sa0_0 = summarize_runs([s for s in ev0_s if s["ascension"] == 0], f"{run_tag.upper()} INIT0 HELD-OUT A0 (Strict No-SL)")
        sa9_0 = summarize_runs([s for s in ev0_s if s["ascension"] == 9], f"{run_tag.upper()} INIT0 HELD-OUT A9 (Strict No-SL)")
        sa10_0 = summarize_runs([s for s in ev0_s if s["ascension"] == 10], f"{run_tag.upper()} INIT0 HELD-OUT A10 (Strict No-SL)")
        best_score, _, _ = score_eval_metrics(sa0_0, sa10_0, a10_mix=1.0, is_pure_a10=True)
        print(
            f"[STAGE-B INIT0] A10_Score={best_score:.2f} | A9_WR={sa9_0.get('win_rate_pct', 0.0)}% | "
            f"A10_WR={sa10_0.get('win_rate_pct', 0.0)}% | Boss1={sa10_0.get('boss1_pct', 0.0)}%",
            flush=True,
        )
        extra0 = {
            "iter": 0,
            "best_score": best_score,
            "best_a10_score": best_score,
            "a0": sa0_0,
            "a9": sa9_0,
            "a10": sa10_0,
            "init_from": str(init_v7_ckpt),
        }
        save_v7_checkpoint(latest_ckpt, model, vocab, extra=extra0)
        save_v7_checkpoint(best_ckpt, ema_model, vocab, extra=extra0)
        save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra=extra0)
        state_p.write_text(json.dumps({"last_iter": 0, "best_score": round(best_score, 3), "soup_entries": soup_entries}, indent=2), encoding="utf-8")
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"iter": 0, "score": round(best_score, 3), "status": "ladder_init", "a0": sa0_0, "a9": sa9_0, "a10": sa10_0}) + "\n")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

        # One-time zero-shock macro logit softening (preserves argmax, wakes up -9.0 collapsed cards!)
        if macro_soften < 0.999:
            soften_macro_actor_head(model, scale=macro_soften)
            soften_macro_actor_head(ema_model, scale=macro_soften)
            print(f"[STAGE-B ICEBREAKER] Softened macro_actor.out_proj by {macro_soften:.2f}x (argmax 100% preserved!)", flush=True)

    # v9.07 Part A: zero-shock LLM card semantics (bit-exact until card_sem_macro_proj moves)
    sem_obj = None
    if semantics_path and attach_semantics:
        sem_obj, sem_info = attach_semantics_to_model(model, vocab.cards, semantics_path, character)
        attach_semantics_to_model(ema_model, vocab.cards, semantics_path, character)
        print(f"[STAGE-B SEMANTICS] {sem_info}", flush=True)
    # v9.07 Part B: archetype affinity prior for archetype-consistent card_reward exploration
    if arch_explore_frac > 0.0:
        if semantics_path:
            if sem_obj is None:
                from .card_semantics import CardSemantics

                sem_obj = CardSemantics.load(semantics_path)
            a_names, a_mat = sem_obj.arch_matrix(vocab.cards, character)
            a_src = f"LLM ({sem_obj.model_name})"
        else:
            a_names, a_mat = archetype_matrix_from_config(vocab.cards, character, archetypes_path or None)
            a_src = "configs core-card lists"
        if a_names:
            arch_state["aff"] = torch.as_tensor(a_mat, dtype=torch.float32, device=device)
            arch_state["names"] = list(a_names)
            print(f"[STAGE-B ARCH-EXPLORE] {len(a_names)} archetypes {a_names} from {a_src}, frac={arch_explore_frac:.2f}", flush=True)
        else:
            print(f"[STAGE-B ARCH-EXPLORE] no archetypes for {character}; disabled", flush=True)

    # Frozen oracle = calibrated v9.05b model (for ΔV_macro potential shaping + softened KL reference)
    v_oracle = copy.deepcopy(ema_model).eval()
    for p in v_oracle.parameters():
        p.requires_grad_(False)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    replay_buf = WinningMacroReplayBuffer(max_steps=8000)

    pool = MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=(arch_seed_prob > 0.0))
    pool.__enter__()
    try:
        arch_cids = [c for c, _ in ARCH_SEED_CARDS]
        arch_wts = [w for _, w in ARCH_SEED_CARDS]
        k_grp = max(2, int(group_k))
        for it in range(start_iter, iters + 1):
            frac = float(it) / max(1.0, float(iters))
            cur_lr = 2.5e-5 if frac <= 0.45 else (1.8e-5 if frac <= 0.80 else 1.0e-5)
            # Anneal card exploration gently from high icebreaker -> refined polish
            cur_eps = max(0.08, card_eps * (1.0 - 0.50 * frac))
            cur_temp = max(1.15, card_temp - 0.35 * frac)
            cur_arch_eps = max(0.12, arch_eps * (1.0 - 0.50 * frac))
            n_arch = len(arch_state["names"])
            n_arch_twins = int(round(arch_explore_frac * k_grp)) if n_arch > 0 else 0

            rng = random.Random(73000 + it * 1009)
            n_groups = max(1, games_per_iter // k_grp)
            ascs = [a for a, _ in ladder_spec]
            probs = [w for _, w in ladder_spec]
            jobs: list[tuple[Any, ...]] = []
            n_seeded_groups = 0
            for g in range(n_groups):
                asc_g = rng.choices(ascs, weights=probs, k=1)[0]
                sd = f"{run_tag}_it{it:02d}_a{asc_g}_g{g:04d}"
                pgid = g + 1
                inj_cid = ""
                if arch_seed_prob > 0.0 and rng.random() < arch_seed_prob:
                    inj_cid = rng.choices(arch_cids, weights=arch_wts, k=1)[0]
                    n_seeded_groups += 1
                # Archetype goals for this Twin-Seed group: distinct archetypes on the same seed (clean comparison),
                # or - when a Floor-1 engine card was injected - its best-matching archetype for every goal twin.
                goals = [0] * k_grp
                if n_arch_twins > 0:
                    if inj_cid and inj_cid in vocab.cards:
                        row = arch_state["aff"][vocab.cards[inj_cid]]
                        best = int(row.argmax().item()) + 1 if float(row.max().item()) > 0.0 else 0
                        goals[:n_arch_twins] = [best] * n_arch_twins
                    else:
                        off = rng.randrange(n_arch)
                        goals[:n_arch_twins] = [((off + j) % n_arch) + 1 for j in range(n_arch_twins)]
                    rng.shuffle(goals)
                for tw in range(k_grp):
                    jobs.append((sd, asc_g, pgid, inj_cid, goals[tw]))

            t_r = time.perf_counter()
            roll = pool.run_batch(
                jobs,
                _make_rollout_fn(model, cur_card_temp=cur_temp, cur_card_eps=cur_eps, cur_arch_eps=cur_arch_eps),
                record_transitions=True,
                mode="v9_macro_ladder",
                character=character,
                seed_rng=55000 + it * 31,
            )
            sums = roll["summaries"]
            tr = roll["packed_transitions"]

            # Per-ascension absolute win count & rate breakdown
            asc_stats = {}
            tot_wins = sum(1 for s in sums if s["victory"])
            for a_val in sorted({s["ascension"] for s in sums}):
                sub = [s for s in sums if s["ascension"] == a_val]
                w_cnt = sum(1 for s in sub if s["victory"])
                a3_cnt = sum(1 for s in sub if s["act"] >= 3 or s["victory"])
                asc_stats[f"A{a_val}"] = f"{w_cnt}/{len(sub)}({w_cnt*100/len(sub):.1f}%win,{a3_cnt*100/len(sub):.0f}%a3)"
            # Per-archetype-goal outcome telemetry (goal 0 = plain policy exploration)
            arch_stats: dict[str, str] = {}
            if n_arch_twins > 0:
                for gid in sorted({int(s.get("explore_arch", 0)) for s in sums}):
                    sub = [s for s in sums if int(s.get("explore_arch", 0)) == gid]
                    nm = "none" if gid == 0 else arch_state["names"][gid - 1]
                    w_cnt = sum(1 for s in sub if s["victory"])
                    fl = sum(s["total_floor"] for s in sub) / max(1, len(sub))
                    arch_stats[nm] = f"{w_cnt}/{len(sub)}w,fl{fl:.1f}"

            dv_stats = apply_calibrated_vmacro_shaping(tr, v_oracle, device, eta=dv_eta, use_bf16=use_bf16)
            n_buf_added = replay_buf.add_from_packed(tr)

            ppo_stats = macro_ladder_gpu_ppo_update(
                model=model,
                packed_tr=tr,
                device=device,
                ref_model=v_oracle,
                use_bf16=use_bf16,
                lr=cur_lr,
                epochs=ppo_epochs,
                batch_size=batch_size,
                ema_model=ema_model,
                ema_decay=ema_decay,
                optimizer_type=optimizer_type,
            )
            sil_stats = sil_macro_wins_update(
                model=model,
                replay_buf=replay_buf,
                device=device,
                ref_model=v_oracle,
                use_bf16=use_bf16,
                ema_model=ema_model,
                ema_decay=ema_decay,
                rng_seed=9100 + it,
            )
            ppo_stats.update(dv_stats)
            ppo_stats.update(sil_stats)
            ppo_stats["buf_add"] = n_buf_added
            print(
                f"[STAGE-B ITER {it:02d}/{iters}] games={len(sums)}/{len(jobs)} (K={k_grp}, seeded={n_seeded_groups}/{n_groups}, wins={tot_wins}) "
                f"({time.perf_counter() - t_r:.1f}s) eps={cur_eps:.2f} T={cur_temp:.2f} arch_eps={cur_arch_eps:.2f} | ladder={asc_stats} "
                f"| arch={arch_stats} | ppo={json.dumps(ppo_stats)}",
                flush=True,
            )

            is_eval = (it % eval_every == 0) or (it == iters)
            if is_eval:
                # Strictly separate Strict No-SL eval pool (allow_debug=False, 0% injection!)
                pool.__exit__(None, None, None)
                t_ev = time.perf_counter()
                with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
                    ev = epool.run_batch(eval_jobs, _make_eval_fn(ema_model), record_transitions=False, mode="eval", character=character, seed_rng=99900 + it)
                ev_s = ev["summaries"]
                sa0 = summarize_runs([s for s in ev_s if s["ascension"] == 0], f"{run_tag.upper()} IT{it:02d} HELD-OUT A0 (Strict No-SL)")
                sa9 = summarize_runs([s for s in ev_s if s["ascension"] == 9], f"{run_tag.upper()} IT{it:02d} HELD-OUT A9 (Strict No-SL)")
                sa10 = summarize_runs([s for s in ev_s if s["ascension"] == 10], f"{run_tag.upper()} IT{it:02d} HELD-OUT A10 (Strict No-SL)")
                sc, _, _ = score_eval_metrics(sa0, sa10, a10_mix=1.0, is_pure_a10=True)
                status = "kept"
                if sc > best_score:
                    best_score = sc
                    status = "new_best"
                    ex_b = {"iter": it, "best_score": best_score, "best_a10_score": best_score, "score": sc, "a10_score": sc, "a0": sa0, "a9": sa9, "a10": sa10}
                    save_v7_checkpoint(best_ckpt, ema_model, vocab, extra=ex_b)
                    save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra=ex_b)

                if soup_top_k > 1:
                    soup_entries = [e for e in soup_entries if int(e.get("iter", -1)) != it and (soup_dir / str(e.get("file", ""))).exists()]
                    if len(soup_entries) < soup_top_k or sc > min(float(e["score"]) for e in soup_entries):
                        fn = f"{run_tag}_ema_it{it:02d}.pt"
                        save_v7_checkpoint(soup_dir / fn, ema_model, vocab, extra={"iter": it, "score": sc, "a0": sa0, "a9": sa9, "a10": sa10})
                        soup_entries.append({"iter": it, "score": round(sc, 3), "file": fn})
                        soup_entries.sort(key=lambda e: float(e["score"]), reverse=True)
                        for dr in soup_entries[soup_top_k:]:
                            dp = soup_dir / str(dr.get("file", ""))
                            if dp.exists():
                                dp.unlink()
                        soup_entries = soup_entries[:soup_top_k]

                print(
                    f"[STAGE-B Gating Iter {it}] A10_Score={sc:.2f} (best={best_score:.2f} -> {status}) | "
                    f"A9_WR={sa9.get('win_rate_pct', 0.0)}% | A10_WR={sa10.get('win_rate_pct', 0.0)}% | {time.perf_counter() - t_ev:.1f}s",
                    flush=True,
                )
                with hist_p.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps({"iter": it, "score": round(sc, 3), "status": status, "ladder": asc_stats, "arch": arch_stats, "a0": sa0, "a9": sa9, "a10": sa10, "ppo": ppo_stats}) + "\n")
                if it < iters:
                    pool = MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=(arch_seed_prob > 0.0))
                    pool.__enter__()

            save_v7_checkpoint(
                latest_ckpt,
                model,
                vocab,
                extra={"iter": it, "best_score": best_score, "best_a10_score": best_score, "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}},
            )
            state_p.write_text(json.dumps({"last_iter": it, "best_score": round(best_score, 3), "soup_entries": soup_entries}, indent=2), encoding="utf-8")
            if hf_repo and (it % 2 == 0 or is_eval):
                sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

        # Final Top-K EMA FP64 Model Soup (strict No-SL eval pool)
        if len(soup_entries) >= 2:
            paths = [soup_dir / str(e["file"]) for e in soup_entries if (soup_dir / str(e["file"])).exists()]
            if len(paths) >= 2:
                average_v7_checkpoints(paths, soup_ckpt)
                sm, svocab, _ = load_v7_checkpoint(soup_ckpt, device)
                sm.eval()
                with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
                    ev_soup = epool.run_batch(eval_jobs, _make_eval_fn(sm), record_transitions=False, mode="eval", character=character, seed_rng=99999)
                es = ev_soup["summaries"]
                sa0_s = summarize_runs([s for s in es if s["ascension"] == 0], f"{run_tag.upper()} MODEL SOUP HELD-OUT A0 (Strict No-SL)")
                sa9_s = summarize_runs([s for s in es if s["ascension"] == 9], f"{run_tag.upper()} MODEL SOUP HELD-OUT A9 (Strict No-SL)")
                sa10_s = summarize_runs([s for s in es if s["ascension"] == 10], f"{run_tag.upper()} MODEL SOUP HELD-OUT A10 (Strict No-SL)")
                sc_s, _, _ = score_eval_metrics(sa0_s, sa10_s, a10_mix=1.0, is_pure_a10=True)
                print(
                    f"[STAGE-B MODEL SOUP] Top-{len(paths)} A10_Score={sc_s:.2f} vs best={best_score:.2f} | "
                    f"A9_WR={sa9_s.get('win_rate_pct', 0.0)}% | A10_WR={sa10_s.get('win_rate_pct', 0.0)}%",
                    flush=True,
                )
                if sc_s > best_score:
                    best_score = sc_s
                    ex_s = {"iter": iters, "best_score": best_score, "best_a10_score": best_score, "score": sc_s, "a0": sa0_s, "a9": sa9_s, "a10": sa10_s, "model_soup": True}
                    save_v7_checkpoint(best_ckpt, sm, svocab, extra=ex_s)
                    save_v7_checkpoint(best_a10_ckpt, sm, svocab, extra=ex_s)
                if hf_repo:
                    sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)
    finally:
        pool.__exit__(None, None, None)

    return {"run_tag": run_tag, "best_score": round(best_score, 3), "iters": iters}
