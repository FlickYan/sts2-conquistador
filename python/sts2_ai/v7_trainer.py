"""Brain v7 Decoupled GPU PPO Trainer & Zero-Shock v6->v7 Distillation Pipeline.

Built from Day 1 with:
  - Physically decoupled Combat vs. Macro Action & Critic heads (Sts2UnifiedEntityAgentV7, 7.58M params)
  - Apotheosis-inspired Decoupled Credit Assignment (V_macro 30-55 step GAE + W_combat -> V_macro bootstrap)
  - All #x200 GPU accelerations: VRAM buffer pre-staging, float32 mask-safe precomputed ref_logits
    (zero fp16 -inf NaN risk!), zero-sync torch.where losses, fused AdamW, _foreach_lerp_ EMA, bf16 autocast
  - Full HF Private Repo auto-resume & checkpoint relay for Colab L4 / Windows / Mac.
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

from .entity_model import Sts2UnifiedEntityAgent, load_v4_state_dict_compat
from .entity_model_v7 import (
    Sts2UnifiedEntityAgentV7,
    V7ForwardOut,
    load_v7_checkpoint,
    save_v7_checkpoint,
)
from .entity_vocab import ACTION_TYPE_TO_IDX, EntityVocab
from .hf_sync import (
    sync_pull_init_ckpt,
    sync_pull_run_state,
    sync_push_run_state,
)
from .metadata import GameMetadata
from .mp_pool import MultiProcSts2Pool
from .muon import MuonOptimizer, select_muon_params
from .ppo_trainer import (
    FLOAT_KEYS,
    LONG_KEYS,
    EliteSilBuffer,
    compute_behaviour_probs,
    detect_device,
    packed_np_to_torch_obs,
    summarize_runs,
)
from .v7_distill import compute_v6_to_v7_distill_loss


def _slice_obs_v7(src: dict[str, Any], idx_t: Any, device: Any, stage_on_gpu: bool) -> dict[str, Any]:
    nb_copy = (device.type == "cuda") and (not stage_on_gpu)
    b: dict[str, Any] = {}
    for k in FLOAT_KEYS:
        t = src[k][idx_t]
        b[k] = t.float() if stage_on_gpu else t.to(device, dtype=torch.float32, non_blocking=nb_copy)
    for k in LONG_KEYS:
        t = src[k][idx_t]
        b[k] = t.long() if stage_on_gpu else t.to(device, dtype=torch.long, non_blocking=nb_copy)
    tm = src["act_mask"][idx_t]
    b["act_mask"] = tm.bool() if stage_on_gpu else tm.to(device, dtype=torch.bool, non_blocking=nb_copy)
    return b


def distill_v6_to_v7_from_buffer(
    student: Sts2UnifiedEntityAgentV7,
    teacher: Sts2UnifiedEntityAgent,
    packed_tr: dict[str, Any],
    device: Any,
    use_bf16: bool = True,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 4e-4,
    temperature: float = 1.2,
    macro_policy_weight: float = 1.8,
) -> dict[str, Any]:
    """Zero-shock offline distillation from frozen v6 teacher into fresh 7.58M v7 student."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = {k: torch.from_numpy(v) for k, v in packed_tr.items() if k in FLOAT_KEYS or k in LONG_KEYS or k == "act_mask"}
    n = int(data["g_num"].shape[0])
    stage_on_gpu = device.type == "cuda"
    if stage_on_gpu:
        try:
            data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        except RuntimeError:
            stage_on_gpu = False

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student.train()
    try:
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    last_stats: dict[str, Any] = {}
    for ep in range(epochs):
        perm = torch.randperm(n, device=device if stage_on_gpu else None)
        kl_c_s = kl_m_s = vc_s = vm_s = acc_c_s = acc_m_s = 0.0
        nb_c = nb_m = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            batch = _slice_obs_v7(data, idx, device, stage_on_gpu)
            opt.zero_grad(set_to_none=True)
            loss, m = compute_v6_to_v7_distill_loss(
                student=student,
                teacher=teacher,
                batch=batch,
                temperature=temperature,
                macro_policy_weight=macro_policy_weight,
                use_bf16=use_bf16,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

            if m.n_combat > 0:
                kl_c_s += m.kl_combat
                vc_s += m.val_loss_combat
                acc_c_s += m.top1_acc_combat
                nb_c += 1
            if m.n_macro > 0:
                kl_m_s += m.kl_macro
                vm_s += m.val_loss_macro
                acc_m_s += m.top1_acc_macro
                nb_m += 1
        sched.step()
        last_stats = {
            "epoch": ep + 1,
            "steps": n,
            "kl_combat": round(kl_c_s / max(1, nb_c), 4),
            "kl_macro": round(kl_m_s / max(1, nb_m), 4),
            "v_loss_c": round(vc_s / max(1, nb_c), 4),
            "v_loss_m": round(vm_s / max(1, nb_m), 4),
            "top1_combat": round(acc_c_s / max(1, nb_c) * 100.0, 2),
            "top1_macro": round(acc_m_s / max(1, nb_m) * 100.0, 2),
            "lr": round(float(sched.get_last_lr()[0]), 6),
            "gpu_s": round(time.perf_counter() - t0, 2),
        }
        print(f"[V7-DISTILL ep={ep + 1:02d}/{epochs}] {json.dumps(last_stats)}", flush=True)

    student.eval()
    return last_stats


def v7_gpu_ppo_update(
    model: Sts2UnifiedEntityAgentV7,
    packed_tr: dict[str, Any],
    device: Any,
    use_bf16: bool = True,
    lr: float = 1.6e-5,
    epochs: int = 2,
    batch_size: int = 512,
    clip_eps: float = 0.16,
    target_kl: float = 0.025,
    ent_coef: float = 0.014,
    combat_target_ent: float = 0.34,
    combat_ent_weight: float = 0.025,
    kl_coef: float = 0.04,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.996,
    sil_buf: EliteSilBuffer | None = None,
    sil_weight: float = 0.10,
    rem_teach_coef: float = 0.0,
    optimizer_type: str = "adamw",
    sem_lr_mult: float = 1.0,
    arch_imit_coef: float = 0.0,
) -> dict[str, Any]:
    """Decoupled Combat/Macro GPU PPO update with VRAM staging & float32 mask-safe ref_logits."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = {k: torch.from_numpy(v) for k, v in packed_tr.items()}
    n = int(data["g_num"].shape[0])

    # Separate Combat vs. Macro Advantage Normalization
    adv = data["adv"].float().clone()
    is_c_all = data["g_num"][:, 22] > 0.5
    is_m_all = ~is_c_all
    if int(is_c_all.sum().item()) > 8:
        adv[is_c_all] = (adv[is_c_all] - adv[is_c_all].mean()) / (adv[is_c_all].std() + 1e-8)
    if int(is_m_all.sum().item()) > 8:
        adv[is_m_all] = (adv[is_m_all] - adv[is_m_all].mean()) / (adv[is_m_all].std() + 1e-8)
    if int(is_c_all.sum().item()) <= 8 or int(is_m_all.sum().item()) <= 8:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    data["adv"] = adv

    stage_on_gpu = device.type == "cuda"
    if stage_on_gpu:
        try:
            data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        except RuntimeError:
            stage_on_gpu = False

    use_sil = bool(sil_buf is not None and sil_buf.size >= 1500 and sil_weight > 0.0)
    sil_bs = min(max(64, batch_size // 2), 256)
    sil_gpu: dict[str, Any] | None = None
    if use_sil and sil_buf is not None and stage_on_gpu:
        try:
            sil_gpu = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in sil_buf.data.items()}
        except RuntimeError:
            sil_gpu = None

    # Pre-compute frozen ref_logits in float32 ONCE (strictly prevents fp16 -1e9 -> -inf NaN!)
    ref_logits_all = None
    sil_ref_logits_all = None
    if kl_coef > 0.0:
        model.eval()
        inf_bs = max(batch_size * 2, 512)
        ref_chunks: list[Any] = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for i in range(0, n, inf_bs):
                idx_c = torch.arange(i, min(i + inf_bs, n), device=device if stage_on_gpu else None)
                rl, _, _ = model(_slice_obs_v7(data, idx_c, device, stage_on_gpu))
                ref_chunks.append(rl.float())
        ref_logits_all = torch.cat(ref_chunks, dim=0)

        if use_sil and sil_buf is not None:
            sil_n = sil_buf.size
            s_ref_chunks: list[Any] = []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                for i in range(0, sil_n, inf_bs):
                    end_i = min(i + inf_bs, sil_n)
                    if sil_gpu is not None:
                        s_idx_c = torch.arange(i, end_i, device=device)
                        sb = _slice_obs_v7(sil_gpu, s_idx_c, device, True)
                    else:
                        sb = {k: torch.from_numpy(sil_buf.data[k][i:end_i]).to(device, dtype=torch.float32) for k in FLOAT_KEYS}
                        for k in LONG_KEYS:
                            sb[k] = torch.from_numpy(sil_buf.data[k][i:end_i]).to(device, dtype=torch.long)
                        sb["act_mask"] = torch.from_numpy(sil_buf.data["act_mask"][i:end_i]).to(device, dtype=torch.bool)
                    srl, _, _ = model(sb)
                    s_ref_chunks.append(srl.float())
            sil_ref_logits_all = torch.cat(s_ref_chunks, dim=0)

    model.train()
    muon_opt: MuonOptimizer | None = None
    muon_ids: set[int] = set()
    if optimizer_type == "muon":
        muon_items = select_muon_params(model)
        if muon_items:
            muon_opt = MuonOptimizer(muon_items, lr=lr, momentum=0.95, nesterov=True, ns_steps=5, rms=0.2, weight_decay=1e-4)
            muon_ids = set(muon_opt.param_ids)

    base_adam: list[Any] = []
    sem_adam: list[Any] = []
    for nm, p in model.named_parameters():
        if not p.requires_grad or id(p) in muon_ids:
            continue
        if sem_lr_mult > 1.0 and nm.startswith("card_sem_"):
            sem_adam.append(p)
        else:
            base_adam.append(p)

    adam_groups: list[dict[str, Any]] = [{"params": base_adam, "lr": lr}]
    if sem_adam:
        adam_groups.append({"params": sem_adam, "lr": lr * float(sem_lr_mult)})

    try:
        opt = torch.optim.AdamW(adam_groups, lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(adam_groups, lr=lr, weight_decay=1e-4)

    huber_none = nn.SmoothL1Loss(reduction="none")
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    mse_none = nn.MSELoss(reduction="none")

    ema_params = list(ema_model.parameters()) if ema_model is not None else []
    src_params = list(model.parameters()) if ema_model is not None else []
    has_hp_targets = ("hp_post" in data) and ("hp_mask" in data)
    has_rem_tgt = "rem_tgt" in data
    has_arch_imit = (arch_imit_coef > 0.0) and ("arch_imit_w" in data)
    zero_t = torch.tensor(0.0, device=device)
    target_ent_t = torch.tensor(combat_target_ent, device=device)

    last_vals = [0.0] * 13
    ep_done = 0
    kl_stopped = False
    non_block = (device.type == "cuda") and (not stage_on_gpu)

    for ep in range(epochs):
        perm = torch.randperm(n, device=device if stage_on_gpu else None)
        acc = torch.zeros(13, dtype=torch.float32, device=device)
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            batch = _slice_obs_v7(data, idx, device, stage_on_gpu)

            if stage_on_gpu:
                ba = data["a"][idx].long()
                bold = data["logp"][idx].float()
                badv = data["adv"][idx].float()
                bret = data["ret"][idx].float()
                by_aux = data["y_aux"][idx].float()
                bhp_post = data["hp_post"][idx].float() if has_hp_targets else None
                bhp_mask = data["hp_mask"][idx].float() if has_hp_targets else None
                brem_tgt = data["rem_tgt"][idx].bool() if has_rem_tgt else None
                bim_w = data["arch_imit_w"][idx].float() if has_arch_imit else None
            else:
                ba = data["a"][idx].to(device, dtype=torch.long, non_blocking=non_block)
                bold = data["logp"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                badv = data["adv"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                bret = data["ret"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                by_aux = data["y_aux"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                bhp_post = data["hp_post"][idx].to(device, dtype=torch.float32, non_blocking=non_block) if has_hp_targets else None
                bhp_mask = data["hp_mask"][idx].to(device, dtype=torch.float32, non_blocking=non_block) if has_hp_targets else None
                brem_tgt = data["rem_tgt"][idx].to(device, dtype=torch.bool, non_blocking=non_block) if has_rem_tgt else None
                bim_w = data["arch_imit_w"][idx].to(device, dtype=torch.float32, non_blocking=non_block) if has_arch_imit else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out: V7ForwardOut = model(batch, return_v7=True)
                logits_f = out.logits.float()
                v_macro_f = out.v_macro.float()
                w_combat_f = out.w_combat.float()
                aux_f = out.aux_logits.float()
                hp_logit_f = out.hp_logit.float()
                in_c_f = out.in_combat.float()
                is_m_f = (~out.in_combat).float()

                dist = Categorical(logits=logits_f)
                ent_per = dist.entropy()

                g = batch["g_num"]
                is_combat = (g[:, 29] > 0.5).float()
                is_rest_shop = ((g[:, 32] > 0.5) | (g[:, 33] > 0.5)).float()
                is_other_macro = ((g[:, 30] > 0.5) | (g[:, 31] > 0.5) | (g[:, 34] > 0.5) | (g[:, 35] > 0.5)).float()

                _, beh_logp_all = compute_behaviour_probs(logits_f, g, batch["act_types"], batch["act_mask"])
                new_logp = beh_logp_all.gather(1, ba.unsqueeze(-1)).squeeze(-1)
                log_ratio = (new_logp - bold).clamp(-8.0, 8.0)
                ratio = torch.exp(log_ratio)
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

                surr = -torch.min(ratio * badv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv)
                # Balanced decoupled policy loss: give macro head full clean gradient weight!
                c_step_cnt = in_c_f.sum()
                m_step_cnt = is_m_f.sum()
                pi_combat = torch.where(c_step_cnt > 0.5, (surr * in_c_f).sum() / c_step_cnt.clamp(min=1.0), zero_t)
                pi_macro = torch.where(m_step_cnt > 0.5, (surr * is_m_f).sum() / m_step_cnt.clamp(min=1.0), zero_t)
                pi_loss = pi_combat + 1.25 * pi_macro

                # Decoupled Dual Value Losses:
                #   - V_macro(y) trains ONLY on macro steps (clean 30-55 step GAE)
                #   - W_combat(x) trains ONLY on combat steps (bootstrapped to V_macro(post_combat)!)
                v_err_m = huber_none(v_macro_f, bret)
                v_err_c = huber_none(w_combat_f, bret)
                v_loss_m = torch.where(m_step_cnt > 0.5, (v_err_m * is_m_f).sum() / m_step_cnt.clamp(min=1.0), zero_t)
                v_loss_c = torch.where(c_step_cnt > 0.5, (v_err_c * in_c_f).sum() / c_step_cnt.clamp(min=1.0), zero_t)
                v_loss = v_loss_c + v_loss_m

                log_p_all = torch.log_softmax(logits_f, dim=-1)
                mask_f = batch["act_mask"].float()
                n_legal = mask_f.sum(dim=-1).clamp(min=1.0)
                has_choice = (n_legal > 1.5).float()

                c_mask = is_combat * has_choice
                c_cnt = c_mask.sum()
                combat_ent = torch.where(c_cnt > 0.5, (ent_per * c_mask).sum() / c_cnt.clamp(min=1.0), target_ent_t)
                combat_ent_pen = combat_ent_weight * ((combat_ent - combat_target_ent) ** 2)

                m_mask = (is_rest_shop + is_other_macro).clamp(max=1.0) * has_choice
                m_cnt = m_mask.sum()
                macro_ent = torch.where(m_cnt > 0.5, (ent_per * m_mask).sum() / m_cnt.clamp(min=1.0), zero_t)

                # Gentle rest/shop anti-starvation floors (zero bleed into combat thanks to decoupled heads!)
                kl_uni_per = (
                    -(log_p_all.masked_fill(~batch["act_mask"], 0.0).sum(dim=-1) / n_legal)
                    - torch.log(n_legal)
                ).clamp(min=0.0, max=6.0)
                rs_mask = is_rest_shop * has_choice
                rs_cnt = rs_mask.sum()
                uniform_kl_loss = 0.016 * torch.where(
                    rs_cnt > 0.5, (kl_uni_per * rs_mask).sum() / rs_cnt.clamp(min=1.0), zero_t
                )

                probs_all = torch.softmax(logits_f, dim=-1)
                act_v5_b = batch.get("act_v5")

                is_shop = (g[:, 33] > 0.5).float()
                rem_mask = (batch["act_types"] == ACTION_TYPE_TO_IDX["remove_card"]) & batch["act_mask"]
                has_rem = rem_mask.any(dim=-1).float() * is_shop * has_choice
                rem_cnt = has_rem.sum()
                rem_p = (probs_all * rem_mask.float()).sum(dim=-1).clamp(min=1e-6)
                rem_hinge = ((-torch.log(rem_p)) - 2.5).clamp(min=0.0, max=4.0)
                remove_floor_loss = torch.where(rem_cnt > 0.5, (rem_hinge * has_rem).sum() / rem_cnt.clamp(min=1.0), zero_t)

                is_rest = (g[:, 32] > 0.5).float()
                smith_mask = (
                    (batch["act_types"] == ACTION_TYPE_TO_IDX["rest_option"])
                    & (batch["act_feats"][:, :, 1] > 0.5)
                    & batch["act_mask"]
                )
                if act_v5_b is not None:
                    # 5-Tier Campfire Context-Aware Smith Exploration Floor (A0 vs A10):
                    #   1. Pre-Boss campfire (panto-adjusted HP):   A0 >= 0.78 | A10 >= 0.82
                    #   2. Last campfire before a FORCED Elite:     A0 >= 0.75 | A10 >= 0.78
                    #   3. Optional pre-Elite campfire:             A0 >= 0.72 | A10 >= 0.75
                    #   4. Consecutive gauntlet (>=2 fights ahead): A0 >= 0.68 | A10 >= 0.72
                    #   5. Safe normal campfire:                    A0 >= 0.58 | A10 >= 0.62
                    is_pre_boss_rest = act_v5_b[:, :, 2] >= 0.5
                    elite_press = act_v5_b[:, :, 10]
                    consec_f = act_v5_b[:, :, 11]
                    is_a10_b = (g[:, 6] >= 0.5).unsqueeze(-1)

                    thr_norm = torch.where(is_a10_b, 0.62, 0.58)
                    thr_gauntlet = torch.where(is_a10_b, 0.72, 0.68)
                    thr_opt_el = torch.where(is_a10_b, 0.75, 0.72)
                    thr_forced_el = torch.where(is_a10_b, 0.78, 0.75)
                    thr_boss = torch.where(is_a10_b, 0.82, 0.78)

                    smith_thr = thr_norm
                    smith_thr = torch.where(consec_f >= 0.49, torch.maximum(smith_thr, thr_gauntlet), smith_thr)
                    smith_thr = torch.where(elite_press >= 0.40, torch.maximum(smith_thr, thr_opt_el), smith_thr)
                    smith_thr = torch.where(elite_press >= 0.90, torch.maximum(smith_thr, thr_forced_el), smith_thr)
                    smith_thr = torch.where(is_pre_boss_rest, thr_boss, smith_thr)

                    # Heal-overflow / Pantograph / Meat+RedSkull/BloodVial+RedMask combo (outside Act 3 Pre-Boss):
                    # When resting wastes healing (`act_v5[9] >= 0.9`), immediately encourage Smith/non-Heal exploration!
                    heal_waste_ok = act_v5_b[:, :, 9] >= 0.9
                    hp_ok_smith = (act_v5_b[:, :, 3] >= smith_thr) | heal_waste_ok
                    smith_mask = smith_mask & hp_ok_smith & (act_v5_b[:, :, 1] > 0.01)
                has_smith_hi = smith_mask.any(dim=-1).float() * is_rest * has_choice
                smith_cnt = has_smith_hi.sum()
                smith_p = (probs_all * smith_mask.float()).sum(dim=-1).clamp(min=1e-6)
                smith_hinge = ((-torch.log(smith_p)) - 1.65).clamp(min=0.0, max=4.0)
                smith_floor_loss = torch.where(smith_cnt > 0.5, (smith_hinge * has_smith_hi).sum() / smith_cnt.clamp(min=1.0), zero_t)

                if rem_teach_coef > 0.0 and brem_tgt is not None:
                    tgt_m = brem_tgt & batch["act_mask"]
                    valid_rem = tgt_m.any(dim=-1).float() * has_choice
                    rem_t_cnt = valid_rem.sum()
                    tgt_p = (probs_all * tgt_m.float()).sum(dim=-1).clamp(min=1e-6)
                    rem_teach_loss = torch.where(
                        rem_t_cnt > 0.5, ((-torch.log(tgt_p)) * valid_rem).sum() / rem_t_cnt.clamp(min=1.0), zero_t
                    )
                else:
                    rem_teach_loss = zero_t

                # Aux Win/Act/Progress anchored strictly to macro_critic
                w_aux = 1.0 + 1.5 * by_aux[:, 2] + 5.0 * by_aux[:, 0]
                aux_per = (
                    1.5 * bce_none(aux_f[:, 0], by_aux[:, 0])
                    + bce_none(aux_f[:, 1:4], by_aux[:, 1:4]).mean(dim=-1)
                    + 0.8 * mse_none(torch.sigmoid(aux_f[:, 4]), by_aux[:, 4])
                ) * w_aux
                m_aux_w = (w_aux * is_m_f).sum()
                aux_loss = torch.where(m_step_cnt > 0.5, (aux_per * is_m_f).sum() / m_aux_w.clamp(min=1.0), zero_t)

                # Post-combat HP fraction anchored strictly to combat_critic
                if bhp_post is not None and bhp_mask is not None:
                    hp_m = bhp_mask * in_c_f
                    hp_cnt = hp_m.sum()
                    hp_loss = torch.where(
                        hp_cnt > 0.5, (mse_none(torch.sigmoid(hp_logit_f), bhp_post) * hp_m).sum() / hp_cnt.clamp(min=1.0), zero_t
                    )
                else:
                    hp_loss = zero_t

                # Mask-safe float32 KL penalty to frozen ref_logits (0% NaN risk!)
                if ref_logits_all is not None:
                    ref_f = ref_logits_all[idx].float()
                    ref_p = torch.softmax(ref_f, dim=-1)
                    kl_terms = torch.where(
                        batch["act_mask"],
                        ref_p * (torch.log_softmax(ref_f, dim=-1) - log_p_all),
                        torch.zeros_like(ref_p),
                    )
                    kl_pen = kl_terms.sum(dim=-1).mean()
                else:
                    kl_pen = zero_t

                sil_loss = zero_t
                if use_sil and sil_buf is not None:
                    if sil_gpu is not None:
                        s_idx = torch.randint(0, sil_buf.size, (sil_bs,), device=device)
                        s_batch = _slice_obs_v7(sil_gpu, s_idx, device, True)
                        s_a = sil_gpu["a"][s_idx].long()
                        s_ret = sil_gpu["ret"][s_idx].float()
                    else:
                        s_idx_np = np.random.randint(0, sil_buf.size, size=sil_bs)
                        s_idx = torch.from_numpy(s_idx_np)
                        s_batch = {k: torch.from_numpy(sil_buf.data[k][s_idx_np]).to(device, dtype=torch.float32) for k in FLOAT_KEYS}
                        for k in LONG_KEYS:
                            s_batch[k] = torch.from_numpy(sil_buf.data[k][s_idx_np]).to(device, dtype=torch.long)
                        s_batch["act_mask"] = torch.from_numpy(sil_buf.data["act_mask"][s_idx_np]).to(device, dtype=torch.bool)
                        s_a = torch.from_numpy(sil_buf.data["a"][s_idx_np]).to(device, dtype=torch.long)
                        s_ret = torch.from_numpy(sil_buf.data["ret"][s_idx_np]).to(device, dtype=torch.float32)

                    s_logits, s_val, _ = model(s_batch)
                    s_logits_f = s_logits.float()
                    s_val_f = s_val.float()
                    s_adv = (s_ret - s_val_f.detach()).clamp(min=0.0, max=3.0)
                    s_logp = Categorical(logits=s_logits_f).log_prob(s_a).clamp(min=-4.0)
                    sil_pi = -(s_logp * s_adv).mean()
                    sil_v = 0.5 * ((s_ret - s_val_f).clamp(min=0.0, max=4.0) ** 2).mean()
                    if sil_ref_logits_all is not None:
                        s_ref_f = sil_ref_logits_all[s_idx].float()
                        s_ref_p = torch.softmax(s_ref_f, dim=-1)
                        s_kl_terms = torch.where(
                            s_batch["act_mask"],
                            s_ref_p * (torch.log_softmax(s_ref_f, dim=-1) - torch.log_softmax(s_logits_f, dim=-1)),
                            torch.zeros_like(s_ref_p),
                        )
                        sil_kl = s_kl_terms.sum(dim=-1).mean()
                    else:
                        sil_kl = zero_t
                    sil_loss = sil_pi + 0.25 * sil_v + 0.5 * sil_kl

                if has_arch_imit and bim_w is not None:
                    im_eff = bim_w * is_m_f * has_choice
                    im_w_sum = im_eff.sum()
                    nll_a = (-log_p_all.gather(1, ba.unsqueeze(-1)).squeeze(-1)).clamp(max=6.0)
                    arch_imit_loss = torch.where(im_w_sum > 0.5, (nll_a * im_eff).sum() / im_w_sum.clamp(min=1.0), zero_t)
                else:
                    arch_imit_loss = zero_t

                loss = (
                    pi_loss
                    + 0.5 * v_loss
                    + 0.35 * aux_loss
                    + 0.15 * hp_loss
                    + combat_ent_pen
                    - ent_coef * macro_ent
                    + uniform_kl_loss
                    + 0.008 * remove_floor_loss
                    + 0.007 * smith_floor_loss
                    + rem_teach_coef * rem_teach_loss
                    + arch_imit_coef * arch_imit_loss
                    + kl_coef * kl_pen
                    + sil_weight * sil_loss
                )

            opt.zero_grad(set_to_none=True)
            if muon_opt is not None:
                for _n, mp, _k in muon_opt.items:
                    mp.grad = None
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            ok = torch.isfinite(grad_norm)
            if muon_opt is not None:
                muon_opt.step(ok)
            if bool(ok.item()):
                opt.step()
                if ema_params:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, src_params, 1.0 - ema_decay)
            else:
                opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                acc[0] += pi_combat.detach()
                acc[1] += pi_macro.detach()
                acc[2] += v_loss_c.detach()
                acc[3] += v_loss_m.detach()
                acc[4] += aux_loss.detach()
                acc[5] += hp_loss.detach()
                acc[6] += combat_ent.detach()
                acc[7] += macro_ent.detach()
                acc[8] += kl_pen.detach()
                acc[9] += approx_kl.detach()
                acc[10] += sil_loss.detach()
                acc[11] += rem_teach_loss.detach()
                acc[12] += arch_imit_loss.detach()
            nb += 1

            if nb >= 12 and (nb % 8 == 0) and (float(acc[9].item()) / nb) > 1.5 * target_kl:
                kl_stopped = True
                break

        ep_done = ep + 1
        last_vals = (acc / max(1, nb)).cpu().tolist()
        if kl_stopped or last_vals[9] > 1.2 * target_kl:
            kl_stopped = True
            break

    model.eval()
    return {
        "steps": n,
        "epochs_done": ep_done,
        "kl_stopped": kl_stopped,
        "pi_c": round(last_vals[0], 4),
        "pi_m": round(last_vals[1], 4),
        "v_c": round(last_vals[2], 4),
        "v_m": round(last_vals[3], 4),
        "aux_loss": round(last_vals[4], 4),
        "hp_loss": round(last_vals[5], 4),
        "combat_ent": round(last_vals[6], 4),
        "macro_ent": round(last_vals[7], 4),
        "approx_kl": round(last_vals[9], 4),
        "sil_loss": round(last_vals[10], 4),
        "arch_imit": round(last_vals[12], 4),
        "sil_size": sil_buf.size if sil_buf is not None else 0,
        "lr": round(lr, 7),
        "gpu_s": round(time.perf_counter() - t0, 2),
    }


def score_eval_metrics(
    sa0: dict[str, Any],
    sa10: dict[str, Any],
    a10_mix: float = 0.25,
    is_pure_a10: bool = False,
) -> tuple[float, float, float]:
    """Compute `(total_score, a0_score, a10_score)` for gating.

    - Pure A10 (`stage == 'a10'` or `a10_mix >= 0.99`): 100% gated on `a10_score`.
    - Mixed (`0 < a10_mix < 0.99`): `a0_score + 0.60 * a10_score` (balanced A0+A10).
    - Pure A0 (`a10_mix <= 0`): 100% gated on `a0_score`.
    """
    a0_sc = (
        sa0["win_rate_pct"] * 100.0 + sa0["act3_pct"] * 8.0 + sa0["act2_pct"] * 1.5 + sa0["avg_floor"] * 2.0
        if sa0 and int(sa0.get("runs", 0)) > 0
        else 0.0
    )
    a10_sc = (
        sa10["win_rate_pct"] * 120.0 + sa10["act3_pct"] * 15.0 + sa10["act2_pct"] * 3.0 + sa10["avg_floor"] * 2.0
        if sa10 and int(sa10.get("runs", 0)) > 0
        else 0.0
    )
    if is_pure_a10:
        return a10_sc, a0_sc, a10_sc
    total = a0_sc + (0.60 * a10_sc if a10_mix > 0.0 else 0.0)
    return total, a0_sc, a10_sc


def average_v7_checkpoints(
    ckpt_paths: list[Path],
    device: Any,
    use_ema_if_present: bool = False,
) -> tuple[Sts2UnifiedEntityAgentV7, EntityVocab, dict[str, Any]]:
    """Uniformly average a list of Brain v7/v8 checkpoints (Model Soup) in FP64 with 0-NaN verification."""
    if not ckpt_paths:
        raise ValueError("average_v7_checkpoints requires at least one checkpoint path")

    base_model, vocab, base_payload = load_v7_checkpoint(ckpt_paths[0], torch.device("cpu"))
    base_cfg = base_payload["config"]
    acc: dict[str, Any] = {}
    ref_sd = base_model.state_dict()
    if use_ema_if_present and "ema_state_dict" in base_payload:
        ref_sd = base_payload["ema_state_dict"]

    for k, v in ref_sd.items():
        acc[k] = v.detach().to(dtype=torch.float64) if v.is_floating_point() else v.detach().clone()

    for p in ckpt_paths[1:]:
        m_i, _, pl_i = load_v7_checkpoint(p, torch.device("cpu"))
        cfg_i = pl_i["config"]
        for ck in ("d_model", "n_heads", "n_layers", "ff_dim", "vocab_sizes"):
            if cfg_i.get(ck) != base_cfg.get(ck):
                raise ValueError(f"Model Soup config mismatch on '{ck}' between {ckpt_paths[0].name} and {p.name}")
        sd_i = pl_i["ema_state_dict"] if (use_ema_if_present and "ema_state_dict" in pl_i) else m_i.state_dict()
        for k, v in sd_i.items():
            if v.is_floating_point():
                acc[k] += v.detach().to(dtype=torch.float64)

    n = float(len(ckpt_paths))
    merged_sd: dict[str, Any] = {}
    nan_count = 0
    for k, v in ref_sd.items():
        if v.is_floating_point():
            t = (acc[k] / n).to(dtype=v.dtype)
            nan_count += int((~torch.isfinite(t)).sum().item())
            merged_sd[k] = t
        else:
            merged_sd[k] = acc[k]
    if nan_count > 0:
        raise RuntimeError(f"Model Soup produced {nan_count} non-finite weights!")

    base_model.load_state_dict(merged_sd)
    base_model = base_model.to(device).eval()
    return base_model, vocab, {"soup_sources": [p.name for p in ckpt_paths], "n_sources": len(ckpt_paths)}


def run_v7_training(
    meta_path: Path,
    out_dir: Path,
    fdr_dir: Path,
    dll_path: Path | None = None,
    stage: str = "a0",
    teacher_ckpt: str = "runs/ckpts_v6_03_a0/v6_03_best.pt",
    init_v7_ckpt: str | None = None,
    character: str = "Ironclad",
    iters: int = 48,
    games_per_iter: int = 400,
    distill_games: int = 450,
    distill_epochs: int = 12,
    eval_every: int = 4,
    eval_games: int = 150,
    eval_a10_games: int | None = None,
    num_workers: int = 6,
    envs_per_worker: int = 3,
    batch_size: int = 512,
    a10_mix: float = 0.25,
    fdr_ratio: float = 0.25,
    combat_target_ent: float = 0.34,
    combat_ent_weight: float = 0.025,
    ppo_epochs: int = 2,
    ema_decay: float = 0.996,
    optimizer_type: str = "muon",
    soup_top_k: int = 5,
    run_tag: str = "v7_00",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    device_req: str = "auto",
) -> dict[str, Any]:
    """Full resumable Brain v7/v8 trainer: Distillation or warm-start + Decoupled PPO + Dual Champion + Model Soup."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fdr_dir.mkdir(parents=True, exist_ok=True)
    soup_dir = out_dir / "soup_pool"
    soup_dir.mkdir(parents=True, exist_ok=True)
    device, use_bf16 = detect_device(device_req)

    is_pure_a10 = a10_mix >= 0.99
    gate_a10 = (stage.lower() == "a10") or is_pure_a10
    n_eval_a10 = int(eval_a10_games) if eval_a10_games is not None else (200 if gate_a10 else min(100, eval_games))

    meta = GameMetadata(meta_path)
    vocab = EntityVocab.from_metadata(meta)

    if hf_repo:
        sync_pull_run_state(hf_repo, run_tag, stage, out_dir, fdr_dir=fdr_dir, token=hf_token)

    state_p = out_dir / f"{run_tag}_state.json"
    latest_ckpt = out_dir / f"{run_tag}_latest.pt"
    best_ckpt = out_dir / f"{run_tag}_best.pt"
    best_a10_ckpt = out_dir / f"{run_tag}_best_a10.pt"
    soup_ckpt = out_dir / f"{run_tag}_soup.pt"
    hist_p = out_dir / f"sprint_{run_tag}_history.jsonl"
    sil_buf = EliteSilBuffer(out_dir / f"{run_tag}_sil_buffer.npz", max_steps=28000)

    def _make_gpu_fn(net: Any, deterministic: bool):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = net(batch)
                logits_f = logits.float()
                if deterministic:
                    aids_t = logits_f.argmax(dim=-1)
                    logps_t = Categorical(logits=logits_f).log_prob(aids_t)
                else:
                    beh_p, beh_logp = compute_behaviour_probs(
                        logits_f, batch["g_num"], batch["act_types"], batch["act_mask"]
                    )
                    aids_t = Categorical(probs=beh_p).sample()
                    logps_t = beh_logp.gather(1, aids_t.unsqueeze(-1)).squeeze(-1)
                packed_out = torch.stack([aids_t.float(), logps_t, vals.float()], dim=0).cpu().tolist()
            return [int(x) for x in packed_out[0]], packed_out[1], packed_out[2]
        return _fn

    def _eval_score(sa0: dict[str, Any], sa10: dict[str, Any]) -> tuple[float, float, float]:
        return score_eval_metrics(sa0, sa10, a10_mix=a10_mix, is_pure_a10=gate_a10)

    def _load_fdr_saves(limit: int = 160) -> list[str]:
        out: list[str] = []
        for f in sorted(fdr_dir.glob("*.json"))[:limit]:
            try:
                out.append(f.read_text(encoding="utf-8"))
            except Exception:
                pass
        return out

    def _store_fdr_saves(saves: list[str], offset: int) -> None:
        for i, sv in enumerate(saves[:80]):
            slot = (offset + i) % 320
            (fdr_dir / f"fdr_{slot:04d}.json").write_text(sv, encoding="utf-8")

    eval_jobs = (
        [(f"heldout_a0_{i + 1:04d}", 0) for i in range(max(0, eval_games))]
        + [(f"heldout_a10_{i + 1:04d}", 10) for i in range(max(0, n_eval_a10))]
    )

    start_iter = 1
    best_score = -1e9
    best_a10_score = -1e9
    cur_lr = 1.8e-5
    fdr_enabled = True
    soup_entries: list[dict[str, Any]] = []

    def _update_soup_pool(it_num: int, sc_val: float, a10_val: float, sa0_d: dict[str, Any], sa10_d: dict[str, Any], ema_net: Sts2UnifiedEntityAgentV7) -> None:
        nonlocal soup_entries
        if soup_top_k <= 1 or it_num < 1:
            return
        # Remove any stale entry for the same iter
        soup_entries = [e for e in soup_entries if int(e.get("iter", -1)) != it_num and (soup_dir / str(e.get("file", ""))).exists()]
        if len(soup_entries) < soup_top_k or sc_val > min(float(e["score"]) for e in soup_entries):
            fname = f"{run_tag}_ema_it{it_num:02d}.pt"
            save_v7_checkpoint(
                soup_dir / fname,
                ema_net,
                vocab,
                extra={"iter": it_num, "score": sc_val, "a10_score": a10_val, "a0": sa0_d, "a10": sa10_d},
            )
            soup_entries.append({"iter": it_num, "score": round(sc_val, 3), "a10_score": round(a10_val, 3), "file": fname})
            soup_entries.sort(key=lambda e: float(e["score"]), reverse=True)
            for dropped in soup_entries[soup_top_k:]:
                dp = soup_dir / str(dropped["file"])
                if dp.exists():
                    try:
                        dp.unlink()
                    except Exception:
                        pass
            soup_entries = soup_entries[:soup_top_k]

    if state_p.exists() and latest_ckpt.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        start_iter = int(st.get("last_iter", 0)) + 1
        best_score = float(st.get("best_score", -1e9))
        best_a10_score = float(st.get("best_a10_score", -1e9))
        cur_lr = float(st.get("cur_lr", 1.8e-5))
        fdr_enabled = bool(st.get("fdr_enabled", True))
        soup_entries = [e for e in (st.get("soup_entries") or []) if (soup_dir / str(e.get("file", ""))).exists()]
        model, vocab, payload = load_v7_checkpoint(latest_ckpt, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in payload:
            ema_model.load_state_dict(payload["ema_state_dict"])
            ema_model.eval()
        print(
            f"[V7 AUTO-RESUME] Resumed {run_tag}_{stage} from iter {start_iter - 1} "
            f"(params={model.param_count():,}, best={best_score:.2f}, best_a10={best_a10_score:.2f}, "
            f"soup_pool={len(soup_entries)}, lr={cur_lr:.6f})",
            flush=True,
        )
    elif init_v7_ckpt:
        # Direct v7/v8 -> v8 Zero-Shock Warm-Start (e.g. v8_00_best.pt -> v8_01 Pure A10 Specialist!)
        init_p = Path(init_v7_ckpt)
        if not init_p.exists() and hf_repo:
            init_p = sync_pull_init_ckpt(hf_repo, init_v7_ckpt, out_dir / "v7_init.pt", token=hf_token)
        if not init_p.exists():
            raise FileNotFoundError(f"v7 init checkpoint not found: {init_v7_ckpt}")

        model, vocab, init_payload = load_v7_checkpoint(init_p, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in init_payload:
            ema_model.load_state_dict(init_payload["ema_state_dict"])
            ema_model.eval()
        print(
            f"[V7 WARM-START] Loaded {init_p.name} ({model.param_count():,} params, "
            f"src_best={init_payload.get('best_score')}, pure_a10={is_pure_a10}) -> running Iter-0 held-out baseline...",
            flush=True,
        )
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev0 = epool.run_batch(
                eval_jobs,
                _make_gpu_fn(ema_model, deterministic=True),
                record_transitions=False,
                mode="eval",
                character=character,
                seed_rng=99900,
            )
        sums0 = ev0["summaries"]
        sa0_0 = summarize_runs([s for s in sums0 if s["ascension"] == 0], f"{run_tag.upper()} INIT0 HELD-OUT A0 (Strict No-SL)")
        sa10_0 = summarize_runs([s for s in sums0 if s["ascension"] == 10], f"{run_tag.upper()} INIT0 HELD-OUT A10 (Strict No-SL)")
        best_score, _, best_a10_score = _eval_score(sa0_0, sa10_0)
        print(f"[V7 WARM-START DONE] Init Iter-0 Score={best_score:.2f} | A10_Score={best_a10_score:.2f}", flush=True)

        extra0 = {
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            "iter": 0,
            "best_score": best_score,
            "best_a10_score": best_a10_score,
            "score": best_score,
            "a10_score": best_a10_score,
            "a0": sa0_0,
            "a10": sa10_0,
            "init_from": str(init_v7_ckpt),
        }
        save_v7_checkpoint(latest_ckpt, model, vocab, extra=extra0)
        best_extra0 = {"iter": 0, "best_score": best_score, "best_a10_score": best_a10_score, "score": best_score, "a10_score": best_a10_score, "a0": sa0_0, "a10": sa10_0}
        save_v7_checkpoint(best_ckpt, ema_model, vocab, extra=best_extra0)
        if n_eval_a10 > 0:
            save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra=best_extra0)
        state_p.write_text(
            json.dumps(
                {
                    "last_iter": 0,
                    "best_score": round(best_score, 3),
                    "best_a10_score": round(best_a10_score, 3),
                    "cur_lr": 1.4e-5,
                    "fdr_enabled": True,
                    "stage": stage,
                    "soup_entries": soup_entries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"iter": 0, "score": round(best_score, 3), "a10_score": round(best_a10_score, 3), "status": "v7_warm_start", "a0": sa0_0, "a10": sa10_0}) + "\n")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, fdr_dir=fdr_dir, include_fdr=True, token=hf_token)
    else:
        # Phase 0: Zero-Shock v6 -> v7 Distillation Warm-Start!
        t_path = Path(teacher_ckpt)
        if not t_path.exists() and hf_repo:
            t_path = sync_pull_init_ckpt(hf_repo, teacher_ckpt, out_dir / "v6_teacher.pt", token=hf_token)
        if not t_path.exists():
            raise FileNotFoundError(f"v6 teacher checkpoint not found: {teacher_ckpt}")

        t_payload = torch.load(t_path, map_location=device, weights_only=True)
        t_cfg = t_payload["config"]
        if "vocab" in t_payload:
            vocab = EntityVocab.from_dict(t_payload["vocab"])
        teacher = Sts2UnifiedEntityAgent(
            vocab_sizes=t_cfg["vocab_sizes"],
            d_model=int(t_cfg.get("d_model", 192)),
            n_heads=int(t_cfg.get("n_heads", 6)),
            n_layers=int(t_cfg.get("n_layers", 4)),
            ff_dim=int(t_cfg.get("ff_dim", 512)),
        ).to(device)
        load_v4_state_dict_compat(teacher, t_payload["state_dict"])
        teacher.eval()

        model = Sts2UnifiedEntityAgentV7(
            vocab_sizes=vocab.sizes(),
            d_model=256,
            n_heads=8,
            n_layers=6,
            ff_dim=1024,
        ).to(device)
        print(
            f"[V7 PHASE-0] Collecting {distill_games} teacher rollouts from {t_path.name} "
            f"to distill into Sts2UnifiedEntityAgentV7 ({model.param_count():,} params)...",
            flush=True,
        )

        n_a10_d = distill_games if is_pure_a10 else int(distill_games * a10_mix)
        d_jobs = (
            [(f"v7d_a0_{i:04d}", 0, 0) for i in range(distill_games - n_a10_d)]
            + [(f"v7d_a10_{i:04d}", 10, 0) for i in range(n_a10_d)]
        )
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=True) as pool:
            res_d = pool.run_batch(
                d_jobs,
                _make_gpu_fn(teacher, deterministic=False),
                record_transitions=True,
                mode="v7_ppo",
                character=character,
                seed_rng=7001,
            )
        _store_fdr_saves(res_d.get("new_failure_saves") or [], offset=0)
        sil_buf.ingest(res_d["packed_transitions"])
        sil_buf.save()

        d_stats = distill_v6_to_v7_from_buffer(
            student=model,
            teacher=teacher,
            packed_tr=res_d["packed_transitions"],
            device=device,
            use_bf16=use_bf16,
            epochs=distill_epochs,
            batch_size=batch_size,
            lr=4e-4,
        )
        del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ema_model = copy.deepcopy(model).eval()

        # Run Iter 0 held-out parity benchmark right after distillation!
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev0 = epool.run_batch(
                eval_jobs,
                _make_gpu_fn(ema_model, deterministic=True),
                record_transitions=False,
                mode="eval",
                character=character,
                seed_rng=99900,
            )
        sums0 = ev0["summaries"]
        sa0_0 = summarize_runs([s for s in sums0 if s["ascension"] == 0], f"{run_tag.upper()} DISTILL0 HELD-OUT A0 (Strict No-SL)")
        sa10_0 = summarize_runs([s for s in sums0 if s["ascension"] == 10], f"{run_tag.upper()} DISTILL0 HELD-OUT A10 (Strict No-SL)")
        best_score, _, best_a10_score = _eval_score(sa0_0, sa10_0)
        print(f"[V7 PHASE-0 DONE] Distilled Iter-0 Score={best_score:.2f} | A10_Score={best_a10_score:.2f} | stats={d_stats}", flush=True)

        extra0 = {
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            "iter": 0,
            "best_score": best_score,
            "best_a10_score": best_a10_score,
            "distill_stats": d_stats,
        }
        save_v7_checkpoint(latest_ckpt, model, vocab, extra=extra0)
        save_v7_checkpoint(best_ckpt, ema_model, vocab, extra={"iter": 0, "best_score": best_score, "best_a10_score": best_a10_score, "a0": sa0_0, "a10": sa10_0})
        if n_eval_a10 > 0:
            save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra={"iter": 0, "best_score": best_score, "best_a10_score": best_a10_score, "a0": sa0_0, "a10": sa10_0})
        state_p.write_text(
            json.dumps(
                {
                    "last_iter": 0,
                    "best_score": round(best_score, 3),
                    "best_a10_score": round(best_a10_score, 3),
                    "cur_lr": cur_lr,
                    "fdr_enabled": True,
                    "stage": stage,
                    "soup_entries": soup_entries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"iter": 0, "score": round(best_score, 3), "a10_score": round(best_a10_score, 3), "status": "distill_init", "a0": sa0_0, "a10": sa10_0, "distill": d_stats}) + "\n")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, fdr_dir=fdr_dir, include_fdr=True, token=hf_token)

    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)

    # Phase 2: Decoupled Full-Run Joint PPO Loop (with Ascension-Matched Deep-Boss FDR / Combat Arena)
    train_pool = MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=True)
    train_pool.__enter__()
    try:
        for it in range(start_iter, iters + 1):
            # Smooth LR schedule across 48 iters (gentler when polishing from an already-strong v7/v8 checkpoint)
            if init_v7_ckpt:
                if it <= 16:
                    cur_lr = 1.4e-5
                elif it <= 32:
                    cur_lr = 1.1e-5
                else:
                    cur_lr = 8.5e-6
            else:
                if it <= 16:
                    cur_lr = 1.8e-5
                elif it <= 32:
                    cur_lr = 1.5e-5
                else:
                    cur_lr = 1.2e-5

            print(
                f"\n================ V7-DECOUPLED ({run_tag}/{stage.upper()}) ITER {it}/{iters} "
                f"(lr={cur_lr:.6f}, a10_mix={a10_mix:.2f}, pure_a10={is_pure_a10}, fdr_ratio={fdr_ratio:.2f}, c_ent_tgt={combat_target_ent:.2f}) ================",
                flush=True,
            )

            rng = random.Random(77000 + it * 997)
            fdr_saves = _load_fdr_saves(limit=240) if fdr_enabled else []
            eff_fdr_ratio = float(fdr_ratio) if fdr_saves else 0.0
            n_fdr_tot = int(round(games_per_iter * eff_fdr_ratio))
            n_full_tot = max(2, games_per_iter - n_fdr_tot)

            n_a10_full = n_full_tot if is_pure_a10 else int(n_full_tot * a10_mix)
            n_a0_full = n_full_tot - n_a10_full
            n_a10_fdr = n_fdr_tot if is_pure_a10 else int(n_fdr_tot * max(a10_mix, 0.35))
            n_a0_fdr = n_fdr_tot - n_a10_fdr

            jobs: list[tuple[str, int, int]] = []
            gid = 1
            for k in range(n_a0_full // 2):
                sd = f"{run_tag}_i{it}_a0_{k:04d}_{rng.randint(1000, 9999)}"
                jobs.append((sd, 0, gid))
                jobs.append((sd, 0, gid))
                gid += 1
            for k in range(n_a10_full // 2):
                sd = f"{run_tag}_i{it}_a10_{k:04d}_{rng.randint(1000, 9999)}"
                jobs.append((sd, 10, gid))
                jobs.append((sd, 10, gid))
                gid += 1
            # Dedicated Deep-Boss FDR / Combat Arena slots (pair_gid=0 so ascension-matched FDR saves actually fire!)
            for k in range(n_a0_fdr):
                jobs.append((f"{run_tag}_i{it}_fdr0_{k:04d}_{rng.randint(1000, 9999)}", 0, 0))
            for k in range(n_a10_fdr):
                jobs.append((f"{run_tag}_i{it}_fdr10_{k:04d}_{rng.randint(1000, 9999)}", 10, 0))

            roll = train_pool.run_batch(
                jobs,
                _make_gpu_fn(model, deterministic=False),
                record_transitions=True,
                mode="v7_ppo",
                character=character,
                failure_saves=fdr_saves,
                fdr_prob=0.90 if fdr_saves else 0.0,
                seed_rng=55000 + it * 17,
            )
            _store_fdr_saves(roll.get("new_failure_saves") or [], offset=it * 24)
            sil_buf.ingest(roll["packed_transitions"])

            rem_t_coef = (0.015 if init_v7_ckpt else 0.03) * max(0.0, 1.0 - (it - 1) / 12.0) if it <= 12 else 0.0
            ppo_stats = v7_gpu_ppo_update(
                model=model,
                packed_tr=roll["packed_transitions"],
                device=device,
                use_bf16=use_bf16,
                lr=cur_lr,
                epochs=ppo_epochs,
                batch_size=batch_size,
                combat_target_ent=combat_target_ent,
                combat_ent_weight=combat_ent_weight,
                ema_model=ema_model,
                ema_decay=ema_decay,
                sil_buf=sil_buf,
                sil_weight=0.10,
                rem_teach_coef=rem_t_coef,
                optimizer_type=optimizer_type,
            )
            print(f"[CUDA V7 PPO Iter {it}] {json.dumps(ppo_stats)}", flush=True)

            is_eval_iter = (it % eval_every == 0) or (it == iters)
            if is_eval_iter:
                train_pool.__exit__(None, None, None)
                t_ev = time.perf_counter()
                with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
                    ev = epool.run_batch(
                        eval_jobs,
                        _make_gpu_fn(ema_model, deterministic=True),
                        record_transitions=False,
                        mode="eval",
                        character=character,
                        seed_rng=99900 + it,
                    )
                print(f"[V7 PPO{it} EMA Eval] {len(eval_jobs)} held-out runs in {time.perf_counter() - t_ev:.1f}s", flush=True)
                sums = ev["summaries"]
                sa0 = summarize_runs([s for s in sums if s["ascension"] == 0], f"{run_tag.upper()} PPO{it} HELD-OUT A0 (Strict No-SL)")
                sa10 = summarize_runs([s for s in sums if s["ascension"] == 10], f"{run_tag.upper()} PPO{it} HELD-OUT A10 (Strict No-SL)")
                sc, _, a10_sc = _eval_score(sa0, sa10)
                status = "kept"
                if sc > best_score:
                    best_score = sc
                    status = "new_best"
                    save_v7_checkpoint(
                        best_ckpt,
                        ema_model,
                        vocab,
                        extra={"iter": it, "best_score": best_score, "best_a10_score": max(best_a10_score, a10_sc), "score": sc, "a10_score": a10_sc, "a0": sa0, "a10": sa10},
                    )
                a10_status = "kept"
                if n_eval_a10 > 0 and a10_sc > best_a10_score:
                    best_a10_score = a10_sc
                    a10_status = "new_best_a10"
                    save_v7_checkpoint(
                        best_a10_ckpt,
                        ema_model,
                        vocab,
                        extra={"iter": it, "best_score": best_score, "best_a10_score": best_a10_score, "score": sc, "a10_score": a10_sc, "a0": sa0, "a10": sa10},
                    )
                _update_soup_pool(it, sc, a10_sc, sa0, sa10, ema_model)
                print(
                    f"[V7 Gating Iter {it}] score={sc:.2f} (best={best_score:.2f} -> {status}) | "
                    f"a10_score={a10_sc:.2f} (best_a10={best_a10_score:.2f} -> {a10_status}) | soup_pool={len(soup_entries)}",
                    flush=True,
                )

                with hist_p.open("a", encoding="utf-8") as hf:
                    hf.write(
                        json.dumps(
                            {
                                "iter": it,
                                "score": round(sc, 3),
                                "a10_score": round(a10_sc, 3),
                                "status": status,
                                "a10_status": a10_status,
                                "a0": sa0,
                                "a10": sa10,
                                "ppo": ppo_stats,
                            }
                        )
                        + "\n"
                    )
                if it < iters:
                    train_pool = MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=True)
                    train_pool.__enter__()

            if (it % 2 == 0) or is_eval_iter:
                sil_buf.save()
                save_v7_checkpoint(
                    latest_ckpt,
                    model,
                    vocab,
                    extra={
                        "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
                        "iter": it,
                        "best_score": best_score,
                        "best_a10_score": best_a10_score,
                    },
                )
                state_p.write_text(
                    json.dumps(
                        {
                            "last_iter": it,
                            "best_score": round(best_score, 3),
                            "best_a10_score": round(best_a10_score, 3),
                            "cur_lr": cur_lr,
                            "fdr_enabled": fdr_enabled,
                            "stage": stage,
                            "soup_entries": soup_entries,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                if hf_repo:
                    sync_push_run_state(hf_repo, run_tag, stage, out_dir, fdr_dir=fdr_dir, include_fdr=is_eval_iter, token=hf_token)
    finally:
        try:
            train_pool.__exit__(None, None, None)
        except Exception:
            pass

    # Phase 3: Automatic End-of-Run Model Soup (Uniform Top-3 / Top-5 EMA Checkpoint Averaging)
    soup_result: dict[str, Any] | None = None
    valid_soup = [e for e in sorted(soup_entries, key=lambda x: float(x["score"]), reverse=True) if (soup_dir / str(e["file"])).exists()]
    if len(valid_soup) >= 2 and eval_jobs:
        cand_ks = [min(3, len(valid_soup))]
        if len(valid_soup) >= 4:
            cand_ks.append(min(soup_top_k, len(valid_soup)))
        best_soup_bundle: tuple[float, float, Sts2UnifiedEntityAgentV7, dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
        print(f"\n================ MODEL SOUP ({run_tag}/{stage.upper()}) candidates={cand_ks} from {len(valid_soup)} top EMA ckpts ================", flush=True)
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as spool:
            for k_soup in cand_ks:
                paths_k = [soup_dir / str(e["file"]) for e in valid_soup[:k_soup]]
                soup_net, _, smeta = average_v7_checkpoints(paths_k, device)
                t_sp = time.perf_counter()
                ev_s = spool.run_batch(
                    eval_jobs,
                    _make_gpu_fn(soup_net, deterministic=True),
                    record_transitions=False,
                    mode="eval",
                    character=character,
                    seed_rng=99999,
                )
                sums_s = ev_s["summaries"]
                sa0_s = summarize_runs([s for s in sums_s if s["ascension"] == 0], f"{run_tag.upper()} SOUP-TOP{k_soup} HELD-OUT A0 (Strict No-SL)")
                sa10_s = summarize_runs([s for s in sums_s if s["ascension"] == 10], f"{run_tag.upper()} SOUP-TOP{k_soup} HELD-OUT A10 (Strict No-SL)")
                sc_s, _, a10_s = _eval_score(sa0_s, sa10_s)
                print(
                    f"[MODEL SOUP top-{k_soup}] score={sc_s:.2f} | a10_score={a10_s:.2f} | "
                    f"sources={smeta['soup_sources']} | {time.perf_counter() - t_sp:.1f}s",
                    flush=True,
                )
                if best_soup_bundle is None or sc_s > best_soup_bundle[0]:
                    best_soup_bundle = (sc_s, a10_s, soup_net, sa0_s, sa10_s, smeta)

        if best_soup_bundle is not None:
            sc_s, a10_s, soup_net, sa0_s, sa10_s, smeta = best_soup_bundle
            soup_extra = {
                "iter": iters,
                "score": sc_s,
                "a10_score": a10_s,
                "best_score": max(best_score, sc_s),
                "best_a10_score": max(best_a10_score, a10_s),
                "a0": sa0_s,
                "a10": sa10_s,
                **smeta,
            }
            save_v7_checkpoint(soup_ckpt, soup_net, vocab, extra=soup_extra)
            soup_status = "soup_kept"
            if sc_s > best_score:
                best_score = sc_s
                soup_status = "soup_new_best"
                save_v7_checkpoint(best_ckpt, soup_net, vocab, extra=soup_extra)
            soup_a10_status = "soup_kept"
            if n_eval_a10 > 0 and a10_s > best_a10_score:
                best_a10_score = a10_s
                soup_a10_status = "soup_new_best_a10"
                save_v7_checkpoint(best_a10_ckpt, soup_net, vocab, extra=soup_extra)
            soup_result = {
                "score": round(sc_s, 3),
                "a10_score": round(a10_s, 3),
                "status": soup_status,
                "a10_status": soup_a10_status,
                **smeta,
            }
            print(f"[MODEL SOUP FINAL] {json.dumps(soup_result)}", flush=True)
            with hist_p.open("a", encoding="utf-8") as hf:
                hf.write(
                    json.dumps(
                        {
                            "iter": iters,
                            "score": round(sc_s, 3),
                            "a10_score": round(a10_s, 3),
                            "status": soup_status,
                            "a10_status": soup_a10_status,
                            "soup": smeta,
                            "a0": sa0_s,
                            "a10": sa10_s,
                        }
                    )
                    + "\n"
                )
            state_p.write_text(
                json.dumps(
                    {
                        "last_iter": iters,
                        "best_score": round(best_score, 3),
                        "best_a10_score": round(best_a10_score, 3),
                        "cur_lr": cur_lr,
                        "fdr_enabled": fdr_enabled,
                        "stage": stage,
                        "soup_entries": soup_entries,
                        "soup_result": soup_result,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if hf_repo:
                sync_push_run_state(hf_repo, run_tag, stage, out_dir, fdr_dir=fdr_dir, include_fdr=True, token=hf_token)

    return {"run_tag": run_tag, "best_score": best_score, "best_a10_score": best_a10_score, "soup": soup_result}
