"""Zero-Shock v6 -> v7 Policy + Dual-Value Distillation Engine.

Warm-starts a fresh Brain v7 (`Sts2UnifiedEntityAgentV7`, ~8.5M, decoupled combat/macro heads)
from a proven Brain v6 teacher (`Sts2UnifiedEntityAgent`, e.g., v6_03_best.pt / v6_04_best.pt):
  - Policy KL distillation balanced separately across combat (`π_combat`) and macro (`π_macro`)
    steps so BOTH decoupled heads start fully calibrated from Iter 0.
  - Dual Critic alignment:
      * Macro steps  -> align V_macro(y) to V_teacher(y) + aux_head to sigmoid(aux_teacher)
      * Combat steps -> align W_combat(x) to V_teacher(x) + aux_hp_head to sigmoid(hp_teacher)
  - 100% mask-safe (never produces NaN on 1-action or -1e9 masked logits) & bf16-ready on L4.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .entity_model_v7 import Sts2UnifiedEntityAgentV7, V7ForwardOut


@dataclass
class DistillMetrics:
    total_loss: float
    kl_combat: float
    kl_macro: float
    val_loss_combat: float
    val_loss_macro: float
    aux_loss: float
    hp_loss: float
    top1_acc_combat: float
    top1_acc_macro: float
    n_combat: int
    n_macro: int


def masked_kl_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    act_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute per-row KL(p_teacher || p_student) strictly over valid (`act_mask=True`) actions.

    Numerically safe even when a row has only 1 legal action or extreme -1e9 masked padding.
    """
    t = max(float(temperature), 1e-4)
    # Cast to float32 for exact log_softmax stability under bf16 autocast
    s_log = student_logits.float() / t
    t_log = teacher_logits.float() / t

    # Guard against any synthetic all-False mask row
    has_any = act_mask.any(dim=-1, keepdim=True)
    safe_mask = act_mask.clone()
    if (~has_any).any():
        safe_mask[(~has_any).squeeze(-1), 0] = True

    neg_inf = torch.finfo(torch.float32).min / 2.0
    s_masked = s_log.masked_fill(~safe_mask, neg_inf)
    t_masked = t_log.masked_fill(~safe_mask, neg_inf)

    p_t = F.softmax(t_masked, dim=-1)
    log_p_t = F.log_softmax(t_masked, dim=-1)
    log_p_s = F.log_softmax(s_masked, dim=-1)

    # Zero out masked positions explicitly so 0 * (-inf) never produces NaN
    diff = torch.where(safe_mask, p_t * (log_p_t - log_p_s), torch.zeros_like(p_t))
    kl = diff.sum(dim=-1).clamp(min=0.0) * (t * t)
    return torch.where(has_any.squeeze(-1), kl, torch.zeros_like(kl))


def compute_v6_to_v7_distill_loss(
    student: Sts2UnifiedEntityAgentV7,
    teacher: Any,
    batch: dict[str, torch.Tensor],
    temperature: float = 1.25,
    macro_policy_weight: float = 1.5,
    value_weight: float = 0.5,
    aux_weight: float = 0.25,
    hp_weight: float = 0.25,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, DistillMetrics]:
    """Compute one combined distillation loss + diagnostics on a mixed combat/macro batch."""
    device_type = batch["g_num"].device.type
    amp_enabled = bool(use_bf16 and device_type == "cuda")

    with torch.no_grad():
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            t_logits, t_val, t_aux, t_hp = teacher(batch, return_hp=True)
        t_logits = t_logits.detach().float()
        t_val = t_val.detach().float()
        t_aux_prob = torch.sigmoid(t_aux.detach().float())
        t_hp_prob = torch.sigmoid(t_hp.detach().float())

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        out: V7ForwardOut = student(batch, return_v7=True)

    act_mask = batch["act_mask"]
    in_combat = out.in_combat
    is_macro = ~in_combat

    per_row_kl = masked_kl_divergence(out.logits, t_logits, act_mask, temperature=temperature)

    # Separate combat & macro KL so macro steps (which are ~15% of a run) are NEVER drowned out!
    n_c = int(in_combat.sum().item())
    n_m = int(is_macro.sum().item())
    zero = out.logits.sum() * 0.0

    if n_c > 0:
        kl_c = per_row_kl[in_combat].mean()
        v_loss_c = F.mse_loss(out.w_combat[in_combat].float(), t_val[in_combat])
        hp_loss = F.binary_cross_entropy_with_logits(out.hp_logit[in_combat].float(), t_hp_prob[in_combat])
        c_top1 = (
            out.logits[in_combat].float().masked_fill(~act_mask[in_combat], -1e9).argmax(dim=-1)
            == t_logits[in_combat].masked_fill(~act_mask[in_combat], -1e9).argmax(dim=-1)
        ).float().mean().item()
    else:
        kl_c = zero
        v_loss_c = zero
        hp_loss = zero
        c_top1 = 0.0

    if n_m > 0:
        kl_m = per_row_kl[is_macro].mean()
        v_loss_m = F.mse_loss(out.v_macro[is_macro].float(), t_val[is_macro])
        aux_loss = F.binary_cross_entropy_with_logits(out.aux_logits[is_macro].float(), t_aux_prob[is_macro])
        m_top1 = (
            out.logits[is_macro].float().masked_fill(~act_mask[is_macro], -1e9).argmax(dim=-1)
            == t_logits[is_macro].masked_fill(~act_mask[is_macro], -1e9).argmax(dim=-1)
        ).float().mean().item()
    else:
        kl_m = zero
        v_loss_m = zero
        aux_loss = zero
        m_top1 = 0.0

    total = (
        kl_c
        + macro_policy_weight * kl_m
        + value_weight * (v_loss_c + v_loss_m)
        + aux_weight * aux_loss
        + hp_weight * hp_loss
    )

    metrics = DistillMetrics(
        total_loss=float(total.detach().item()),
        kl_combat=float(kl_c.detach().item()),
        kl_macro=float(kl_m.detach().item()),
        val_loss_combat=float(v_loss_c.detach().item()),
        val_loss_macro=float(v_loss_m.detach().item()),
        aux_loss=float(aux_loss.detach().item()),
        hp_loss=float(hp_loss.detach().item()),
        top1_acc_combat=float(c_top1),
        top1_acc_macro=float(m_top1),
        n_combat=n_c,
        n_macro=n_m,
    )
    return total, metrics
