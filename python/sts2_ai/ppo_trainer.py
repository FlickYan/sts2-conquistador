"""Platform-Agnostic v4 Pure-PPO Training Engine (Apple M5 MPS / Kaggle T4 / Modal A10G).

Single source of truth shared by:
  - `scripts/train_universal.py` (Local Mac M5, Kaggle, any Linux GPU)
  - `modal_app/train_v4_modal.py` (Modal serverless A10G)

Features:
  - Auto-selects CUDA (bf16 on Ampere+, fp32 on T4/P100), Apple Silicon MPS (fp32), or CPU.
  - True GIL-free MultiProcSts2Pool rollout + coalesced GPU batched inference.
  - Clean long-horizon rewards, Target-KL early stop, adaptive LR, adaptive FDR,
    macro-decision gradient weighting + KL(Uniform || pi) anti-collapse regularizer.
  - Graceful SIGINT/SIGTERM and `--max-minutes` wall-clock stop + automatic Hugging Face
    Private Dataset Repo checkpoint relay so switching platforms takes <2 minutes.
"""
from __future__ import annotations

import copy
import gc
import json
import signal
import time
from pathlib import Path
from typing import Any, Callable

from .hf_sync import sync_pull_init_ckpt, sync_pull_run_state, sync_push_run_state
from .metadata import GameMetadata
from .entity_model import Sts2UnifiedEntityAgent, load_v4_state_dict_compat, save_v4_checkpoint
from .mp_pool import MultiProcSts2Pool
from .entity_vocab import ACTION_TYPE_TO_IDX, EntityVocab


FLOAT_KEYS = (
    "g_num", "g_v5", "card_feats", "enemy_feats", "enemy_pw_amts",
    "player_pw_amts", "relic_feats", "potion_feats", "act_feats", "act_v5",
)
LONG_KEYS = (
    "char_id", "card_ids", "card_zones", "enemy_ids", "enemy_pw_ids",
    "player_pw_ids", "relic_ids", "potion_ids",
    "act_types", "act_ent_kinds", "act_ent_ids", "act_tgt_ids",
)
SIL_KEYS = FLOAT_KEYS + LONG_KEYS + ("act_mask", "a", "ret", "y_aux")

# Per-decision-kind behaviour exploration epsilon overrides (set by a trainer; rollout & PPO share it in-process)
BEHAVIOUR_EPS_OVERRIDE: dict[str, float] = {}

# Per-character key cards for the [DRAFT-ENGINE] first/repeat-pick telemetry line (set by a trainer)
DRAFT_KEY_CARDS: tuple[str, ...] = (
    "CARD.BARRICADE", "CARD.BODY_SLAM", "CARD.UNMOVABLE", "CARD.PYRE",
    "CARD.DEMON_FORM", "CARD.CORRUPTION", "CARD.FEEL_NO_PAIN", "CARD.DARK_EMBRACE",
    "CARD.JUGGERNAUT", "CARD.IMPERVIOUS", "CARD.OFFERING", "CARD.FLAME_BARRIER",
    "CARD.SHRUG_IT_OFF", "CARD.BATTLE_TRANCE", "CARD.INFLAME", "CARD.TRUE_GRIT",
)


class EliteSilBuffer:
    """Rolling Self-Imitation Learning (SIL) buffer for rare Victories & Act 3 Final Boss trajectories.

    Prioritizes 100% of Victory transitions (`y_aux[:, 0] > 0.5`) first, then Act 3 Final Boss
    floor>=46 trajectories (`y_aux[:, 4] >= 0.88`), persisting cleanly to `.npz` for cross-platform
    Mac M5 <-> Kaggle resume via HF Private Relay.
    """

    def __init__(self, path: Path, max_steps: int = 24000) -> None:
        self.path = path
        self.max_steps = max_steps
        self.data: dict[str, Any] = {}
        self.load()

    @property
    def size(self) -> int:
        return int(self.data["a"].shape[0]) if self.data and "a" in self.data else 0

    @property
    def win_steps(self) -> int:
        if not self.data or "y_aux" not in self.data:
            return 0
        return int((self.data["y_aux"][:, 0] > 0.5).sum())

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            import numpy as np
            with np.load(self.path) as npz:
                if all(k in npz for k in SIL_KEYS):
                    self.data = {k: npz[k] for k in SIL_KEYS}
                    print(
                        f"[SIL] Loaded {self.size} elite steps ({self.win_steps} victory steps) from {self.path.name}",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[SIL] Ignoring unreadable buffer {self.path.name}: {exc}", flush=True)
            self.data = {}

    def save(self) -> None:
        if not self.data or self.size == 0:
            return
        try:
            import numpy as np
            tmp = self.path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **self.data)
            tmp.replace(self.path)
        except Exception as exc:
            print(f"[SIL] Warning saving buffer: {exc}", flush=True)

    def ingest(self, packed_tr: dict[str, Any]) -> int:
        import numpy as np

        if not packed_tr or "y_aux" not in packed_tr:
            return 0
        y_aux = packed_tr["y_aux"]
        # v4.8 Victory-ONLY SIL + v4.10 Wasted-End-Turn Filter:
        # NEVER imitate losing runs, and NEVER imitate accidental wasted end_turn steps from winning runs!
        a_arr = packed_tr["a"]
        ar = np.arange(len(a_arr))
        chosen_act_type = packed_tr["act_types"][ar, a_arr]
        chosen_has_playable = packed_tr["act_feats"][ar, a_arr, 1]
        is_wasted_et = (chosen_act_type == 1) & (chosen_has_playable > 0.5)  # 1 == ACTION_TYPE_TO_IDX["end_turn"]
        # v8.04 Pure Victory-ONLY SIL (NEVER imitate losing runs — v8.03 proved imitating fl>=49 losses degrades Act 2/3!):
        win_idx = np.flatnonzero((y_aux[:, 0] > 0.5) & (~is_wasted_et))
        if len(win_idx) == 0:
            return 0

        new_chunk = {k: packed_tr[k][win_idx] for k in SIL_KEYS}
        if not self.data:
            merged = new_chunk
        else:
            merged = {k: np.concatenate([self.data[k], new_chunk[k]], axis=0) for k in SIL_KEYS}

        n_tot = int(merged["a"].shape[0])
        if n_tot > self.max_steps:
            a10_idx = np.flatnonzero(merged["g_num"][:, 6] >= 0.5)
            a0_idx = np.flatnonzero(merged["g_num"][:, 6] < 0.5)
            if len(a0_idx) == 0:
                keep = a10_idx[-self.max_steps :].astype(np.int64)
            elif len(a10_idx) == 0:
                keep = a0_idx[-self.max_steps :].astype(np.int64)
            else:
                max_a10 = min(len(a10_idx), max(self.max_steps // 2, self.max_steps - len(a0_idx)))
                keep_a10 = a10_idx[-max_a10:] if max_a10 > 0 else np.empty(0, dtype=np.int64)
                rem_a0 = self.max_steps - len(keep_a10)
                keep_a0 = a0_idx[-rem_a0:] if rem_a0 > 0 else np.empty(0, dtype=np.int64)
                keep = np.sort(np.concatenate([keep_a10, keep_a0]).astype(np.int64))
            merged = {k: merged[k][keep] for k in SIL_KEYS}

        self.data = merged
        return int(len(win_idx))

    def sample(self, batch_size: int, device: Any) -> tuple[dict[str, Any], Any, Any, Any]:
        import numpy as np
        import torch

        idx = np.random.randint(0, self.size, size=batch_size)
        non_block = device.type == "cuda"
        batch: dict[str, Any] = {}
        for k in FLOAT_KEYS:
            batch[k] = torch.from_numpy(self.data[k][idx]).to(device, dtype=torch.float32, non_blocking=non_block)
        for k in LONG_KEYS:
            batch[k] = torch.from_numpy(self.data[k][idx]).to(device, dtype=torch.long, non_blocking=non_block)
        batch["act_mask"] = torch.from_numpy(self.data["act_mask"][idx]).to(device, dtype=torch.bool, non_blocking=non_block)
        sa = torch.from_numpy(self.data["a"][idx]).to(device, dtype=torch.long, non_blocking=non_block)
        sret = torch.from_numpy(self.data["ret"][idx]).to(device, dtype=torch.float32, non_blocking=non_block)
        sy = torch.from_numpy(self.data["y_aux"][idx]).to(device, dtype=torch.float32, non_blocking=non_block)
        return batch, sa, sret, sy


def detect_device(requested: str = "auto") -> tuple[Any, bool]:
    """Return `(torch.device, use_bf16)` cleanly for CUDA, Apple Silicon MPS, or CPU."""
    import torch

    req = (requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(req)

    # Use bfloat16 ONLY on native Ampere+ CUDA GPUs (sm_80+, e.g. A10G/L4/A100).
    # Note: PyTorch 2.x returns True for is_bf16_supported() on T4 (sm_75) via slow software emulation!
    use_bf16 = bool(
        dev.type == "cuda"
        and torch.cuda.get_device_capability(dev)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    return dev, use_bf16


def summarize_runs(summaries: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = max(1, len(summaries))
    wins = sum(1 for s in summaries if s["victory"])
    act2 = sum(1 for s in summaries if s["act"] >= 2)
    act3 = sum(1 for s in summaries if s["act"] >= 3)
    comp = sum(1 for s in summaries if s["completed"])
    avg_fl = sum(s["total_floor"] for s in summaries) / n
    max_fl = max((s["total_floor"] for s in summaries), default=0)
    best_st = cur_st = 0
    for s in sorted(summaries, key=lambda r: r["seed"]):
        if s["victory"]:
            cur_st += 1
            best_st = max(best_st, cur_st)
        else:
            cur_st = 0
    out: dict[str, Any] = {
        "label": label,
        "runs": len(summaries),
        "completed": comp,
        "wins": wins,
        "win_rate_pct": round(wins / n * 100.0, 2),
        "longest_streak": best_st,
        "act2_pct": round(act2 / n * 100.0, 2),
        "act3_pct": round(act3 / n * 100.0, 2),
        "avg_floor": round(avg_fl, 2),
        "max_floor": max_fl,
    }
    if any(int(s.get("ascension", 0)) >= 10 for s in summaries):
        b1 = sum(1 for s in summaries if s.get("a10_boss1_clear") or s["victory"] or s["total_floor"] >= 50)
        out["boss1_clears"] = b1
        out["boss1_pct"] = round(b1 / n * 100.0, 2)
    # Aggregate behavioral health telemetry so policy collapse (shop/campfire/combat) is caught on Eval 1!
    tels = [s["tel"] for s in summaries if isinstance(s.get("tel"), dict)]
    if tels:
        s_rem = sum(int(t.get("shop_rem", 0)) for t in tels)
        s_rel = sum(int(t.get("shop_rel", 0)) for t in tels)
        s_pot = sum(int(t.get("shop_pot", 0)) for t in tels)
        s_crd = sum(int(t.get("shop_card", 0)) for t in tels)
        s_lv = sum(int(t.get("shop_leave", 0)) for t in tels)
        r_sm = sum(int(t.get("rest_smith", 0)) for t in tels)
        r_hl = sum(int(t.get("rest_heal", 0)) for t in tels)
        et_all = sum(int(t.get("end_turns", 0)) for t in tels)
        et_wst = sum(int(t.get("wasted_et", 0)) for t in tels)
        c_pk = sum(int(t.get("card_pick", 0)) for t in tels)
        c_sk = sum(int(t.get("card_skip", 0)) for t in tels)
        c_pk23 = sum(int(t.get("card_pick_a23", 0)) for t in tels)
        c_sk23 = sum(int(t.get("card_skip_a23", 0)) for t in tels)
        p_mob = sum(int(t.get("pot_mob", 0)) for t in tels)
        p_eb = sum(int(t.get("pot_eb", 0)) for t in tels)
        death_golds = [int(s["tel"].get("last_gold", 0)) for s in summaries if not s["victory"] and isinstance(s.get("tel"), dict)]
        avg_gold = round(sum(death_golds) / max(1, len(death_golds)), 1)
        smith_pct = round(r_sm / max(1, r_sm + r_hl) * 100.0, 1)
        wasted_pct = round(et_wst / max(1, et_all) * 100.0, 2)
        skip_pct = round(c_sk / max(1, c_pk + c_sk) * 100.0, 1)
        skip_a23_pct = round(c_sk23 / max(1, c_pk23 + c_sk23) * 100.0, 1)
        beh = {
            "shop_rem": s_rem,
            "shop_rel": s_rel,
            "shop_pot": s_pot,
            "shop_card": s_crd,
            "shop_leave": s_lv,
            "avg_unspent_gold": avg_gold,
            "smith": r_sm,
            "heal": r_hl,
            "smith_pct": smith_pct,
            "skip_pct": skip_pct,
            "skip_a23_pct": skip_a23_pct,
            "wasted_et_pct": wasted_pct,
            "pot_mob": p_mob,
            "pot_eb": p_eb,
        }
        out["behavior"] = beh
        alerts: list[str] = []
        if "HELD-OUT A0" in label and len(summaries) >= 50:
            buys_per_run = (s_rel + s_pot + s_crd) / max(1, len(summaries))
            if buys_per_run < 1.2 and avg_gold > 220.0:
                alerts.append(f"SHOP_BUY_COLLAPSE(buys/run={buys_per_run:.2f}, gold={avg_gold})")
            if s_rem == 0:
                alerts.append("SHOP_ZERO_REMOVAL")
            if s_rel / max(1, len(summaries)) < 0.25:
                alerts.append(f"LOW_SHOP_RELICS({s_rel}/{len(summaries)})")
            if wasted_pct > 3.5:
                alerts.append(f"HIGH_WASTED_ET({wasted_pct}%)")
        print(f"[{label}] {json.dumps(out, ensure_ascii=False)}", flush=True)
        # Per-Card First-Pick (首抓率) & Repeat-Pick (次抓率) Telemetry (zero overhead, rarity-agnostic)
        cd_agg: dict[str, list[int]] = {}
        for s in summaries:
            cd = s.get("card_draft")
            if isinstance(cd, dict):
                for cid, vals in cd.items():
                    if len(vals) == 4:
                        cur = cd_agg.setdefault(cid, [0, 0, 0, 0])
                        cur[0] += int(vals[0])
                        cur[1] += int(vals[1])
                        cur[2] += int(vals[2])
                        cur[3] += int(vals[3])
        if cd_agg and len(summaries) >= 20:
            key_cids = DRAFT_KEY_CARDS
            key_parts = []
            for cid in key_cids:
                v = cd_agg.get(cid)
                if v and (v[0] + v[2]) >= 3:
                    f1 = f"{v[1]*100/v[0]:.0f}%({v[1]}/{v[0]})" if v[0] > 0 else "-"
                    f2 = f"{v[3]*100/v[2]:.0f}%({v[3]}/{v[2]})" if v[2] > 0 else "-"
                    key_parts.append(f"{cid.replace('CARD.','')}:1st={f1}/2nd={f2}")
            top_first = sorted(
                [(v[1] / v[0], v[1], v[0], cid.replace("CARD.", "")) for cid, v in cd_agg.items() if v[0] >= 12],
                reverse=True,
            )[:8]
            top_str = ", ".join(f"{nm}:{r*100:.0f}%({p}/{o})" for r, p, o, nm in top_first)
            # Draft-collapse health: cards offered >=12 times with 0% first pick, and repeat-pick > first-pick anomalies
            zero_first = sorted(cid.replace("CARD.", "") for cid, v in cd_agg.items() if v[0] >= 12 and v[1] == 0)
            rep_gt_first = sorted(
                cid.replace("CARD.", "")
                for cid, v in cd_agg.items()
                if v[0] >= 8 and v[2] >= 4 and (v[3] / v[2]) > (v[1] / v[0]) + 0.10
            )
            out["draft_health"] = {
                "cards_seen": sum(1 for v in cd_agg.values() if v[0] >= 12),
                "zero_first_pick": len(zero_first),
                "repeat_gt_first": len(rep_gt_first),
            }
            if key_parts:
                print(f"[DRAFT-ENGINE {label}] {' | '.join(key_parts)}", flush=True)
            if top_str:
                print(f"[DRAFT-TOP1ST {label}] {top_str}", flush=True)
            print(
                f"[DRAFT-HEALTH {label}] seen>=12:{out['draft_health']['cards_seen']} | "
                f"0%_first({len(zero_first)}): {','.join(zero_first[:20])} | "
                f"repeat>first({len(rep_gt_first)}): {','.join(rep_gt_first[:12])}",
                flush=True,
            )
        if alerts:
            print(f"[BEHAVIOR-ALERT {label}] {' | '.join(alerts)}", flush=True)
    else:
        print(f"[{label}] {json.dumps(out, ensure_ascii=False)}", flush=True)
    return out


def compute_behaviour_probs(
    logits_f: Any,
    g_num: Any,
    act_types: Any,
    act_mask: Any,
) -> tuple[Any, Any]:
    """v6.0 Choice-Uniform Behaviour Exploration Mixture with exact PPO importance accounting.

    Returns `(beh_probs, beh_log_probs)` for:
        b(a|s) = (1 - eps_k) * pi(a|s) + eps_k * U_choice(a|s)
    where `U_choice` distributes `eps_k` equally across distinct legal `act_types` (e.g. shop
    categories) and uniformly within each category. On combat steps (`eps_k = 0`) or single-action
    states (`n_legal <= 1`), `b == pi` identically.
    """
    import torch

    mask_f = act_mask.float()
    masked_logits = logits_f.masked_fill(~act_mask, -1e9)
    pi = torch.softmax(masked_logits, dim=-1) * mask_f
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    # Per-decision-kind exploration epsilon from g_num[:, 29..35]
    # 29=combat(0.0), 30=card_reward(0.025), 31=map(0.015), 32=rest_site(0.030),
    # 33=shop(0.030), 34=event(0.020), 35=card_select(0.015, out-of-combat only)
    in_combat = g_num[:, 22] > 0.5
    ov = BEHAVIOUR_EPS_OVERRIDE
    eps = (
        ov.get("card_reward", 0.025) * (g_num[:, 30] > 0.5).float()
        + ov.get("map", 0.015) * (g_num[:, 31] > 0.5).float()
        + ov.get("rest", 0.030) * (g_num[:, 32] > 0.5).float()
        + ov.get("shop", 0.030) * (g_num[:, 33] > 0.5).float()
        + ov.get("event", 0.020) * (g_num[:, 34] > 0.5).float()
        + ov.get("card_select", 0.015) * ((g_num[:, 35] > 0.5) & (~in_combat)).float()
    )
    has_choice = (mask_f.sum(dim=-1) > 1.5).float()
    eps = (eps * has_choice).unsqueeze(-1)

    n_act_types = 24
    at_clamped = act_types.clamp(0, n_act_types - 1)
    type_counts = torch.zeros((act_types.shape[0], n_act_types), device=logits_f.device, dtype=torch.float32)
    type_counts.scatter_add_(1, at_clamped, mask_f)
    n_distinct_types = (type_counts > 0.5).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    per_act_type_cnt = type_counts.gather(1, at_clamped).clamp(min=1.0)
    u_choice = mask_f / (n_distinct_types * per_act_type_cnt)

    beh_p = ((1.0 - eps) * pi + eps * u_choice) * mask_f
    beh_p = beh_p / beh_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    beh_logp = torch.log(beh_p.clamp(min=1e-8))
    return beh_p, beh_logp


def packed_np_to_torch_obs(packed: dict[str, Any], device: Any) -> dict[str, Any]:
    import torch

    batch: dict[str, Any] = {}
    for k in FLOAT_KEYS:
        batch[k] = torch.as_tensor(packed[k], device=device, dtype=torch.float32)
    for k in LONG_KEYS:
        batch[k] = torch.as_tensor(packed[k], device=device, dtype=torch.long)
    batch["act_mask"] = torch.as_tensor(packed["act_mask"], device=device, dtype=torch.bool)
    return batch


def train_ppo_with_kl_stop(
    model: Any,
    packed_tr: dict[str, Any],
    device: Any,
    use_bf16: bool,
    epochs: int = 3,
    batch_size: int = 1024,
    lr: float = 1.2e-4,
    clip_eps: float = 0.2,
    ent_coef: float = 0.010,
    kl_coef: float = 0.008,
    target_kl: float = 0.018,
    combat_target_ent: float = 0.42,
    combat_ent_weight: float = 0.045,
    sil_buf: EliteSilBuffer | None = None,
    sil_weight: float = 0.12,
    ema_model: Any | None = None,
    ema_decay: float = 0.9985,
    rem_teach_coef: float = 0.0,
) -> dict[str, Any]:
    """v6.0 PPO update: Target-KL early stop, choice-uniform exact importance sampling,
    step-level EMA, aux post-combat HP head, fading Curse-first / Basic-equal removal teaching,
    combat Target-Entropy pull & Elite SIL."""
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = {k: torch.from_numpy(v) for k, v in packed_tr.items()}
    n = data["g_num"].shape[0]
    # v6.01 Separate Micro (combat) vs Macro (non-combat) Advantage Normalization:
    # Prevents long-horizon macro_micro GAE variance from drowning combat steps or amplifying macro bias!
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

    # Pre-stage compact (~180MB) rollout & SIL buffers once on CUDA VRAM to eliminate 30,000+ CPU gathers & PCIe copies!
    stage_on_gpu = device.type == "cuda"
    if stage_on_gpu:
        try:
            data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        except RuntimeError:
            stage_on_gpu = False

    def _slice_obs(src: dict[str, Any], idx_t: Any) -> dict[str, Any]:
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

    # Pre-compute frozen reference logits ONCE across all epochs (eliminates 2x redundant full-dataset forward passes!)
    ref_logits_all = None
    sil_gpu: dict[str, Any] | None = None
    sil_ref_logits_all = None
    use_sil = bool(sil_buf is not None and sil_buf.size >= 1500 and sil_weight > 0.0)
    sil_bs = min(max(64, batch_size // 2), 256)

    if use_sil and sil_buf is not None and stage_on_gpu:
        try:
            sil_gpu = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in sil_buf.data.items()}
        except RuntimeError:
            sil_gpu = None

    if kl_coef > 0.0:
        model.eval()
        inf_bs = max(batch_size * 2, 512)
        ref_chunks: list[Any] = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for i in range(0, n, inf_bs):
                idx_c = torch.arange(i, min(i + inf_bs, n), device=device if stage_on_gpu else None)
                rl, _, _ = model(_slice_obs(data, idx_c))
                # Always keep float32 so -1e9 masked logits NEVER overflow to -inf (fp16 min is -65504!)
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
                        sb = {k: sil_gpu[k][s_idx_c].float() for k in FLOAT_KEYS}
                        for k in LONG_KEYS:
                            sb[k] = sil_gpu[k][s_idx_c].long()
                        sb["act_mask"] = sil_gpu["act_mask"][s_idx_c].bool()
                    else:
                        sb = {k: torch.from_numpy(sil_buf.data[k][i:end_i]).to(device, dtype=torch.float32) for k in FLOAT_KEYS}
                        for k in LONG_KEYS:
                            sb[k] = torch.from_numpy(sil_buf.data[k][i:end_i]).to(device, dtype=torch.long)
                        sb["act_mask"] = torch.from_numpy(sil_buf.data["act_mask"][i:end_i]).to(device, dtype=torch.bool)
                    srl, _, _ = model(sb)
                    s_ref_chunks.append(srl.float())
            sil_ref_logits_all = torch.cat(s_ref_chunks, dim=0)

    model.train()
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    huber = nn.SmoothL1Loss()
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    mse_none = nn.MSELoss(reduction="none")

    ema_params = list(ema_model.parameters()) if ema_model is not None else []
    src_params = list(model.parameters()) if ema_model is not None else []
    has_hp_targets = ("hp_post" in data) and ("hp_mask" in data)
    has_rem_tgt = "rem_tgt" in data
    zero_t = torch.tensor(0.0, device=device)
    target_ent_t = torch.tensor(combat_target_ent, device=device)

    last_pi = last_v = last_aux = last_hp = last_rem_t = last_ent = last_c_ent = last_m_ent = last_kl = last_sil = 0.0
    ep_done = 0
    kl_stopped = False
    non_block = (device.type == "cuda") and (not stage_on_gpu)

    for ep in range(epochs):
        perm = torch.randperm(n, device=device if stage_on_gpu else None)
        acc = torch.zeros(11, dtype=torch.float32, device=device)
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            batch = _slice_obs(data, idx)

            if stage_on_gpu:
                ba = data["a"][idx].long()
                bold = data["logp"][idx].float()
                badv = data["adv"][idx].float()
                bret = data["ret"][idx].float()
                by_aux = data["y_aux"][idx].float()
                bhp_post = data["hp_post"][idx].float() if has_hp_targets else None
                bhp_mask = data["hp_mask"][idx].float() if has_hp_targets else None
                brem_tgt = data["rem_tgt"][idx].bool() if has_rem_tgt else None
            else:
                ba = data["a"][idx].to(device, dtype=torch.long, non_blocking=non_block)
                bold = data["logp"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                badv = data["adv"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                bret = data["ret"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                by_aux = data["y_aux"][idx].to(device, dtype=torch.float32, non_blocking=non_block)
                bhp_post = data["hp_post"][idx].to(device, dtype=torch.float32, non_blocking=non_block) if has_hp_targets else None
                bhp_mask = data["hp_mask"][idx].to(device, dtype=torch.float32, non_blocking=non_block) if has_hp_targets else None
                brem_tgt = data["rem_tgt"][idx].to(device, dtype=torch.bool, non_blocking=non_block) if has_rem_tgt else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, val, aux_logits, hp_logit = model(batch, return_hp=True)
                logits_f = logits.float()
                val_f = val.float()
                aux_f = aux_logits.float()
                hp_logit_f = hp_logit.float()

                dist = Categorical(logits=logits_f)
                ent_per = dist.entropy()

                # Decision-type masks from g_num[29..37]:
                # 29=combat, 30=card_reward, 31=map, 32=rest_site, 33=shop, 34=event, 35=card_select
                g = batch["g_num"]
                is_combat = (g[:, 29] > 0.5).float()
                is_rest_shop = ((g[:, 32] > 0.5) | (g[:, 33] > 0.5)).float()
                is_other_macro = ((g[:, 30] > 0.5) | (g[:, 31] > 0.5) | (g[:, 34] > 0.5) | (g[:, 35] > 0.5)).float()
                step_w = 1.0 + 1.5 * is_rest_shop + 0.5 * is_other_macro
                step_w = step_w / step_w.mean().clamp(min=1e-6)

                # v6.0 Exact importance sampling against the choice-uniform behaviour mixture b(a|s)
                _, beh_logp_all = compute_behaviour_probs(logits_f, g, batch["act_types"], batch["act_mask"])
                new_logp = beh_logp_all.gather(1, ba.unsqueeze(-1)).squeeze(-1)

                log_ratio = (new_logp - bold).clamp(-8.0, 8.0)
                ratio = torch.exp(log_ratio)
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

                surr1 = ratio * badv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv
                pi_loss = -(torch.min(surr1, surr2) * step_w).mean()

                log_p_all = torch.log_softmax(logits_f, dim=-1)
                mask_f = batch["act_mask"].float()
                n_legal = mask_f.sum(dim=-1).clamp(min=1.0)
                has_choice = (n_legal > 1.5).float()

                # Zero-sync GPU masking (eliminates 7 cudaStreamSynchronize stalls per minibatch!)
                c_mask = is_combat * has_choice
                c_cnt = c_mask.sum()
                combat_ent = torch.where(
                    c_cnt > 0.5,
                    (ent_per * c_mask).sum() / c_cnt.clamp(min=1.0),
                    target_ent_t,
                )
                combat_ent_pen = combat_ent_weight * ((combat_ent - combat_target_ent) ** 2)

                m_mask = (is_rest_shop + is_other_macro).clamp(max=1.0) * has_choice
                m_cnt = m_mask.sum()
                macro_ent = torch.where(
                    m_cnt > 0.5,
                    (ent_per * m_mask).sum() / m_cnt.clamp(min=1.0),
                    zero_t,
                )
                ent = ent_per.mean()

                kl_uni_per = (
                    -(log_p_all.masked_fill(~batch["act_mask"], 0.0).sum(dim=-1) / n_legal)
                    - torch.log(n_legal)
                ).clamp(min=0.0, max=6.0)
                rs_mask = is_rest_shop * has_choice
                rs_cnt = rs_mask.sum()
                rs_ukl = torch.where(
                    rs_cnt > 0.5,
                    (kl_uni_per * rs_mask).sum() / rs_cnt.clamp(min=1.0),
                    zero_t,
                )
                uniform_kl_loss = 0.018 * rs_ukl

                probs_all = torch.softmax(logits_f, dim=-1)
                act_v5_b = batch.get("act_v5")

                is_shop = (g[:, 33] > 0.5).float()
                rem_mask = (batch["act_types"] == ACTION_TYPE_TO_IDX["remove_card"]) & batch["act_mask"]
                has_rem = rem_mask.any(dim=-1).float() * is_shop * has_choice
                rem_cnt = has_rem.sum()
                rem_p = (probs_all * rem_mask.float()).sum(dim=-1).clamp(min=1e-6)
                rem_hinge = ((-torch.log(rem_p)) - 2.5).clamp(min=0.0, max=4.0)
                remove_floor_loss = torch.where(
                    rem_cnt > 0.5,
                    (rem_hinge * has_rem).sum() / rem_cnt.clamp(min=1.0),
                    zero_t,
                )

                is_rest = (g[:, 32] > 0.5).float()
                smith_mask = (
                    (batch["act_types"] == ACTION_TYPE_TO_IDX["rest_option"])
                    & (batch["act_feats"][:, :, 1] > 0.5)
                    & batch["act_mask"]
                )
                if act_v5_b is not None:
                    is_pre_boss_rest = act_v5_b[:, :, 2] >= 0.5
                    hp_ok_smith = torch.where(is_pre_boss_rest, act_v5_b[:, :, 3] >= 0.82, act_v5_b[:, :, 3] >= 0.72)
                    smith_mask = smith_mask & hp_ok_smith & (act_v5_b[:, :, 1] > 0.01)
                has_smith_hi = smith_mask.any(dim=-1).float() * is_rest * has_choice
                smith_cnt = has_smith_hi.sum()
                smith_p = (probs_all * smith_mask.float()).sum(dim=-1).clamp(min=1e-6)
                smith_hinge = ((-torch.log(smith_p)) - 1.65).clamp(min=0.0, max=4.0)
                smith_floor_loss = torch.where(
                    smith_cnt > 0.5,
                    (smith_hinge * has_smith_hi).sum() / smith_cnt.clamp(min=1.0),
                    zero_t,
                )

                if rem_teach_coef > 0.0 and brem_tgt is not None:
                    tgt_m = brem_tgt & batch["act_mask"]
                    valid_rem = tgt_m.any(dim=-1).float() * has_choice
                    rem_t_cnt = valid_rem.sum()
                    tgt_p = (probs_all * tgt_m.float()).sum(dim=-1).clamp(min=1e-6)
                    rem_teach_loss = torch.where(
                        rem_t_cnt > 0.5,
                        ((-torch.log(tgt_p)) * valid_rem).sum() / rem_t_cnt.clamp(min=1.0),
                        zero_t,
                    )
                else:
                    rem_teach_loss = zero_t

                v_loss = huber(val_f, bret)

                w_aux = 1.0 + 1.5 * by_aux[:, 2] + 5.0 * by_aux[:, 0]
                w_aux = w_aux / w_aux.mean().clamp(min=1e-6)
                aux_loss = (
                    (
                        1.5 * bce_none(aux_f[:, 0], by_aux[:, 0])
                        + bce_none(aux_f[:, 1:4], by_aux[:, 1:4]).mean(dim=-1)
                        + 0.8 * mse_none(torch.sigmoid(aux_f[:, 4]), by_aux[:, 4])
                    )
                    * w_aux
                ).mean()

                if bhp_post is not None and bhp_mask is not None:
                    hp_cnt = bhp_mask.sum()
                    hp_loss = torch.where(
                        hp_cnt > 0.5,
                        (mse_none(torch.sigmoid(hp_logit_f), bhp_post) * bhp_mask).sum() / hp_cnt.clamp(min=1.0),
                        zero_t,
                    )
                else:
                    hp_loss = zero_t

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
                        s_batch = {k: sil_gpu[k][s_idx].float() for k in FLOAT_KEYS}
                        for k in LONG_KEYS:
                            s_batch[k] = sil_gpu[k][s_idx].long()
                        s_batch["act_mask"] = sil_gpu["act_mask"][s_idx].bool()
                        s_a = sil_gpu["a"][s_idx].long()
                        s_ret = sil_gpu["ret"][s_idx].float()
                    else:
                        import numpy as np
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
                    if sil_ref_logits_all is not None and s_idx is not None:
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
                    + kl_coef * kl_pen
                    + sil_weight * sil_loss
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

            if ema_params:
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, src_params, 1.0 - ema_decay)

            with torch.no_grad():
                acc[0] += pi_loss.detach()
                acc[1] += v_loss.detach()
                acc[2] += aux_loss.detach()
                acc[3] += hp_loss.detach()
                acc[4] += rem_teach_loss.detach()
                acc[5] += ent.detach()
                acc[6] += combat_ent.detach()
                acc[7] += macro_ent.detach()
                acc[8] += kl_pen.detach()
                acc[9] += approx_kl.detach()
                acc[10] += sil_loss.detach()
            nb += 1

            # Check early KL-stop every 8 batches instead of stalling CUDA stream on every single minibatch
            if nb >= 12 and (nb % 8 == 0) and (float(acc[9].item()) / nb) > 1.5 * target_kl:
                kl_stopped = True
                break

        ep_done = ep + 1
        acc_cpu = (acc / max(1, nb)).cpu().tolist()
        last_pi, last_v, last_aux, last_hp, last_rem_t, last_ent, last_c_ent, last_m_ent, _, last_kl, last_sil = acc_cpu
        if kl_stopped or last_kl > 1.2 * target_kl:
            kl_stopped = True
            break

    model.eval()
    g_act = round(float(model.act_self_gate.item()), 4) if hasattr(model, "act_self_gate") else 0.0
    g_epw = round(float(model.enemy_pw_gate.item()), 4) if hasattr(model, "enemy_pw_gate") else 0.0
    g_crit = round(float(model.critic_pool_gate.item()), 4) if hasattr(model, "critic_pool_gate") else 0.0
    g_bpw = round(float(model.boss_pw_preview_gate.item()), 4) if hasattr(model, "boss_pw_preview_gate") else 0.0
    g_erel = round(float(model.event_relic_gate.item()), 4) if hasattr(model, "event_relic_gate") else 0.0
    g_gv5 = round(float(model.g_v5_gate.item()), 4) if hasattr(model, "g_v5_gate") else 0.0
    g_av5 = round(float(model.act_v5_gate.item()), 4) if hasattr(model, "act_v5_gate") else 0.0
    return {
        "steps": n,
        "epochs_done": ep_done,
        "kl_stopped": kl_stopped,
        "pi_loss": round(last_pi, 4),
        "v_loss": round(last_v, 4),
        "aux_loss": round(last_aux, 4),
        "hp_loss": round(last_hp, 4),
        "rem_teach": round(last_rem_t, 4),
        "entropy": round(last_ent, 4),
        "combat_ent": round(last_c_ent, 4),
        "macro_ent": round(last_m_ent, 4),
        "approx_kl": round(last_kl, 4),
        "sil_loss": round(last_sil, 4),
        "sil_size": sil_buf.size if sil_buf is not None else 0,
        "sil_wins": sil_buf.win_steps if sil_buf is not None else 0,
        "gates": [g_act, g_epw, g_crit, g_bpw, g_erel, g_gv5, g_av5],
        "lr": round(lr, 7),
        "gpu_s": round(time.perf_counter() - t0, 2),
    }


def run_v4_training(
    meta_path: Path,
    out_dir: Path,
    fdr_dir: Path,
    dll_path: Path | None = None,
    stage: str = "a0",
    init_ckpt: str | None = None,
    init_sil: str | None = None,
    character: str = "Ironclad",
    iters: int = 16,
    games_per_iter: int = 800,
    eval_games: int = 200,
    eval_every: int = 4,
    num_workers: int = 6,
    envs_per_worker: int = 3,
    batch_size: int = 1024,
    device_str: str = "auto",
    reset_critic: bool = False,
    run_tag: str = "v43",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    hf_push_every: int = 2,
    max_minutes: float = 0.0,
    a10_mix: float = 0.0,
    paired_seeds: bool = False,
    on_iter_done: Callable[[int, float, bool, dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Run portable v4 Pure-PPO training with automatic resume & optional HF Private Repo sync."""
    import torch
    from torch.distributions import Categorical

    out_dir.mkdir(parents=True, exist_ok=True)
    fdr_dir.mkdir(parents=True, exist_ok=True)
    state_p = out_dir / f"{run_tag}_state.json"
    hist_p = out_dir / f"sprint_{run_tag}_history.jsonl"
    latest_ckpt = out_dir / f"{run_tag}_latest.pt"
    best_ckpt = out_dir / f"{run_tag}_best.pt"

    # Pull latest remote state from HF Private Repo before loading (seamless cross-platform resume!)
    if hf_repo:
        sync_pull_run_state(hf_repo, run_tag, stage, out_dir, fdr_dir=fdr_dir, token=hf_token)

    sil_path = out_dir / f"{run_tag}_sil_buffer.npz"
    if not sil_path.exists() and init_sil:
        src_sil = Path(init_sil)
        if src_sil.exists():
            sil_path.write_bytes(src_sil.read_bytes())
            print(f"[SIL] Seeded {sil_path.name} from local {src_sil}", flush=True)
        elif hf_repo:
            try:
                sync_pull_init_ckpt(hf_repo, init_sil, sil_path, token=hf_token)
            except Exception as exc:
                print(f"[SIL] Optional init_sil download skipped ({exc})", flush=True)
    sil_buf = EliteSilBuffer(sil_path, max_steps=24000)

    meta = GameMetadata(meta_path)
    vocab = EntityVocab.from_metadata(meta)
    device, use_bf16 = detect_device(device_str)

    # Graceful SIGINT / SIGTERM handling so Ctrl+C or Kaggle/Mac sleep saves & syncs cleanly!
    stop_flag = {"requested": False}

    def _handle_stop(signum: int, _frame: Any) -> None:
        if not stop_flag["requested"]:
            print(f"\n[STOP] Received signal {signum}; will finish current iter, save & sync cleanly!", flush=True)
            stop_flag["requested"] = True

    try:
        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)
    except Exception:
        pass

    start_iter = 1
    best_score = -1e9
    # Scale warm-start LR with batch_size (v6.04 gentle 1.8e-5 matches v6.03 peak-stability zone!)
    init_warm_lr = 1.4e-5 if batch_size <= 256 else 1.8e-5
    cur_lr = init_warm_lr if init_ckpt else 1.2e-4
    fdr_enabled = bool(init_ckpt)

    if state_p.exists() and latest_ckpt.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        start_iter = int(st.get("last_iter", 0)) + 1
        best_score = float(st.get("best_score", -1e9))
        cur_lr = float(st.get("cur_lr", 1.2e-4))
        fdr_enabled = bool(st.get("fdr_enabled", False))
        payload = torch.load(latest_ckpt, map_location=device, weights_only=True)
        cfg = payload["config"]
        if "vocab" in payload:
            vocab = EntityVocab.from_dict(payload["vocab"])
        model = Sts2UnifiedEntityAgent(
            vocab_sizes=cfg["vocab_sizes"],
            d_model=int(cfg.get("d_model", 192)),
            n_heads=int(cfg.get("n_heads", 6)),
            n_layers=int(cfg.get("n_layers", 4)),
            ff_dim=int(cfg.get("ff_dim", 512)),
        ).to(device)
        load_v4_state_dict_compat(model, payload["state_dict"])
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in payload:
            load_v4_state_dict_compat(ema_model, payload["ema_state_dict"])
            ema_model.eval()
        print(
            f"[AUTO-RESUME] Resumed {run_tag}_{stage} from iter {start_iter - 1} "
            f"(best={best_score:.2f}, lr={cur_lr:.6f}, fdr={fdr_enabled}, ema={'loaded' if 'ema_state_dict' in payload else 'cloned'})",
            flush=True,
        )
    elif init_ckpt:
        init_p = Path(init_ckpt)
        if not init_p.exists() and hf_repo:
            init_p = sync_pull_init_ckpt(hf_repo, init_ckpt, out_dir / "init_downloaded.pt", token=hf_token)
        if not init_p.exists():
            raise FileNotFoundError(f"init_ckpt not found: {init_ckpt}")
        payload = torch.load(init_p, map_location=device, weights_only=True)
        cfg = payload["config"]
        if "vocab" in payload:
            vocab = EntityVocab.from_dict(payload["vocab"])
        model = Sts2UnifiedEntityAgent(
            vocab_sizes=cfg["vocab_sizes"],
            d_model=int(cfg.get("d_model", 192)),
            n_heads=int(cfg.get("n_heads", 6)),
            n_layers=int(cfg.get("n_layers", 4)),
            ff_dim=int(cfg.get("ff_dim", 512)),
        ).to(device)
        load_v4_state_dict_compat(model, payload["state_dict"])
        if reset_critic:
            torch.nn.init.zeros_(model.value_head.weight)
            torch.nn.init.zeros_(model.value_head.bias)
            print("[INIT] Reset value_head for new reward scale!", flush=True)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        print(f"[INIT] Loaded init_ckpt={init_p}", flush=True)
    else:
        model = Sts2UnifiedEntityAgent(
            vocab_sizes=vocab.sizes(),
            d_model=192,
            n_heads=6,
            n_layers=4,
            ff_dim=512,
        ).to(device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        print("[INIT] Fresh Pure-PPO from scratch", flush=True)

    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[MODEL] Sts2UnifiedEntityAgent ({n_params:,} params) on {device} (bf16={use_bf16}) "
        f"| {num_workers}x{envs_per_worker}={num_workers * envs_per_worker} envs | run_tag={run_tag}",
        flush=True,
    )

    def make_gpu_fn(deterministic: bool, use_ema: bool = False):
        net = ema_model if use_ema else model

        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = net(batch)
                logits_f = logits.float()
                if deterministic:
                    aids_t = logits_f.argmax(dim=-1)
                    logps_t = Categorical(logits=logits_f).log_prob(aids_t)
                else:
                    # v6.0 Choice-Uniform Behaviour Exploration Mixture (exact importance sampling in learner!)
                    beh_p, beh_logp = compute_behaviour_probs(
                        logits_f, batch["g_num"], batch["act_types"], batch["act_mask"]
                    )
                    aids_t = Categorical(probs=beh_p).sample()
                    logps_t = beh_logp.gather(1, aids_t.unsqueeze(-1)).squeeze(-1)
                packed_out = torch.stack([aids_t.float(), logps_t, vals.float()], dim=0).cpu().tolist()
            return [int(x) for x in packed_out[0]], packed_out[1], packed_out[2]

        return _fn

    def _eval_score(sa0: dict[str, Any], sa10: dict[str, Any]) -> float:
        a0_sc = sa0["win_rate_pct"] * 100.0 + sa0["act3_pct"] * 8.0 + sa0["act2_pct"] * 1.5 + sa0["avg_floor"] * 2.0
        a10_sc = sa10["win_rate_pct"] * 120.0 + sa10["act3_pct"] * 15.0 + sa10["act2_pct"] * 3.0 + sa10["avg_floor"] * 2.0
        if stage == "a0":
            return a0_sc + (0.30 * a10_sc if a10_mix > 0.0 else 0.0)
        return a10_sc + 0.25 * (sa0["win_rate_pct"] * 100.0 + sa0["avg_floor"])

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
        [(f"heldout_a0_{i + 1:04d}", 0) for i in range(eval_games)]
        + [(f"heldout_a10_{i + 1:04d}", 10) for i in range(min(100, eval_games))]
    )

    session_t0 = time.perf_counter()
    last_iter_done = start_iter - 1
    dirty_since_hf_push = False

    def _open_train_pool() -> MultiProcSts2Pool:
        p = MultiProcSts2Pool(
            num_workers=num_workers,
            envs_per_worker=envs_per_worker,
            meta=meta,
            vocab=vocab,
            dll_path=dll_path,
            allow_debug=True,
        )
        return p.__enter__()

    train_pool: MultiProcSts2Pool | None = _open_train_pool()
    try:
        for it in range(start_iter, iters + 1):
            if stop_flag["requested"]:
                break
            if max_minutes > 0.0 and (time.perf_counter() - session_t0) / 60.0 >= max_minutes:
                print(f"[TIME-LIMIT] Reached max_minutes={max_minutes:.1f}; stopping cleanly before iter {it}.", flush=True)
                break

            if train_pool is None:
                train_pool = _open_train_pool()

            iter_t0 = time.perf_counter()
            print(
                f"\n================ V5-PPO ({run_tag}/{stage.upper()}) ITER {it}/{iters} "
                f"(lr={cur_lr:.6f}, fdr={fdr_enabled}, paired={paired_seeds}, a10_mix={a10_mix:.2f}) ================",
                flush=True,
            )

            f_saves = _load_fdr_saves(160) if fdr_enabled else []
            fdr_prob = 0.35 if (fdr_enabled and len(f_saves) >= 24) else 0.0

            eff_a10_frac = a10_mix if stage == "a0" else 0.80
            if paired_seeds:
                # v5.1 Seed-Paired GRPO Rollouts:
                # 70% paired fresh seeds (2 stochastic twins per seed, pair_gid > 0, never hijacked by FDR)
                # + 30% single slots (pair_gid == 0, eligible for deep-floor Boss FDR snapshots!)
                n_paired_games = int(games_per_iter * 0.70) // 2 * 2
                n_single_games = games_per_iter - n_paired_games
                n_pairs = n_paired_games // 2
                n_a10_pairs = int(round(n_pairs * eff_a10_frac))
                n_a0_pairs = n_pairs - n_a10_pairs
                tr_jobs: list[tuple[Any, ...]] = []
                gid_cur = 1
                for i in range(n_a0_pairs):
                    sd = f"v5_{run_tag}_a0_it{it:02d}_p{i:04d}"
                    tr_jobs.append((sd, 0, gid_cur))
                    tr_jobs.append((sd, 0, gid_cur))
                    gid_cur += 1
                for i in range(n_a10_pairs):
                    sd = f"v5_{run_tag}_a10_it{it:02d}_p{i:04d}"
                    tr_jobs.append((sd, 10, gid_cur))
                    tr_jobs.append((sd, 10, gid_cur))
                    gid_cur += 1
                n_a10_s = int(round(n_single_games * eff_a10_frac))
                n_a0_s = n_single_games - n_a10_s
                for i in range(n_a0_s):
                    tr_jobs.append((f"v5_{run_tag}_a0_it{it:02d}_s{i:04d}", 0, 0))
                for i in range(n_a10_s):
                    tr_jobs.append((f"v5_{run_tag}_a10_it{it:02d}_s{i:04d}", 10, 0))
                # Use higher fdr_prob on the 30% single slots so total FDR volume stays ~25% of batch
                fdr_prob = 0.80 if (fdr_enabled and len(f_saves) >= 24) else 0.0
            else:
                n_a10 = int(round(games_per_iter * eff_a10_frac))
                n_a0 = games_per_iter - n_a10
                tr_jobs = (
                    [(f"v5_{run_tag}_a10_it{it:02d}_{i:04d}", 10, 0) for i in range(n_a10)]
                    + [(f"v5_{run_tag}_a0_it{it:02d}_{i:04d}", 0, 0) for i in range(n_a0)]
                )

            t_r = time.perf_counter()
            res = train_pool.run_batch(
                jobs=tr_jobs,
                gpu_batch_fn=make_gpu_fn(deterministic=False),
                record_transitions=True,
                mode="ppo_train",
                character=character,
                failure_saves=f_saves,
                fdr_prob=fdr_prob,
                seed_rng=2000 + it * 97,
            )
            r_s = time.perf_counter() - t_r
            packed_tr = res["packed_transitions"]
            n_steps = int(packed_tr["g_num"].shape[0]) if packed_tr else 0
            print(
                f"[Rollout Iter {it}] {len(res['summaries'])} fresh runs | {n_steps} steps in {r_s:.1f}s "
                f"({n_steps / max(1.0, r_s):.0f} steps/s) | +{len(res['new_failure_saves'])} FDR",
                flush=True,
            )
            summarize_runs(res["summaries"], f"{run_tag.upper()}-IT{it} TRAIN {stage.upper()}")
            if res["new_failure_saves"]:
                _store_fdr_saves(res["new_failure_saves"], it * 80)

            n_sil_added = sil_buf.ingest(packed_tr)
            if n_sil_added > 0:
                print(
                    f"[SIL Iter {it}] +{n_sil_added} elite steps -> total={sil_buf.size} (victory_steps={sil_buf.win_steps})",
                    flush=True,
                )

            # v6.04 Light Label-Only Fading 12-iter Curse-First / 1st-Strike / Basic-Equal Removal Teaching
            rem_teach_coef = 0.008 * max(0.0, 1.0 - (it - 1) / 12.0)
            metrics = train_ppo_with_kl_stop(
                model=model,
                packed_tr=packed_tr,
                device=device,
                use_bf16=use_bf16,
                epochs=3,
                batch_size=batch_size,
                lr=cur_lr,
                clip_eps=0.2,
                ent_coef=0.010,
                kl_coef=0.012,
                target_kl=0.016,
                combat_target_ent=0.30,
                combat_ent_weight=0.14,
                sil_buf=sil_buf,
                sil_weight=0.02,
                ema_model=ema_model,
                ema_decay=0.9985,
                rem_teach_coef=rem_teach_coef,
            )
            print(f"[{device.type.upper()} V6 PPO Iter {it}] {json.dumps(metrics, ensure_ascii=False)}", flush=True)
            del packed_tr, res
            gc.collect()

            # Adaptive LR from Schulman approx_kl + v6.04 smooth annealing to lock in peak precision
            lr_floor = 1.0e-5 if it <= 16 else (9.0e-6 if it <= 32 else 7.5e-6)
            lr_cap = 2.2e-5 if it <= 16 else (1.6e-5 if it <= 32 else 1.2e-5)
            if metrics["kl_stopped"] or metrics["approx_kl"] > 0.019:
                cur_lr = max(lr_floor, cur_lr * 0.80)
            elif metrics["approx_kl"] < 0.006:
                cur_lr = min(lr_cap, cur_lr * 1.08)
            cur_lr = max(lr_floor, min(lr_cap, cur_lr))

            ema_sd_cpu = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
            save_v4_checkpoint(
                latest_ckpt,
                model,
                vocab,
                extra={"stage": stage, "iter": it, "metrics": metrics, "ema_state_dict": ema_sd_cpu},
            )
            do_eval = (it % eval_every == 0) or (it == iters)
            if do_eval or it % 4 == 0:
                sil_buf.save()
            dirty_since_hf_push = True

            # Strict No-SL Held-Out Eval using EMA weights (v6.0 smooth greedy evaluation!)
            eval_rec: dict[str, Any] = {"iter": it, "stage": stage, "metrics": metrics}
            if do_eval:
                if train_pool is not None:
                    train_pool.__exit__(None, None, None)
                    train_pool = None
                    gc.collect()
                t_e = time.perf_counter()
                eval_workers = max(2, min(4, num_workers))
                with MultiProcSts2Pool(
                    num_workers=eval_workers,
                    envs_per_worker=envs_per_worker,
                    meta=meta,
                    vocab=vocab,
                    dll_path=dll_path,
                    allow_debug=False,
                ) as eval_pool:
                    e_res = eval_pool.run_batch(
                        jobs=eval_jobs,
                        gpu_batch_fn=make_gpu_fn(deterministic=True, use_ema=True),
                        record_transitions=False,
                        mode="eval",
                        character=character,
                        seed_rng=9000 + it,
                    )
                e_s = time.perf_counter() - t_e
                print(f"[V6 PPO{it} EMA Eval] {len(e_res['summaries'])} held-out runs in {e_s:.1f}s", flush=True)
                sa0 = summarize_runs([s for s in e_res["summaries"] if s["ascension"] == 0], f"{run_tag.upper()} PPO{it} HELD-OUT A0 (Strict No-SL)")
                sa10 = summarize_runs([s for s in e_res["summaries"] if s["ascension"] == 10], f"{run_tag.upper()} PPO{it} HELD-OUT A10 (Strict No-SL)")

                if not fdr_enabled and sa0["act2_pct"] >= 15.0:
                    fdr_enabled = True
                    print(f"[FDR] Unlocked Adaptive FDR (Held-Out A0 Act2={sa0['act2_pct']}% >= 15%)!", flush=True)

                sc = _eval_score(sa0, sa10)
                if sa0["avg_floor"] < 1.0:
                    gated = "eval_infra_glitch_ignored"
                    print(f"[WARN] Ignoring abnormal infra-glitch eval (avg_floor={sa0['avg_floor']})", flush=True)
                elif sc >= best_score:
                    best_score = sc
                    # Save EMA weights directly as best_ckpt's `state_dict` so diagnose/export/warm-start use EMA seamlessly!
                    save_v4_checkpoint(best_ckpt, ema_model, vocab, extra={"stage": stage, "iter": it, "score": sc, "a0": sa0, "a10": sa10, "is_ema": True})
                    gated = "new_best"
                elif best_ckpt.exists() and best_score > 300.0 and sc < 0.50 * best_score and sa0["act2_pct"] < 60.0:
                    # Catastrophic-eval safety net: roll back both raw & EMA to best_ckpt and damp LR
                    rb = torch.load(best_ckpt, map_location=device, weights_only=True)
                    load_v4_state_dict_compat(model, rb["state_dict"])
                    load_v4_state_dict_compat(ema_model, rb["state_dict"])
                    model.eval()
                    ema_model.eval()
                    cur_lr = max(1.2e-5, cur_lr * 0.70)
                    ema_sd_cpu = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
                    save_v4_checkpoint(
                        latest_ckpt,
                        model,
                        vocab,
                        extra={"stage": stage, "iter": it, "metrics": metrics, "rollback": True, "ema_state_dict": ema_sd_cpu},
                    )
                    gated = "rollback_to_best"
                    print(
                        f"[ROLLBACK] Catastrophic drop detected (score={sc:.2f}, act2={sa0['act2_pct']}%) -> restored {best_ckpt.name}, lr={cur_lr:.6f}",
                        flush=True,
                    )
                else:
                    gated = "kept"
                print(f"[V4 Gating Iter {it}] score={sc:.2f} (best={best_score:.2f}) -> {gated}", flush=True)
                eval_rec.update({"gated": gated, "score": round(sc, 2), "a0": sa0, "a10": sa10})
                with hist_p.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(eval_rec, ensure_ascii=False) + "\n")

            state_p.write_text(
                json.dumps(
                    {
                        "last_iter": it,
                        "best_score": round(best_score, 4),
                        "cur_lr": cur_lr,
                        "fdr_enabled": fdr_enabled,
                        "stage": stage,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            last_iter_done = it
            iter_s = time.perf_counter() - iter_t0

            # Push to HF Private Repo on evals or every hf_push_every iters
            if hf_repo and (do_eval or (hf_push_every > 0 and it % hf_push_every == 0)):
                ok = sync_push_run_state(
                    hf_repo,
                    run_tag,
                    stage,
                    out_dir,
                    fdr_dir=fdr_dir,
                    include_fdr=do_eval,
                    token=hf_token,
                    commit_msg=f"{run_tag}_{stage} iter {it} (best={best_score:.2f})",
                )
                if ok:
                    dirty_since_hf_push = False

            if on_iter_done is not None:
                keep_going = on_iter_done(it, iter_s, do_eval, eval_rec)
                if not keep_going:
                    break
    finally:
        if train_pool is not None:
            train_pool.__exit__(None, None, None)

    # Final SIL save + HF sync on graceful exit (Ctrl+C / max_minutes / completion)
    sil_buf.save()
    if hf_repo and dirty_since_hf_push:
        sync_push_run_state(
            hf_repo,
            run_tag,
            stage,
            out_dir,
            fdr_dir=fdr_dir,
            include_fdr=True,
            token=hf_token,
            commit_msg=f"{run_tag}_{stage} final iter {last_iter_done} (best={best_score:.2f})",
        )

    return {
        "stage": stage,
        "run_tag": run_tag,
        "last_iter": last_iter_done,
        "best_score": round(best_score, 2),
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
    }
