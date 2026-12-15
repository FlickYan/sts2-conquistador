"""Brain v10 Ascension Ladder Trainer (new-character training with progressive A0 -> A10 curriculum).

Design (from the STS2 source audit of every ascension level):
  - A0..A6 is a near-flat economy/attrition plateau, A7 halves rare card odds, A8 +7.6% enemy HP,
    A9 +16% enemy damage & +36% enemy scaling buffs (the real cliff), A10 adds a second Act 3 boss.
  - So the ladder is S0 (A0) -> S1 (A1-A3) -> S2 (A4-A6) -> S3 (A7-A8) -> S4 (A9) -> S5 (A10),
    promoting only when the stage's target ascension passes a strict No-SL held-out win-rate gate,
    with ~20% rehearsal games from the previous stage to prevent forgetting.
  - Draft/archetype learning happens at <=A6 where rare cards are 2x more frequent than A7+.

Warm-start policy for a NEW character:
  - Reuse the shared entity trunk + combat actor/critic (general combat sense), but RE-INITIALIZE
    macro_actor / macro_critic / aux_head so no draft/shop/path bias from the previous character leaks in.
  - Rarity-free draft features (copies-in-deck, already-owned, off-class) in act_v5; legacy rarity
    shaping disabled (`v10_ladder` mode keeps only the hallway potion discipline).
  - Same-seed Best-of-K groups (GRPO, exact ep_id grouping) + victory-only SIL + per-stage FDR.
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
from torch.distributions import Categorical

from . import ppo_trainer
from .card_semantics import CardSemantics, archetype_matrix_from_config, attach_semantics_to_model
from .entity_model_v7 import Sts2UnifiedEntityAgentV7, load_v7_checkpoint, save_v7_checkpoint
from .entity_vocab import ACTION_TYPE_TO_IDX
from .hf_sync import sync_pull_init_ckpt, sync_pull_run_state, sync_push_run_state
from .metadata import GameMetadata
from .mp_pool import MultiProcSts2Pool
from .ppo_trainer import EliteSilBuffer, compute_behaviour_probs, detect_device, packed_np_to_torch_obs, summarize_runs
from .v7_trainer import v7_gpu_ppo_update

# (name, {ascension: weight}, target ascension, promotion gate WR% on target, soft_gate=(wr, act3, act2), card_reward eps)
# v10.3 Progressive Rhythm: S0 mixes 30% A2-A3 probes (same 2x rare odds, tougher Elites/Bosses that punish
# low-tier Slice bloat early!) with realistic progressive gates so the ladder advances smoothly A0 -> A10.
LADDER_STAGES: tuple[dict[str, Any], ...] = (
    {"name": "S0", "mix": {0: 0.70, 2: 0.15, 3: 0.15}, "target": 0, "gate": 15.0, "soft_gate": (5.0, 12.0, 65.0), "card_eps": 0.10},
    {"name": "S1", "mix": {1: 1.0, 2: 1.0, 3: 1.0}, "target": 3, "gate": 15.0, "soft_gate": (5.0, 12.0, 60.0), "card_eps": 0.10},
    {"name": "S2", "mix": {4: 1.0, 5: 1.0, 6: 1.0}, "target": 6, "gate": 12.0, "soft_gate": (4.0, 10.0, 55.0), "card_eps": 0.08},
    {"name": "S3", "mix": {7: 1.0, 8: 1.0}, "target": 8, "gate": 10.0, "soft_gate": (3.0, 8.0, 45.0), "card_eps": 0.07},
    {"name": "S4", "mix": {9: 1.0}, "target": 9, "gate": 8.0, "soft_gate": (2.5, 6.0, 35.0), "card_eps": 0.06},
    {"name": "S5", "mix": {10: 1.0}, "target": 10, "gate": None, "soft_gate": None, "card_eps": 0.05},
)

SILENT_DRAFT_KEY_CARDS: tuple[str, ...] = (
    "CARD.NOXIOUS_FUMES", "CARD.DEADLY_POISON", "CARD.BOUNCING_FLASK", "CARD.CORROSIVE_WAVE",
    "CARD.BLADE_DANCE", "CARD.CLOAK_AND_DAGGER", "CARD.ACCURACY", "CARD.INFINITE_BLADES",
    "CARD.AFTERIMAGE", "CARD.ACROBATICS", "CARD.PREPARED", "CARD.TACTICIAN", "CARD.REFLEX",
    "CARD.WELL_LAID_PLANS", "CARD.FOOTWORK", "CARD.BACKFLIP", "CARD.LEG_SWEEP", "CARD.BLUR",
    "CARD.PIERCING_WAIL", "CARD.MALAISE", "CARD.ADRENALINE", "CARD.BURST", "CARD.DAGGER_THROW",
)

# High-Ascension Silent archetype exploration weights (de-emphasize fragile low-Asc shiv/frontload bias;
# prioritize scaling/defensive/draw engines that actually survive & win at A7-A10).
SILENT_ARCH_WEIGHTS: dict[str, float] = {
    "poison": 2.2,
    "dex_block": 2.2,
    "discard_cycle": 2.0,
    "sly_skills": 1.8,
    "weak_burst": 0.5,
    "shiv": 0.5,
}

# Training-ONLY Floor-1 high-Ascension Silent engine seed packages (comma-separated 2-card synergies;
# NEVER used in eval) so both combat & macro heads experience complete Act 2/3 Boss-beating engines
# (Poison+Mirage, Flask+Accelerant, Footwork+Backflip, Afterimage+Adrenaline, Acrobatics+Tactician, etc.).
SILENT_FLOOR1_ENGINE_SEEDS: tuple[tuple[str, float], ...] = (
    ("CARD.AFTERIMAGE,CARD.ADRENALINE", 1.6),
    ("CARD.FOOTWORK,CARD.BACKFLIP", 1.5),
    ("CARD.ACROBATICS,CARD.TACTICIAN", 1.5),
    ("CARD.NOXIOUS_FUMES,CARD.MIRAGE", 1.4),
    ("CARD.BOUNCING_FLASK,CARD.ACCELERANT", 1.4),
    ("CARD.TOOLS_OF_THE_TRADE,CARD.CALCULATED_GAMBLE", 1.4),
    ("CARD.BLUR,CARD.LEG_SWEEP", 1.3),
    ("CARD.MALAISE,CARD.PIERCING_WAIL", 1.3),
    ("CARD.WRAITH_FORM,CARD.WELL_LAID_PLANS", 1.2),
    ("CARD.MASTER_PLANNER,CARD.HAND_TRICK", 1.2),
    ("CARD.HAZE,CARD.OUTBREAK", 1.1),
    ("CARD.SERPENT_FORM,CARD.BURST", 1.1),
)


def _sample_distinct_weighted(rng: random.Random, items: list[int], weights: list[float], k: int) -> list[int]:
    """Sample `k` distinct items without replacement proportional to `weights`."""
    pool_i = list(items)
    pool_w = [max(1e-6, float(w)) for w in weights]
    out: list[int] = []
    for _ in range(min(k, len(pool_i))):
        chosen = rng.choices(pool_i, weights=pool_w, k=1)[0]
        idx = pool_i.index(chosen)
        out.append(pool_i.pop(idx))
        pool_w.pop(idx)
    return out


def build_low_frontload_mask(sem: CardSemantics | None, card_vocab: dict[str, int]) -> np.ndarray:
    """Identify low-boss pure-frontload filler cards from LLM semantics (character-agnostic)."""
    n_vocab = max(card_vocab.values(), default=0) + 1
    mask = np.zeros(n_vocab, dtype=bool)
    if sem is None:
        return mask
    for cid, vid in card_vocab.items():
        if not (0 <= vid < n_vocab):
            continue
        rec = sem.cards.get(cid)
        if not rec:
            continue
        roles = rec.get("roles") or {}
        fl = float(roles.get("frontload_damage", 0.0))
        sc = float(roles.get("scaling", 0.0))
        blk = float(roles.get("block", 0.0))
        drw = float(roles.get("draw_cycle", 0.0))
        boss = float(roles.get("boss_value", 0.0))
        if fl >= 0.35 and boss <= 0.30 and sc < 0.20 and blk < 0.20 and drw < 0.20:
            mask[vid] = True
    return mask


def build_arch_winner_imitation_weights(
    packed_tr: dict[str, Any],
    summaries: list[dict[str, Any]],
    min_floor: int = 26,
    min_margin: int = 3,
    low_frontload_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Compute per-step macro imitation weights for same-seed archetype-guided winners (v10.1 SKIP-free).

    Bypasses PPO's importance-sampling dead-zone (ratio ~ 0.004 when a collapsed card is explored):
    whenever an archetype-guided twin (`explore_arch > 0`) beats the best plain-policy twin on the
    EXACT same seed by >= `min_margin` floors (reaching >= `min_floor`, i.e. late Act 2 / Act 3) or wins,
    ONLY its active deck-building picks (`select_card_reward`, `buy_card`, `buy_relic`, `remove_card`)
    receive cross-entropy distillation weight — strictly EXCLUDING `skip_card_reward` and `leave_room`
    so distillation never inflates skip_pct or suppresses scaling cards!
    """
    n_steps = int(packed_tr["g_num"].shape[0])
    out = np.zeros(n_steps, dtype=np.float32)
    if n_steps == 0 or "ep_id" not in packed_tr:
        return out, 0

    by_gid: dict[int, list[dict[str, Any]]] = {}
    for s in summaries:
        pgid = int(s.get("pair_gid", 0))
        if pgid > 0:
            by_gid.setdefault(pgid, []).append(s)

    win_ep_w: dict[int, float] = {}
    for g_sums in by_gid.values():
        plain = [s for s in g_sums if int(s.get("explore_arch", 0)) == 0]
        guided = [s for s in g_sums if int(s.get("explore_arch", 0)) > 0]
        if not guided:
            continue
        plain_best_fl = max((int(s.get("total_floor", 0)) for s in plain), default=0)
        plain_won = any(bool(s.get("victory", False)) for s in plain)
        for s in guided:
            eid = int(s.get("ep_id", 0))
            if eid <= 0:
                continue
            fl = int(s.get("total_floor", 0))
            won = bool(s.get("victory", False))
            if won:
                win_ep_w[eid] = 2.5 if not plain_won else 1.5
            elif fl >= 34 and fl >= plain_best_fl + 1:
                # Cleared Act 2 Boss into Act 3 and beat plain twin -> high-value scaling blueprint!
                win_ep_w[eid] = 2.0
            elif fl >= min_floor and fl >= plain_best_fl + min_margin:
                win_ep_w[eid] = min(1.5, 0.5 + 0.08 * (fl - plain_best_fl))

    if not win_ep_w:
        return out, 0

    ep_ids = packed_tr["ep_id"]
    g_num = packed_tr["g_num"]
    a_arr = packed_tr["a"]
    ar = np.arange(n_steps)
    chosen_atype = packed_tr["act_types"][ar, a_arr]
    active_pick_types = (
        ACTION_TYPE_TO_IDX["select_card_reward"],
        ACTION_TYPE_TO_IDX["buy_relic"],
        ACTION_TYPE_TO_IDX["remove_card"],
    )
    is_buy_card_early = (chosen_atype == ACTION_TYPE_TO_IDX["buy_card"]) & (g_num[:, 10] < (25.0 / 45.0))
    is_active_pick = np.isin(chosen_atype, active_pick_types) | is_buy_card_early
    # Suppress imitating low-boss pure-frontload filler picks once Act 1 frontload is solved (act>=2 or deck>=18)
    if low_frontload_mask is not None and "act_ent_ids" in packed_tr:
        chosen_eid = np.clip(packed_tr["act_ent_ids"][ar, a_arr], 0, len(low_frontload_mask) - 1)
        is_card_pick = np.isin(chosen_atype, (ACTION_TYPE_TO_IDX["select_card_reward"], ACTION_TYPE_TO_IDX["buy_card"]))
        is_late_frontload = is_card_pick & low_frontload_mask[chosen_eid] & ((g_num[:, 4] >= 0.55) | (g_num[:, 10] >= (18.0 / 45.0)))
        is_active_pick = is_active_pick & (~is_late_frontload)
    # Also preserve disciplined Act 2/3 skipping when deck is already >=22 cards (never Act 1!)
    is_lean_a23_skip = (
        (chosen_atype == ACTION_TYPE_TO_IDX["skip_card_reward"])
        & (g_num[:, 4] >= 0.55)
        & (g_num[:, 10] >= (22.0 / 45.0))
    )
    for eid, w in win_ep_w.items():
        m_pick = (ep_ids == eid) & is_active_pick
        if m_pick.any():
            out[m_pick] = float(w)
        m_skip = (ep_ids == eid) & is_lean_a23_skip
        if m_skip.any():
            out[m_skip] = float(w)
    return out, len(win_ep_w)


def stage_job_mix(stage_idx: int, rehearsal: float = 0.20) -> list[tuple[int, float]]:
    """Normalized [(ascension, prob)] for a ladder stage, with `rehearsal` share from the previous stage."""
    cur = LADDER_STAGES[stage_idx]["mix"]
    tot_c = sum(cur.values())
    out: dict[int, float] = {a: (w / tot_c) * (1.0 - (rehearsal if stage_idx > 0 else 0.0)) for a, w in cur.items()}
    if stage_idx > 0 and rehearsal > 0.0:
        prev = LADDER_STAGES[stage_idx - 1]["mix"]
        tot_p = sum(prev.values())
        for a, w in prev.items():
            out[a] = out.get(a, 0.0) + (w / tot_p) * rehearsal
    return sorted(out.items())


def reinit_macro_heads(model: Sts2UnifiedEntityAgentV7, act_v5_gate: float = 0.5) -> None:
    """Fresh-initialize macro_actor / macro_critic / aux_head (keeps trunk + combat heads intact)."""
    fresh = Sts2UnifiedEntityAgentV7(
        vocab_sizes=model.vocab_sizes,
        d_model=model.d_model,
        n_heads=model.n_heads,
        n_layers=model.n_layers,
        ff_dim=model.ff_dim,
        card_sem_dim=int(getattr(model, "card_sem_dim", 0) or 0),
    )
    dev = next(model.parameters()).device
    for name in ("macro_actor", "macro_critic", "aux_head"):
        getattr(model, name).load_state_dict(getattr(fresh, name).state_dict())
    with torch.no_grad():
        if hasattr(model.macro_actor, "act_v5_gate"):
            model.macro_actor.act_v5_gate.fill_(float(act_v5_gate))
    model.to(dev)


def compute_v10_behaviour_probs(
    logits: torch.Tensor,
    g_num: torch.Tensor,
    act_types: torch.Tensor,
    act_mask: torch.Tensor,
    explore_arch: torch.Tensor | None = None,
    arch_aff: torch.Tensor | None = None,
    act_eids: torch.Tensor | None = None,
    arch_eps: float = 0.35,
    arch_beta: float = 6.0,
    arch_skip_score: float = 0.45,
    low_frontload_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """v10 behaviour policy: standard `compute_behaviour_probs`, plus v9.07 archetype-consistent
    exploration on `card_reward` steps when an episode carries a non-zero `explore_arch` goal."""
    beh_p, beh_logp = compute_behaviour_probs(logits, g_num, act_types, act_mask)
    if explore_arch is None or arch_aff is None or act_eids is None:
        return beh_p, beh_logp
    goal = explore_arch.to(device=logits.device, dtype=torch.long)
    mask_f = act_mask.float()
    has_choice = mask_f.sum(dim=-1) > 1.5
    is_card = g_num[:, 30] > 0.5
    has_goal = (goal > 0) & is_card & has_choice
    if not bool(has_goal.any()):
        return beh_p, beh_logp

    pi = torch.softmax(logits.masked_fill(~act_mask, -1e9), dim=-1) * mask_f
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    n_vocab, n_arch = int(arch_aff.shape[0]), int(arch_aff.shape[1])
    col = (goal - 1).clamp(0, n_arch - 1).unsqueeze(1).expand_as(act_eids)
    aff = arch_aff[act_eids.clamp(0, n_vocab - 1), col]
    is_pick = act_types == ACTION_TYPE_TO_IDX["select_card_reward"]
    is_skip = act_types == ACTION_TYPE_TO_IDX["skip_card_reward"]
    # Deck-size-aware skip threshold: draft freely in early Act 1 (deck <= 18),
    # then smoothly raise skip bar so Act 2/3 decks stay lean (~22-28 cards) and
    # only add genuinely high-synergy archetype/engine cards.
    deck_sz = g_num[:, 10].unsqueeze(1) * 45.0
    skip_bar = (float(arch_skip_score) + 0.035 * torch.relu(deck_sz - 18.0)).clamp(max=0.88)
    eff_aff = aff
    if low_frontload_mask is not None:
        is_low_fl = low_frontload_mask[act_eids.clamp(0, int(low_frontload_mask.shape[0]) - 1)]
        past_early = ((g_num[:, 4] >= 0.55) | (g_num[:, 10] >= (18.0 / 45.0))).unsqueeze(1)
        eff_aff = torch.where(is_low_fl & past_early, (aff - 0.35).clamp(min=0.0), aff)
    score = torch.where(is_pick, eff_aff, torch.where(is_skip, skip_bar.expand_as(eff_aff), torch.zeros_like(eff_aff)))
    prior = torch.softmax((float(arch_beta) * score).masked_fill(~act_mask, -1e9), dim=-1) * mask_f
    prior = prior / prior.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    ae = float(arch_eps)
    arch_p = (1.0 - ae) * pi + ae * prior
    arch_p = arch_p * mask_f
    arch_p = arch_p / arch_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    out_p = torch.where(has_goal.unsqueeze(-1), arch_p, beh_p)
    out_logp = torch.log(out_p.clamp(min=1e-8))
    return out_p, out_logp


def stage_score(s: dict[str, Any]) -> float:
    if not s or int(s.get("runs", 0)) <= 0:
        return 0.0
    return s["win_rate_pct"] * 100.0 + s["act3_pct"] * 8.0 + s["act2_pct"] * 1.5 + s["avg_floor"] * 2.0


def a10_score(s: dict[str, Any]) -> float:
    if not s or int(s.get("runs", 0)) <= 0:
        return 0.0
    return s["win_rate_pct"] * 120.0 + s["act3_pct"] * 15.0 + s["act2_pct"] * 3.0 + s["avg_floor"] * 2.0


def run_v10_ladder(
    meta_path: Path,
    out_dir: Path,
    fdr_dir: Path,
    dll_path: Path | None = None,
    init_v7_ckpt: str = "runs/ckpts_v9_05b_arena_a10/v9_05b_arena_latest.pt",
    character: str = "Silent",
    iters: int = 150,
    games_per_iter: int = 480,
    group_k: int = 4,
    rehearsal: float = 0.20,
    fdr_ratio: float = 0.15,
    eval_every: int = 3,
    eval_target_games: int = 150,
    eval_a0_games: int = 50,
    eval_a10_games: int = 100,
    min_stage_iters: int = 4,
    num_workers: int = 12,
    envs_per_worker: int = 8,
    batch_size: int = 512,
    ppo_epochs: int = 2,
    ema_decay: float = 0.996,
    optimizer_type: str = "muon",
    run_tag: str = "v10_silent",
    stage_tag: str = "ladder",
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
    sem_lr_mult: float = 15.0,
    arch_seed_prob: float = 0.0,
    arch_imit_coef: float = 0.0,
    keep_macro_heads: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fdr_dir.mkdir(parents=True, exist_ok=True)
    device, use_bf16 = detect_device(device_req)
    meta = GameMetadata(meta_path)
    char_lc = character.lower()
    ppo_trainer.DRAFT_KEY_CARDS = SILENT_DRAFT_KEY_CARDS if char_lc == "silent" else ppo_trainer.DRAFT_KEY_CARDS

    if hf_repo:
        sync_pull_run_state(hf_repo, run_tag, stage_tag, out_dir, fdr_dir=fdr_dir, token=hf_token)

    state_p = out_dir / f"{run_tag}_state.json"
    latest_ckpt = out_dir / f"{run_tag}_latest.pt"
    best_ckpt = out_dir / f"{run_tag}_best.pt"
    best_a10_ckpt = out_dir / f"{run_tag}_best_a10.pt"
    hist_p = out_dir / f"sprint_{run_tag}_history.jsonl"
    sil_buf = EliteSilBuffer(out_dir / f"{run_tag}_sil_buffer.npz", max_steps=28000)

    def _set_eps(stage_idx: int) -> None:
        ppo_trainer.BEHAVIOUR_EPS_OVERRIDE = {
            "card_reward": float(LADDER_STAGES[stage_idx]["card_eps"]),
            "shop": 0.05,
            "map": 0.03,
            "event": 0.04,
            "rest": 0.03,
            "card_select": 0.02,
        }

    arch_state: dict[str, Any] = {"names": [], "aff": None, "low_fl_np": None, "low_fl_t": None}

    def _make_gpu_fn(net: Any, deterministic: bool, cur_arch_eps: float = arch_eps):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = net(batch)
                logits_f = logits.float()
                if deterministic:
                    aids_t = logits_f.argmax(dim=-1)
                    logps_t = Categorical(logits=logits_f).log_prob(aids_t)
                else:
                    ea_raw = packed_obs.get("explore_arch")
                    ea_t = torch.as_tensor(ea_raw, dtype=torch.long, device=device) if ea_raw is not None else None
                    beh_p, beh_logp = compute_v10_behaviour_probs(
                        logits_f,
                        batch["g_num"],
                        batch["act_types"],
                        batch["act_mask"],
                        explore_arch=ea_t,
                        arch_aff=arch_state["aff"],
                        act_eids=batch["act_ent_ids"],
                        arch_eps=cur_arch_eps,
                        arch_beta=arch_beta,
                        arch_skip_score=arch_skip_score,
                        low_frontload_mask=arch_state["low_fl_t"],
                    )
                    aids_t = Categorical(probs=beh_p).sample()
                    logps_t = beh_logp.gather(1, aids_t.unsqueeze(-1)).squeeze(-1)
                packed_out = torch.stack([aids_t.float(), logps_t, vals.float()], dim=0).cpu().tolist()
            return [int(x) for x in packed_out[0]], packed_out[1], packed_out[2]
        return _fn

    def _eval_jobs(stage_idx: int) -> list[tuple[str, int]]:
        tgt = int(LADDER_STAGES[stage_idx]["target"])
        counts: dict[int, int] = {tgt: eval_target_games}
        if tgt != 0:
            counts[0] = max(counts.get(0, 0), eval_a0_games)
        if tgt != 10:
            counts[10] = max(counts.get(10, 0), eval_a10_games)
        else:
            counts[10] = max(counts[10], 200)
        return [(f"{char_lc[:3]}_ho_a{a:02d}_{i + 1:04d}", a) for a, n in sorted(counts.items()) for i in range(n)]

    def _load_fdr(limit: int = 240) -> list[str]:
        out: list[str] = []
        for f in sorted(fdr_dir.glob("*.json"))[:limit]:
            try:
                out.append(f.read_text(encoding="utf-8"))
            except Exception:
                pass
        return out

    def _store_fdr(saves: list[str], offset: int) -> None:
        for i, sv in enumerate(saves[:80]):
            (fdr_dir / f"fdr_{(offset + i) % 320:04d}.json").write_text(sv, encoding="utf-8")

    def _write_state(st: dict[str, Any]) -> None:
        state_p.write_text(json.dumps(st, indent=2), encoding="utf-8")

    def _run_eval(net: Any, stage_idx: int, it: int, tag: str) -> dict[int, dict[str, Any]]:
        jobs = _eval_jobs(stage_idx)
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev = epool.run_batch(jobs, _make_gpu_fn(net, deterministic=True), record_transitions=False, mode="eval", character=character, seed_rng=99900 + it)
        res: dict[int, dict[str, Any]] = {}
        for a in sorted({j[1] for j in jobs}):
            res[a] = summarize_runs([s for s in ev["summaries"] if s["ascension"] == a], f"{run_tag.upper()} {tag} HELD-OUT A{a} (Strict No-SL)")
        return res

    # ---------------- Init / Resume ----------------
    def _maybe_attach_semantics(m: Sts2UnifiedEntityAgentV7, em: Sts2UnifiedEntityAgentV7 | None, card_vocab: dict[str, int]) -> CardSemantics | None:
        if not semantics_path:
            return None
        if attach_semantics:
            sem_obj, info = attach_semantics_to_model(m, card_vocab, semantics_path, character=character)
            if em is not None:
                attach_semantics_to_model(em, card_vocab, semantics_path, character=character)
            print(f"[V10 SEMANTICS] {info}", flush=True)
            return sem_obj
        return CardSemantics.load(semantics_path)

    st: dict[str, Any]
    sem_loaded: CardSemantics | None = None
    if state_p.exists() and latest_ckpt.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        model, vocab, payload = load_v7_checkpoint(latest_ckpt, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in payload:
            ema_model.load_state_dict(payload["ema_state_dict"])
        sem_loaded = _maybe_attach_semantics(model, ema_model, vocab.cards)
        print(f"[V10 RESUME] {run_tag} iter={st['last_iter']} stage={LADDER_STAGES[st['stage_idx']]['name']} best_stage={st.get('best_stage_score')}", flush=True)
    else:
        init_p = Path(init_v7_ckpt)
        if not init_p.exists() and hf_repo:
            dl = sync_pull_init_ckpt(hf_repo, init_v7_ckpt, out_dir / "v10_init.pt", token=hf_token)
            if dl is not None:
                init_p = Path(dl)
        model, vocab, payload = load_v7_checkpoint(init_p, device)
        if "ema_state_dict" in payload:
            model.load_state_dict(payload["ema_state_dict"])
        if not keep_macro_heads:
            reinit_macro_heads(model)
        sem_loaded = _maybe_attach_semantics(model, None, vocab.cards)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        print(
            f"[V10 INIT] {init_p.name} -> {'ALL heads kept (same-character Round 2)' if keep_macro_heads else 'trunk+combat kept, macro_actor/macro_critic/aux_head RE-INITIALIZED'} for {character}",
            flush=True,
        )
        _set_eps(0)
        ev0 = _run_eval(ema_model, 0, 0, "INIT0")
        st = {
            "last_iter": 0,
            "stage_idx": 0,
            "stage_start_iter": 1,
            "gate_hits": 0,
            "best_stage_score": stage_score(ev0[0]),
            "best_a10_score": a10_score(ev0.get(10, {})),
            "stage_history": [],
        }
        save_v7_checkpoint(latest_ckpt, model, vocab, extra={"iter": 0, "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}})
        save_v7_checkpoint(best_ckpt, ema_model, vocab, extra={"iter": 0, "stage": "S0"})
        save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra={"iter": 0, "stage": "S0"})
        _write_state(st)
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"iter": 0, "stage": "S0", "status": "init", "eval": {str(k): v for k, v in ev0.items()}}) + "\n")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage_tag, out_dir, fdr_dir=fdr_dir, include_fdr=False, token=hf_token)

    low_fl_np = build_low_frontload_mask(sem_loaded, vocab.cards)
    if low_fl_np.any():
        arch_state["low_fl_np"] = low_fl_np
        arch_state["low_fl_t"] = torch.as_tensor(low_fl_np, dtype=torch.bool, device=device)
        print(f"[V10 ANTI-BLOAT] semantic low-boss frontload cards flagged: {int(low_fl_np.sum())}", flush=True)

    if arch_explore_frac > 0.0:
        if sem_loaded is not None and sem_loaded.archetype_names(character):
            a_names, a_mat = sem_loaded.arch_matrix(vocab.cards, character)
            a_src = f"semantics({sem_loaded.model_name})"
        else:
            a_names, a_mat = archetype_matrix_from_config(vocab.cards, character, archetypes_path or None)
            a_src = "config(core_cards)"
        if a_names:
            arch_state["names"] = a_names
            arch_state["aff"] = torch.as_tensor(a_mat, dtype=torch.float32, device=device)
            if char_lc == "silent":
                arch_state["weights"] = [SILENT_ARCH_WEIGHTS.get(nm, 1.0) for nm in a_names]
            else:
                arch_state["weights"] = [1.0 for _ in a_names]
            print(
                f"[V10 ARCH-EXPLORE] source={a_src} frac={arch_explore_frac:.2f} eps={arch_eps:.2f} "
                f"beta={arch_beta:.1f} skip={arch_skip_score:.2f} seed_prob={arch_seed_prob:.2f} "
                f"imit={arch_imit_coef:.3f} sem_lr_mult={sem_lr_mult:.1f} "
                f"weights={dict(zip(a_names, arch_state['weights']))}",
                flush=True,
            )

    seed_cids: list[str] = []
    seed_wts: list[float] = []
    if arch_seed_prob > 0.0 and char_lc == "silent":
        for pkg, w in SILENT_FLOOR1_ENGINE_SEEDS:
            parts = [x.strip() for x in pkg.split(",") if x.strip()]
            if parts and all(c in vocab.cards for c in parts):
                seed_cids.append(pkg)
                seed_wts.append(w)

    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)

    train_pool = MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=True)
    train_pool.__enter__()
    try:
        for it in range(int(st["last_iter"]) + 1, iters + 1):
            s_idx = int(st["stage_idx"])
            stage = LADDER_STAGES[s_idx]
            _set_eps(s_idx)
            cur_lr = 2.4e-5 if s_idx <= 1 else (1.8e-5 if s_idx <= 3 else 1.2e-5)
            mix = stage_job_mix(s_idx, rehearsal)
            ascs = [a for a, _ in mix]
            wts = [w for _, w in mix]

            rng = random.Random(81000 + it * 1009)
            fdr_saves = _load_fdr()
            n_fdr = int(round(games_per_iter * fdr_ratio)) if fdr_saves else 0
            k_grp = max(2, int(group_k))
            n_groups = max(1, (games_per_iter - n_fdr) // k_grp)
            n_arch = len(arch_state["names"])
            n_arch_twins = int(round(arch_explore_frac * k_grp)) if n_arch > 0 else 0
            cur_arch_eps = max(0.20, float(arch_eps) * (1.0 - 0.08 * s_idx))
            arch_ids_all = list(range(1, n_arch + 1))
            arch_wts_all = list(arch_state.get("weights") or [1.0] * n_arch)
            jobs: list[tuple[Any, ...]] = []
            asc_cnt: dict[int, int] = {}
            n_seeded_groups = 0
            for g in range(n_groups):
                a_g = rng.choices(ascs, weights=wts, k=1)[0]
                asc_cnt[a_g] = asc_cnt.get(a_g, 0) + k_grp
                sd = f"{run_tag}_i{it}_a{a_g}_g{g:04d}_{rng.randint(1000, 9999)}"
                inj_cid = ""
                if arch_seed_prob > 0.0 and seed_cids and rng.random() < arch_seed_prob:
                    inj_cid = rng.choices(seed_cids, weights=seed_wts, k=1)[0]
                    n_seeded_groups += 1
                goals = [0] * k_grp
                if n_arch_twins > 0:
                    if inj_cid and arch_state["aff"] is not None:
                        parts = [x.strip() for x in inj_cid.split(",") if x.strip() in vocab.cards]
                        if parts:
                            row = sum(arch_state["aff"][vocab.cards[p]] for p in parts) / len(parts)
                            best = int(row.argmax().item()) + 1 if float(row.max().item()) > 0.0 else 0
                            goals[:n_arch_twins] = [best] * n_arch_twins
                    if all(x == 0 for x in goals):
                        sampled = _sample_distinct_weighted(rng, arch_ids_all, arch_wts_all, n_arch_twins)
                        goals[: len(sampled)] = sampled
                    rng.shuffle(goals)
                for tw in range(k_grp):
                    jobs.append((sd, a_g, g + 1, inj_cid, goals[tw]))
            for k in range(n_fdr):
                a_f = rng.choices(ascs, weights=wts, k=1)[0]
                jobs.append((f"{run_tag}_i{it}_fdr{a_f}_{k:04d}_{rng.randint(1000, 9999)}", a_f, 0, "", 0))

            t_r = time.perf_counter()
            roll = train_pool.run_batch(
                jobs,
                _make_gpu_fn(model, deterministic=False, cur_arch_eps=cur_arch_eps),
                record_transitions=True,
                mode="v10_ladder",
                character=character,
                failure_saves=fdr_saves,
                fdr_prob=0.90 if fdr_saves else 0.0,
                seed_rng=55000 + it * 17,
            )
            _store_fdr(roll.get("new_failure_saves") or [], offset=it * 24)
            sil_buf.ingest(roll["packed_transitions"])
            sums = roll["summaries"]
            n_imit_eps = 0
            if arch_imit_coef > 0.0 and n_arch_twins > 0:
                im_w, n_imit_eps = build_arch_winner_imitation_weights(
                    roll["packed_transitions"], sums, low_frontload_mask=arch_state["low_fl_np"]
                )
                roll["packed_transitions"]["arch_imit_w"] = im_w
            tr_stats = {}
            for a_v in sorted({s["ascension"] for s in sums}):
                sub = [s for s in sums if s["ascension"] == a_v]
                w = sum(1 for s in sub if s["victory"])
                tr_stats[f"A{a_v}"] = f"{w}/{len(sub)}({w * 100 / max(1, len(sub)):.1f}%)"
            arch_stats: dict[str, str] = {}
            if n_arch_twins > 0:
                for gid in sorted({int(s.get("explore_arch", 0)) for s in sums}):
                    sub = [s for s in sums if int(s.get("explore_arch", 0)) == gid]
                    nm = "none" if gid == 0 else arch_state["names"][gid - 1]
                    w_cnt = sum(1 for s in sub if s["victory"])
                    fl = sum(s["total_floor"] for s in sub) / max(1, len(sub))
                    arch_stats[nm] = f"{w_cnt}/{len(sub)}w,fl{fl:.1f}"

            ppo_stats = v7_gpu_ppo_update(
                model=model,
                packed_tr=roll["packed_transitions"],
                device=device,
                use_bf16=use_bf16,
                lr=cur_lr,
                epochs=ppo_epochs,
                batch_size=batch_size,
                ent_coef=0.02,
                ema_model=ema_model,
                ema_decay=ema_decay,
                sil_buf=sil_buf,
                sil_weight=0.10,
                rem_teach_coef=0.0,
                optimizer_type=optimizer_type,
                sem_lr_mult=sem_lr_mult if getattr(model, "card_sem_dim", 0) > 0 else 1.0,
                arch_imit_coef=arch_imit_coef,
            )
            print(
                f"[V10 ITER {it}/{iters} {stage['name']}] games={len(sums)} K={k_grp} fdr={n_fdr} "
                f"seeded={n_seeded_groups}/{n_groups} imit_eps={n_imit_eps} ({time.perf_counter() - t_r:.1f}s) "
                f"lr={cur_lr:.1e} card_eps={stage['card_eps']} | train_wins={tr_stats}"
                f"{f' | arch={arch_stats}' if arch_stats else ''} | ppo={json.dumps(ppo_stats)}",
                flush=True,
            )

            is_eval = (it % eval_every == 0) or (it == iters)
            status = ""
            if is_eval:
                train_pool.__exit__(None, None, None)
                t_ev = time.perf_counter()
                ev = _run_eval(ema_model, s_idx, it, f"IT{it:03d}-{stage['name']}")
                tgt = int(stage["target"])
                tgt_s = ev[tgt]
                sc = stage_score(tgt_s)
                status = "kept"
                if sc > float(st["best_stage_score"]):
                    st["best_stage_score"] = sc
                    status = "new_best"
                    save_v7_checkpoint(best_ckpt, ema_model, vocab, extra={"iter": it, "stage": stage["name"], "eval": {str(k): v for k, v in ev.items()}})
                    save_v7_checkpoint(out_dir / f"{run_tag}_best_{stage['name']}.pt", ema_model, vocab, extra={"iter": it, "stage": stage["name"]})
                a10_s = ev.get(10, {})
                if a10_s and a10_score(a10_s) > float(st["best_a10_score"]):
                    st["best_a10_score"] = a10_score(a10_s)
                    save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra={"iter": it, "stage": stage["name"], "a10": a10_s})

                # Promotion gate (v10.3): target WR >= gate on 2 consecutive evals (or >= gate+6 once),
                # OR soft_gate=(wr, act3, act2) met on 2 consecutive evals (after >= max(6, min_stage_iters) iters).
                gate = stage["gate"]
                soft_gate = stage.get("soft_gate")
                promoted = False
                if gate is not None:
                    wr = float(tgt_s.get("win_rate_pct", 0.0))
                    a3 = float(tgt_s.get("act3_pct", 0.0))
                    a2 = float(tgt_s.get("act2_pct", 0.0))
                    hard_hit = wr >= gate
                    soft_hit = bool(soft_gate and wr >= soft_gate[0] and a3 >= soft_gate[1] and a2 >= soft_gate[2])
                    st["gate_hits"] = int(st.get("gate_hits", 0)) + 1 if (hard_hit or soft_hit) else 0
                    in_stage = it - int(st["stage_start_iter"]) + 1
                    min_req = max(6, min_stage_iters) if (soft_hit and not hard_hit) else min_stage_iters
                    if in_stage >= min_req and (st["gate_hits"] >= 2 or wr >= gate + 6.0):
                        promoted = True
                        st["stage_history"].append({
                            "stage": stage["name"], "from_iter": st["stage_start_iter"], "to_iter": it,
                            "target_wr": wr, "act3_pct": a3, "act2_pct": a2, "via": "hard" if hard_hit else "soft",
                        })
                        st["stage_idx"] = s_idx + 1
                        st["stage_start_iter"] = it + 1
                        st["gate_hits"] = 0
                        st["best_stage_score"] = -1e9
                print(
                    f"[V10 GATE IT{it} {stage['name']}] target=A{tgt} WR={tgt_s.get('win_rate_pct')}% (gate={gate}) "
                    f"score={sc:.1f} best={st['best_stage_score']:.1f} -> {status} | gate_hits={st['gate_hits']} | "
                    f"A10 WR={a10_s.get('win_rate_pct', '-')}% | {'PROMOTED -> ' + LADDER_STAGES[st['stage_idx']]['name'] if promoted else 'stay'} "
                    f"| {time.perf_counter() - t_ev:.1f}s",
                    flush=True,
                )
                with hist_p.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps({
                        "iter": it, "stage": stage["name"], "status": status, "promoted": promoted,
                        "train_wins": tr_stats, "arch": arch_stats, "ppo": ppo_stats, "eval": {str(k): v for k, v in ev.items()},
                    }) + "\n")
                if it < iters:
                    train_pool = MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=True)
                    train_pool.__enter__()

            st["last_iter"] = it
            if (it % 2 == 0) or is_eval:
                sil_buf.save()
                save_v7_checkpoint(latest_ckpt, model, vocab, extra={"iter": it, "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}})
                _write_state(st)
                if hf_repo:
                    sync_push_run_state(hf_repo, run_tag, stage_tag, out_dir, fdr_dir=fdr_dir, include_fdr=is_eval, token=hf_token)
    finally:
        try:
            train_pool.__exit__(None, None, None)
        except Exception:
            pass

    return {"run_tag": run_tag, "last_iter": st["last_iter"], "stage": LADDER_STAGES[int(st["stage_idx"])]["name"], "stage_history": st["stage_history"]}
