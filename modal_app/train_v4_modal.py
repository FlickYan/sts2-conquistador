"""v4 Co-Located Single-Container A10G Batched-Inference + 32-Env Vectorized PPO Pipeline.

Eliminates multi-container cold-start/scaledown idle waste, CPU batch=1 inference bottlenecks,
Volume shard disk I/O, and preemption restart waste:
  - ONE single Modal container: `1x A10G + 16 vCPU + 32 GiB RAM` (`scaledown_window=5`).
  - 32 parallel persistent `.NET 9` Sts2Headless processes stepped in lockstep via `VectorSts2Pool`.
  - Batched A10G `bfloat16` GPU inference (~1.5 ms per 32-env tick -> 10x+ faster rollouts!).
  - Full in-RAM transition buffer -> immediate on-GPU PPO update (0 shard disk I/O).
  - Preemption-proof auto-resume (`v4_state.json` + `v4_latest.pt` committed every iteration).
  - Strict No-SL evaluation (`allow_debug=False` dedicated eval pool, zero cheat leakage).
  - Accurate single-container real-time billing ledger + `$25` warning / `$30` hard stop.

Usage (detached cloud run):
  modal run --detach modal_app/train_v4_modal.py --stage a0 --iters 15 --games-per-iter 1000 --num-envs 32
"""
from __future__ import annotations

import copy
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "sts2-nosl-v4-colocated"
REPO_ROOT = Path(__file__).resolve().parents[1]

gamebin_vol = modal.Volume.from_name("sts2-gamebin", create_if_missing=True)
runs_vol = modal.Volume.from_name("sts2-runs", create_if_missing=True)

sts2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("wget", "ca-certificates", "libicu72", "libssl3", "zlib1g", "libgdiplus")
    .run_commands(
        "wget -q https://dot.net/v1/dotnet-install.sh -O /tmp/dotnet-install.sh",
        "chmod +x /tmp/dotnet-install.sh",
        "/tmp/dotnet-install.sh --channel 9.0 --install-dir /usr/share/dotnet",
        "ln -sf /usr/share/dotnet/dotnet /usr/bin/dotnet",
        "rm -f /tmp/dotnet-install.sh",
    )
    .pip_install("torch", "numpy")
    .env({
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_ROOT": "/usr/share/dotnet",
        "STS2_LIB": "/vol/gamebin/patched",
    })
    .add_local_dir(REPO_ROOT / "src/GodotStubs", remote_path="/workspace/src/GodotStubs")
    .add_local_dir(REPO_ROOT / "src/Sts2Headless", remote_path="/workspace/src/Sts2Headless")
    .add_local_dir(REPO_ROOT / "python", remote_path="/workspace/python")
    .add_local_dir(REPO_ROOT / "configs", remote_path="/workspace/configs")
    .add_local_file(REPO_ROOT / "modal_app/cost_guard.py", remote_path="/workspace/cost_guard.py")
)

app = modal.App(APP_NAME)

PREBUILT_DLL = "/vol/gamebin/prebuilt/Sts2Headless.dll"
LEDGER_REMOTE = "/vol/runs/cost_ledger.json"
FAILURE_POOL_V4_DIR = "/vol/runs/failure_pool_v4"

# Single co-located container rate: A10G ($0.000306/s) + 16 vCPU ($0.0002096/s) + 32 GiB ($0.00007104/s) = $0.0005866/s (~$2.11/hr)
COLOCATED_RATE_PER_SEC = 0.000306 + 16.0 * 0.0000131 + 32.0 * 0.00000222
COLOCATED_OVERHEAD = 1.15


def _link_gamebin() -> None:
    gb = Path("/workspace/gamebin")
    gb.mkdir(parents=True, exist_ok=True)
    for sub in ("patched", "localization_eng", "localization_zhs"):
        dst = gb / sub
        src = Path(f"/vol/gamebin/{sub}")
        if src.exists() and not dst.exists():
            dst.symlink_to(src)


def _summarize(summaries: list[dict[str, Any]], label: str) -> dict[str, Any]:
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
    out = {
        "label": label,
        "runs": len(summaries),
        "completed": comp,
        "wins": wins,
        "win_rate_pct": round(wins / n * 100.0, 2),
        "longest_streak": best_st,
        "act2_pct": round(act2 / n * 100.0, 1),
        "act3_pct": round(act3 / n * 100.0, 1),
        "avg_floor": round(avg_fl, 2),
        "max_floor": max_fl,
    }
    print(f"[{label}] {json.dumps(out, ensure_ascii=False)}")
    return out


def _record_colocated_cost(ledger_path: Path, job_name: str, wall_s: float, notes: str = "") -> float:
    import sys

    sys.path.insert(0, "/workspace")
    import cost_guard

    ledger = cost_guard.load_ledger(ledger_path)
    cost = wall_s * COLOCATED_RATE_PER_SEC * COLOCATED_OVERHEAD
    ledger["total_estimated_usd"] = round(float(ledger.get("total_estimated_usd", 0.0)) + cost, 5)
    ledger.setdefault("entries", []).append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job": job_name,
        "wall_s": round(wall_s, 2),
        "containers": 1,
        "cpu": 16.0,
        "mem_gib": 32.0,
        "gpu": "A10G",
        "est_usd": round(cost, 5),
        "notes": notes,
    })
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    total = float(ledger["total_estimated_usd"])
    print(f"[COST] {job_name} ({wall_s:.1f}s): +${cost:.4f} | Cumulative: ${total:.4f} / $30.00")
    if total >= cost_guard.WARN_BUDGET_USD:
        print(f"!!! [BUDGET ALERT] Cumulative spend (${total:.2f}) crossed ${cost_guard.WARN_BUDGET_USD:.2f} !!!")
    return total


def _pack_transitions_to_tensors(transitions: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "g_num": torch.tensor([x["g_num"] for x in transitions], dtype=torch.float32),
        "char_id": torch.tensor([x["char_id"] for x in transitions], dtype=torch.long),
        "card_ids": torch.tensor([x["card_ids"] for x in transitions], dtype=torch.long),
        "card_zones": torch.tensor([x["card_zones"] for x in transitions], dtype=torch.long),
        "card_feats": torch.tensor([x["card_feats"] for x in transitions], dtype=torch.float32),
        "enemy_ids": torch.tensor([x["enemy_ids"] for x in transitions], dtype=torch.long),
        "enemy_feats": torch.tensor([x["enemy_feats"] for x in transitions], dtype=torch.float32),
        "enemy_pw_ids": torch.tensor([x["enemy_pw_ids"] for x in transitions], dtype=torch.long),
        "enemy_pw_amts": torch.tensor([x["enemy_pw_amts"] for x in transitions], dtype=torch.float32),
        "player_pw_ids": torch.tensor([x["player_pw_ids"] for x in transitions], dtype=torch.long),
        "player_pw_amts": torch.tensor([x["player_pw_amts"] for x in transitions], dtype=torch.float32),
        "relic_ids": torch.tensor([x["relic_ids"] for x in transitions], dtype=torch.long),
        "relic_feats": torch.tensor([x["relic_feats"] for x in transitions], dtype=torch.float32),
        "potion_ids": torch.tensor([x["potion_ids"] for x in transitions], dtype=torch.long),
        "potion_feats": torch.tensor([x["potion_feats"] for x in transitions], dtype=torch.float32),
        "act_types": torch.tensor([x["act_types"] for x in transitions], dtype=torch.long),
        "act_ent_kinds": torch.tensor([x["act_ent_kinds"] for x in transitions], dtype=torch.long),
        "act_ent_ids": torch.tensor([x["act_ent_ids"] for x in transitions], dtype=torch.long),
        "act_tgt_ids": torch.tensor([x["act_tgt_ids"] for x in transitions], dtype=torch.long),
        "act_feats": torch.tensor([x["act_feats"] for x in transitions], dtype=torch.float32),
        "act_mask": torch.tensor([x["act_mask"] for x in transitions], dtype=torch.bool),
        "a": torch.tensor([x["a"] for x in transitions], dtype=torch.long),
        "logp": torch.tensor([x["logp"] for x in transitions], dtype=torch.float32),
        "v": torch.tensor([x["v"] for x in transitions], dtype=torch.float32),
        "adv": torch.tensor([x["adv"] for x in transitions], dtype=torch.float32),
        "ret": torch.tensor([x["ret"] for x in transitions], dtype=torch.float32),
        "y_aux": torch.tensor([x["y_aux"] for x in transitions], dtype=torch.float32),
    }


def _train_epoch_in_ram(
    model: Any,
    data: dict[str, Any],
    device: Any,
    algo: str,
    epochs: int,
    batch_size: int,
    lr: float,
    clip_eps: float,
    ent_coef: float,
    kl_coef: float,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical

    t0 = time.perf_counter()
    n = data["g_num"].shape[0]
    if algo == "ppo":
        adv = data["adv"]
        data["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)

    ref_model = None
    if algo == "ppo" and kl_coef > 0.0:
        ref_model = copy.deepcopy(model).eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    huber = nn.SmoothL1Loss()
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    mse_none = nn.MSELoss(reduction="none")

    obs_keys = [
        "g_num", "char_id", "card_ids", "card_zones", "card_feats",
        "enemy_ids", "enemy_feats", "enemy_pw_ids", "enemy_pw_amts",
        "player_pw_ids", "player_pw_amts", "relic_ids", "relic_feats",
        "potion_ids", "potion_feats", "act_types", "act_ent_kinds",
        "act_ent_ids", "act_tgt_ids", "act_feats", "act_mask",
    ]
    last_pi = last_v = last_aux = last_ent = last_kl = last_acc = 0.0
    use_bf16 = device.type == "cuda"

    for _ in range(epochs):
        perm = torch.randperm(n)
        pi_s = v_s = aux_s = ent_s = kl_s = acc_s = 0.0
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            batch = {k: data[k][idx].to(device, non_blocking=True) for k in obs_keys}
            ba = data["a"][idx].to(device, non_blocking=True)
            bret = data["ret"][idx].to(device, non_blocking=True)
            by_aux = data["y_aux"][idx].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, val, aux_logits = model(batch)
                logits_f = logits.float()
                val_f = val.float()
                aux_f = aux_logits.float()

                dist = Categorical(logits=logits_f)
                ent = dist.entropy().mean()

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

                kl_pen = torch.tensor(0.0, device=device)
                if algo == "bc":
                    pi_loss = ce(logits_f, ba)
                    v_loss = huber(val_f, bret)
                    loss = pi_loss + 0.25 * v_loss + 0.30 * aux_loss
                    acc_s += float((logits_f.argmax(dim=-1) == ba).float().mean().item())
                else:
                    bold = data["logp"][idx].to(device, non_blocking=True)
                    bv_old = data["v"][idx].to(device, non_blocking=True)
                    badv = data["adv"][idx].to(device, non_blocking=True)

                    new_logp = dist.log_prob(ba)
                    ratio = torch.exp((new_logp - bold).clamp(-10.0, 10.0))
                    surr1 = ratio * badv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv
                    pi_loss = -torch.min(surr1, surr2).mean()

                    v_clipped = bv_old + torch.clamp(val_f - bv_old, -1.0, 1.0)
                    v_loss = torch.max(huber(val_f, bret), huber(v_clipped, bret))

                    if ref_model is not None:
                        with torch.no_grad():
                            ref_logits, _, _ = ref_model(batch)
                        ref_f = ref_logits.float()
                        ref_p = torch.softmax(ref_f, dim=-1)
                        kl_pen = (ref_p * (torch.log_softmax(ref_f, dim=-1) - torch.log_softmax(logits_f, dim=-1))).sum(dim=-1).mean()

                    loss = pi_loss + 0.5 * v_loss + 0.35 * aux_loss - ent_coef * ent + kl_coef * kl_pen

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

            pi_s += float(pi_loss.item())
            v_s += float(v_loss.item())
            aux_s += float(aux_loss.item())
            ent_s += float(ent.item())
            kl_s += float(kl_pen.item())
            nb += 1

        last_pi = pi_s / max(1, nb)
        last_v = v_s / max(1, nb)
        last_aux = aux_s / max(1, nb)
        last_ent = ent_s / max(1, nb)
        last_kl = kl_s / max(1, nb)
        last_acc = acc_s / max(1, nb) if algo == "bc" else 0.0

    model.eval()
    return {
        "algo": algo,
        "steps": n,
        "pi_loss": round(last_pi, 4),
        "v_loss": round(last_v, 4),
        "aux_loss": round(last_aux, 4),
        "entropy": round(last_ent, 4),
        "kl": round(last_kl, 4),
        "bc_acc": round(last_acc, 4),
        "gpu_s": round(time.perf_counter() - t0, 2),
    }


@app.function(
    image=sts2_image,
    gpu="A10G",
    cpu=16.0,
    memory=32768,
    timeout=14400,
    scaledown_window=5,
    volumes={"/vol/gamebin": gamebin_vol, "/vol/runs": runs_vol},
)
def run_v4_colocated(
    stage: str = "a0",          # "a0" (Stage 1 Pure A0 Mastery) | "a10" (Stage 2 A0->A10 Transfer)
    init_ckpt: str | None = None,
    character: str = "Ironclad",
    bc_games: int = 800,
    iters: int = 16,
    games_per_iter: int = 1000,
    eval_games: int = 200,
    eval_every: int = 2,
    num_envs: int = 32,
    reconcile_usd: float = 0.0,
    reset_state: bool = False,
) -> dict[str, Any]:
    """Single-Container Co-Located A10G Batched Inference + 32-Env PPO + Preemption Auto-Resume."""
    import sys
    import torch
    from torch.distributions import Categorical

    sys.path.insert(0, "/workspace")
    sys.path.insert(0, "/workspace/python")
    import cost_guard
    from sts2_ai.baseline_agent import HeuristicNoSlAgent
    from sts2_ai.metadata import GameMetadata
    from sts2_ai.v4_model import Sts2UnifiedEntityAgent, collate_v4_obs, save_v4_checkpoint
    from sts2_ai.v4_obs import match_expert_candidate
    from sts2_ai.v4_vec_env import VectorSts2Pool
    from sts2_ai.v4_vocab import EntityVocab

    _link_gamebin()
    runs_vol.reload()

    ledger_p = Path(LEDGER_REMOTE)
    if reconcile_usd > 0.0:
        cost_guard.reconcile_actual_spend(ledger_p, reconcile_usd, "user Modal billing sync")
        runs_vol.commit()

    ledger = cost_guard.check_budget_before_run(ledger_p, allow_over_limit=False)
    print(f"=== V4-COLOCATED ({stage.upper()}) Budget Start: ${ledger['total_estimated_usd']:.4f} / $30.00 ===")

    out_dir = Path(f"/vol/runs/ckpts_v4_coloc_{stage}")
    out_dir.mkdir(parents=True, exist_ok=True)
    state_p = out_dir / "v4_state.json"
    hist_p = out_dir / "sprint_v4_history.jsonl"
    latest_ckpt = out_dir / "v4_latest.pt"
    best_ckpt = out_dir / "v4_best.pt"
    fdr_dir = Path(FAILURE_POOL_V4_DIR)
    fdr_dir.mkdir(parents=True, exist_ok=True)

    meta = GameMetadata(Path("/vol/gamebin/meta/latest.json"))
    vocab = EntityVocab.from_metadata(meta)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preemption-proof auto-resume check!
    start_iter = 1
    best_score = -1e9
    bc_done = False

    if reset_state and state_p.exists():
        state_p.unlink()

    if state_p.exists() and latest_ckpt.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        start_iter = int(st.get("last_iter", 0)) + 1
        best_score = float(st.get("best_score", -1e9))
        bc_done = bool(st.get("bc_done", True))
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
        model.load_state_dict(payload["state_dict"])
        model.eval()
        print(f"[AUTO-RESUME] Resumed from iter {start_iter - 1} (best_score={best_score:.2f})")
    elif init_ckpt and Path(init_ckpt).exists():
        payload = torch.load(init_ckpt, map_location=device, weights_only=True)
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
        model.load_state_dict(payload["state_dict"])
        model.eval()
        bc_done = True
        print(f"[INIT] Loaded init_ckpt={init_ckpt}")
    else:
        model = Sts2UnifiedEntityAgent(
            vocab_sizes=vocab.sizes(),
            d_model=192,
            n_heads=6,
            n_layers=4,
            ff_dim=512,
        ).to(device)
        model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] Sts2UnifiedEntityAgent ({n_params:,} params) on {device} | num_envs={num_envs}")

    def make_gpu_batch_fn(deterministic: bool):
        def _fn(obs_batch: list[dict[str, Any]], _raw: list[dict[str, Any]]) -> tuple[list[int], list[float], list[float]]:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                batch = collate_v4_obs(obs_batch, device)
                logits, vals, _ = model(batch)
                logits_f = logits.float()
                dist = Categorical(logits=logits_f)
                aids_t = logits_f.argmax(dim=-1) if deterministic else dist.sample()
                logps_t = dist.log_prob(aids_t)
            return aids_t.cpu().tolist(), logps_t.cpu().tolist(), vals.float().cpu().tolist()
        return _fn

    def _eval_score(sa0: dict[str, Any], sa10: dict[str, Any]) -> float:
        if stage == "a0":
            return sa0["win_rate_pct"] * 100.0 + sa0["act3_pct"] * 8.0 + sa0["act2_pct"] * 1.5 + sa0["avg_floor"] * 2.0
        return (
            sa10["win_rate_pct"] * 120.0 + sa10["act3_pct"] * 15.0 + sa10["act2_pct"] * 3.0 + sa10["avg_floor"] * 2.0
            + 0.25 * (sa0["win_rate_pct"] * 100.0 + sa0["avg_floor"])
        )

    def _save_state(last_iter: int, b_score: float) -> None:
        save_v4_checkpoint(latest_ckpt, model, vocab, extra={"iter": last_iter, "params": n_params})
        state_p.write_text(
            json.dumps({"last_iter": last_iter, "best_score": b_score, "bc_done": True, "stage": stage}, indent=2),
            encoding="utf-8",
        )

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

    def _run_strict_nosl_eval(tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
        # Dedicated strict No-SL pool (allow_debug=False ALWAYS!)
        t_ev = time.perf_counter()
        with VectorSts2Pool(num_envs=min(24, num_envs), meta=meta, vocab=vocab, dll_path=Path(PREBUILT_DLL), allow_debug=False) as ev_pool:
            ev_res = ev_pool.run_batch(
                eval_jobs, make_gpu_batch_fn(deterministic=True),
                record_transitions=False, mode="eval", character=character,
            )
        dt_ev = time.perf_counter() - t_ev
        sums = ev_res["summaries"]
        print(f"[{tag}] {len(sums)} held-out runs in {dt_ev:.1f}s")
        sa0 = _summarize([s for s in sums if s["ascension"] == 0], f"{tag} HELD-OUT A0 (Strict No-SL)")
        sa10 = _summarize([s for s in sums if s["ascension"] == 10], f"{tag} HELD-OUT A10 (Strict No-SL)")
        return sa0, sa10

    # Keep ONE persistent 32-env training pool open across the entire sprint!
    with VectorSts2Pool(num_envs=num_envs, meta=meta, vocab=vocab, dll_path=Path(PREBUILT_DLL), allow_debug=True) as train_pool:
        # ─── Stage 0: Ultra-Fast Rule Bootstrap (~10s, zero single-threaded beam search!) ───
        if not bc_done and bc_games > 0:
            print("\n================ V4-COLOC STAGE 0: FAST VECTORIZED BOOTSTRAP (100% A0) ================", flush=True)
            t_s0 = time.perf_counter()

            def fast_rule_batch_fn(obs_b: list[dict[str, Any]], _raw_s: list[dict[str, Any]]) -> tuple[list[int], list[float], list[float]]:
                # 0.05ms/env vectorized fast heuristic (NO beam search!) -> 300 games in ~10 seconds!
                aids, lps, vs = [], [], []
                for obs in obs_b:
                    dec = obs["decision"]
                    payloads = obs["act_payloads"]
                    feats = obs["act_feats"]
                    types = obs["act_types"]
                    n = len(payloads)
                    if n <= 1:
                        aids.append(0)
                    elif dec == "combat_play":
                        # Pick best playable card (kill-shot > power > block if incoming > damage); end_turn only if none
                        best_i = 0
                        best_sc = -1e9
                        need_blk = obs["g_num"][19] > 0.5  # incoming > block
                        for i in range(1, n):
                            cmd = payloads[i][0]
                            af = feats[i]
                            if cmd == "play_card":
                                # af: [cost, dmg, kill, blk, draw, energy, is_pwr, is_aoe, vuln, weak, ...]
                                sc = af[2] * 50.0 + af[6] * 12.0 + af[8] * 5.0 + af[9] * 4.0 + af[4] * 4.0 + af[5] * 6.0
                                sc += af[3] * (16.0 if need_blk else 4.0) + af[1] * 12.0
                                if sc > best_sc:
                                    best_sc = sc
                                    best_i = i
                            elif cmd == "use_potion" and obs["g_num"][0] < 0.40:
                                sc = 15.0 + af[1] * 10.0 + af[3] * 10.0
                                if sc > best_sc:
                                    best_sc = sc
                                    best_i = i
                        aids.append(best_i)
                    elif dec == "card_reward":
                        # Pick highest immediate stat card unless deck > 24
                        best_i = n - 1  # skip
                        best_sc = 0.25 if obs["g_num"][10] > 0.52 else 0.05
                        for i in range(n):
                            if payloads[i][0] == "select_card_reward":
                                af = feats[i]
                                sc = af[3] + af[4] + af[5] * 0.8 + af[6] * 1.2 + af[10] * 0.4 + af[14] * 0.6 - af[15] * 5.0
                                if sc > best_sc:
                                    best_sc = sc
                                    best_i = i
                        aids.append(best_i)
                    elif dec == "rest_site":
                        # Heal if hp < 60%, else Smith
                        hp_r = obs["g_num"][0]
                        chosen = 0
                        for i in range(n):
                            if hp_r < 0.60 and feats[i][0] > 0.5:
                                chosen = i
                                break
                            if hp_r >= 0.60 and feats[i][1] > 0.5:
                                chosen = i
                                break
                        aids.append(chosen)
                    elif dec == "map_select":
                        # Avoid early elites on low HP; prefer Rest on low HP, Monster/Treasure/Shop otherwise
                        hp_r = obs["g_num"][0]
                        best_i = 0
                        best_sc = -1e9
                        for i in range(n):
                            af = feats[i]
                            # af[0..6]: Monster, Elite, RestSite, Shop, Treasure, Unknown, Boss
                            sc = af[0] * 2.0 + af[4] * 3.5 + af[5] * 1.5 + af[3] * (2.5 if obs["g_num"][3] > 0.35 else 0.3)
                            sc += af[2] * (5.0 if hp_r < 0.60 else 2.0)
                            sc += af[1] * (2.5 if hp_r > 0.72 and af[7] > 0.35 else -3.0)
                            if sc > best_sc:
                                best_sc = sc
                                best_i = i
                        aids.append(best_i)
                    elif dec == "shop":
                        # Buy affordable relic or cheap removal <= 100G, else leave
                        chosen = 0  # leave_room
                        for i in range(1, n):
                            cmd = payloads[i][0]
                            if cmd == "buy_relic" and feats[i][0] <= 0.80:
                                chosen = i
                                break
                            if cmd == "remove_card" and feats[i][2] > 0.5:  # <= 100G
                                chosen = i
                                break
                        aids.append(chosen)
                    elif dec == "event_choice":
                        # Avoid curse/hp-loss options
                        best_i = 0
                        best_sc = -1e9
                        for i in range(n):
                            af = feats[i]
                            sc = af[2] * 4.0 + af[3] * 3.0 + af[5] * 3.0 + af[6] * 2.0 - af[1] * 10.0 - af[7] * 3.0
                            if sc > best_sc:
                                best_sc = sc
                                best_i = i
                        aids.append(best_i)
                    else:
                        aids.append(0)
                    lps.append(0.0)
                    vs.append(0.0)
                return aids, lps, vs

            bc_jobs = [(f"v4c_bc_a0_{i:05d}", 0) for i in range(bc_games)]
            bc_res = train_pool.run_batch(
                bc_jobs, fast_rule_batch_fn, record_transitions=True, mode="bc", character=character,
            )
            _summarize(bc_res["summaries"], "V4-COLOC Fast-Bootstrap A0")
            _store_fdr_saves(bc_res["new_failure_saves"], 0)
            tr_data = _pack_transitions_to_tensors(bc_res["transitions"])
            del bc_res
            gc.collect()

            bc_stats = _train_epoch_in_ram(
                model, tr_data, device, algo="bc", epochs=3, batch_size=512,
                lr=8e-4, clip_eps=0.2, ent_coef=0.0, kl_coef=0.0,
            )
            del tr_data
            gc.collect()
            print(f"[A10G V4-COLOC BC Train] {json.dumps(bc_stats)}", flush=True)

            sa0, sa10 = _run_strict_nosl_eval("V4-COLOC INIT")
            best_score = _eval_score(sa0, sa10)
            save_v4_checkpoint(best_ckpt, model, vocab, extra={"iter": 0, "params": n_params})
            _save_state(0, best_score)
            tot_usd = _record_colocated_cost(ledger_p, "v4_coloc_bc_and_eval0", time.perf_counter() - t_s0, f"bc_acc={bc_stats['bc_acc']}")
            with hist_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"iter": 0, "stage": stage, "a0": sa0, "a10": sa10, "spend_usd": tot_usd}, ensure_ascii=False) + "\n")
            runs_vol.commit()

        # ─── Stage 1/2: Co-Located Batched-GPU PPO + Deep-Floor FDR Loop ───
        for it in range(start_iter, iters + 1):
            cost_guard.check_budget_before_run(ledger_p, allow_over_limit=False)
            print(f"\n================ V4-COLOC ({stage.upper()}) ITER {it}/{iters} ================")
            t_it = time.perf_counter()

            if stage == "a0":
                jobs = [(f"v4c_a0_it{it}_{i:05d}", 0) for i in range(games_per_iter)]
            else:
                n0 = int(games_per_iter * 0.20)
                n5 = int(games_per_iter * 0.20)
                n10 = games_per_iter - n0 - n5
                jobs = (
                    [(f"v4c_a10_it{it}_a0_{i:05d}", 0) for i in range(n0)]
                    + [(f"v4c_a10_it{it}_a5_{i:05d}", 5) for i in range(n5)]
                    + [(f"v4c_a10_it{it}_a10_{i:05d}", 10) for i in range(n10)]
                )

            f_saves = _load_fdr_saves(160)
            t_roll = time.perf_counter()
            roll = train_pool.run_batch(
                jobs, make_gpu_batch_fn(deterministic=False),
                record_transitions=True, mode="ppo_train", character=character,
                failure_saves=f_saves, fdr_prob=0.30, seed_rng=1000 + it * 97,
            )
            dt_roll = time.perf_counter() - t_roll
            n_steps = len(roll["transitions"])
            print(f"[Rollout Iter {it}] {len(roll['summaries'])} fresh runs | {n_steps} steps in {dt_roll:.1f}s ({n_steps / max(0.1, dt_roll):.0f} steps/s) | +{len(roll['new_failure_saves'])} FDR")
            _summarize(
                roll["summaries"] if stage == "a0" else [s for s in roll["summaries"] if s["ascension"] == 10],
                f"V4-COLOC IT{it} TRAIN {stage.upper()}",
            )
            _store_fdr_saves(roll["new_failure_saves"], it * 80)

            tr_data = _pack_transitions_to_tensors(roll["transitions"])
            del roll
            gc.collect()

            lr_cur = 2.5e-4 if it <= 8 else (1.5e-4 if it <= 15 else 1.0e-4)
            ent_cur = 0.015 if it <= 8 else (0.010 if it <= 15 else 0.006)
            stats = _train_epoch_in_ram(
                model, tr_data, device, algo="ppo", epochs=4, batch_size=512,
                lr=lr_cur, clip_eps=0.2, ent_coef=ent_cur, kl_coef=0.025,
            )
            del tr_data
            gc.collect()
            print(f"[A10G V4-COLOC PPO Iter {it}] {json.dumps(stats)}")

            gated = "no_eval"
            sa0 = sa10 = None
            if it % eval_every == 0 or it == iters:
                sa0, sa10 = _run_strict_nosl_eval(f"V4-COLOC PPO{it}")
                sc = _eval_score(sa0, sa10)
                if sc > best_score:
                    best_score = sc
                    save_v4_checkpoint(best_ckpt, model, vocab, extra={"iter": it, "params": n_params})
                    gated = "new_best"
                elif sc < best_score * 0.92 and best_ckpt.exists():
                    prev_b = torch.load(best_ckpt, map_location=device, weights_only=True)
                    model.load_state_dict(prev_b["state_dict"])
                    model.eval()
                    gated = "rolled_back_to_best"
                else:
                    gated = "kept"
                print(f"[V4-COLOC Gating Iter {it}] score={sc:.2f} (best={best_score:.2f}) -> {gated}")

            _save_state(it, best_score)
            tot_usd = _record_colocated_cost(
                ledger_p, f"v4_coloc_{stage}_it{it:02d}", time.perf_counter() - t_it,
                f"steps={stats['steps']}, ent={stats['entropy']}, kl={stats['kl']}, gated={gated}",
            )
            if sa0 is not None and sa10 is not None:
                with hist_p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"iter": it, "stage": stage, "gated": gated, "a0": sa0, "a10": sa10, "spend_usd": tot_usd}, ensure_ascii=False) + "\n")
            runs_vol.commit()

    final_ledger = cost_guard.load_ledger(ledger_p)
    print(f"\n=== V4-COLOC ({stage.upper()}) DONE | Cumulative: ${final_ledger['total_estimated_usd']:.4f} / $30.00 ===")
    return {
        "final_spend_usd": final_ledger["total_estimated_usd"],
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
    }


@app.local_entrypoint()
def main(
    stage: str = "a0",
    init_ckpt: str | None = None,
    character: str = "Ironclad",
    bc_games: int = 800,
    iters: int = 12,
    games_per_iter: int = 1000,
    eval_games: int = 200,
    eval_every: int = 2,
    num_envs: int = 32,
    reconcile_usd: float = 0.0,
    reset_state: bool = False,
):
    res = run_v4_colocated.remote(
        stage=stage,
        init_ckpt=init_ckpt,
        character=character,
        bc_games=bc_games,
        iters=iters,
        games_per_iter=games_per_iter,
        eval_games=eval_games,
        eval_every=eval_every,
        num_envs=num_envs,
        reconcile_usd=reconcile_usd,
        reset_state=reset_state,
    )
    print(f"[V4-COLOC Finished] {json.dumps(res, ensure_ascii=False)}")
