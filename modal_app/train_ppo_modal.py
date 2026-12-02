"""Modal Cloud MaskablePPO + Behavior Cloning + Failure-Driven Restarts (A10G).

Trains:
  1. `Sts2CombatActorCritic`: Entity-Attention Actor-Critic controlling all 76
     legal combat actions (cards x targets, potions x targets, end_turn).
  2. `Sts2EntityValueNet`: Macro Dynamic Deck/Run Evaluator (card rewards,
     shop purchases, upgrades, pathing).

Key Safeguards:
  - Held-Out Evaluation ALWAYS runs with `allow_debug=False` (strict No-SL!).
  - Failure-Driven Restarts (`--allow-debug`) is ONLY used inside training
    rollouts to give dense practice on late Act 1 Boss / Act 2 / Act 3 fights.
  - Persistent Cost Guard (`cost_guard.py`) enforces $25 warning and $30 hard stop.

Usage:
  modal run modal_app/train_ppo_modal.py --force-prebuild --bc-games 600 --ppo-iters 4 --ppo-games 800 --workers 16
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "sts2-nosl-ppo"
app = modal.App(APP_NAME)

gamebin_vol = modal.Volume.from_name("sts2-gamebin", create_if_missing=True)
runs_vol = modal.Volume.from_name("sts2-runs", create_if_missing=True)

sts2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("wget", "ca-certificates", "libicu-dev", "libssl-dev", "zlib1g")
    .run_commands(
        "wget -q https://dot.net/v1/dotnet-install.sh -O /tmp/dotnet-install.sh",
        "chmod +x /tmp/dotnet-install.sh",
        "/tmp/dotnet-install.sh --channel 9.0 --install-dir /usr/share/dotnet",
        "ln -sf /usr/share/dotnet/dotnet /usr/local/bin/dotnet",
        "rm -f /tmp/dotnet-install.sh",
    )
    .pip_install("torch>=2.4", "numpy>=1.26")
    .add_local_dir("src/GodotStubs", remote_path="/workspace/src/GodotStubs", ignore=["bin", "obj"])
    .add_local_dir("src/Sts2Headless", remote_path="/workspace/src/Sts2Headless", ignore=["bin", "obj"])
    .add_local_dir("python", remote_path="/workspace/python", ignore=["__pycache__"])
    .add_local_dir("configs", remote_path="/workspace/configs")
    .add_local_file("modal_app/cost_guard.py", remote_path="/workspace/cost_guard.py")
)

PREBUILT_DIR = "/vol/gamebin/prebuilt"
PREBUILT_DLL = "/vol/gamebin/prebuilt/Sts2Headless.dll"
LEDGER_REMOTE = "/vol/runs/cost_ledger.json"
FAILURE_POOL_DIR = "/vol/runs/failure_pool"


def _link_gamebin() -> None:
    gb = Path("/workspace/gamebin")
    if not gb.exists():
        gb.symlink_to("/vol/gamebin")


@app.function(
    image=sts2_image,
    cpu=4.0,
    memory=4096,
    timeout=300,
    volumes={"/vol/gamebin": gamebin_vol},
)
def prebuild_headless(force: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    _link_gamebin()
    out_dir = Path(PREBUILT_DIR)
    if (out_dir / "Sts2Headless.dll").exists() and not force:
        return {"status": "cached", "elapsed_s": round(time.perf_counter() - t0, 2)}
    env = os.environ.copy()
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    subprocess.run(
        ["dotnet", "build", "-c", "Release", "/workspace/src/Sts2Headless/Sts2Headless.csproj"],
        check=True,
        env=env,
    )
    src_bin = Path("/workspace/src/Sts2Headless/bin/Release/net9.0")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(src_bin, out_dir)
    gamebin_vol.commit()
    return {"status": "built", "elapsed_s": round(time.perf_counter() - t0, 2)}


@app.function(
    image=sts2_image,
    cpu=1.0,
    memory=512,
    timeout=60,
    volumes={"/vol/runs": runs_vol},
)
def budget_rpc(action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    import sys
    sys.path.insert(0, "/workspace")
    import cost_guard

    runs_vol.reload()
    p = Path(LEDGER_REMOTE)
    if action == "check":
        return cost_guard.check_budget_before_run(p, allow_over_limit=False)
    if action == "record":
        assert payload is not None
        res = cost_guard.record_job_cost(
            ledger_path=p,
            job_name=payload["job_name"],
            wall_seconds=float(payload["wall_seconds"]),
            num_containers=int(payload["num_containers"]),
            cpu_cores=float(payload["cpu_cores"]),
            mem_gib=float(payload["mem_gib"]),
            gpu=payload.get("gpu"),
            notes=payload.get("notes", ""),
        )
        runs_vol.commit()
        return res
    return cost_guard.load_ledger(p)


def _compute_gae(
    rewards: list[float], values: list[float], gamma: float = 0.99, lam: float = 0.95
) -> tuple[list[float], list[float]]:
    n = len(rewards)
    adv = [0.0] * n
    last_gae = 0.0
    for t in reversed(range(n)):
        next_v = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last_gae = delta + gamma * lam * last_gae
        adv[t] = last_gae
    returns = [adv[t] + values[t] for t in range(n)]
    return adv, returns


def _subproc_rollout(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        jobs,
        mode,           # "bc" | "ppo_train" | "eval"
        macro_ckpt,
        combat_ckpt,
        failure_saves,  # list of save JSON strings for Failure-Driven Restarts (training only!)
        fdr_prob,
    ) = args
    import sys
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, "/workspace/python")
    from sts2_ai.baseline_agent import HeuristicNoSlAgent
    from sts2_ai.combat_search import NeuralGuidedCombatSearch, choose_combat_card_select
    from sts2_ai.env import Sts2HeadlessEnv
    from sts2_ai.metadata import GameMetadata
    from sts2_ai.neural_agent import NeuralMacroNoSlAgent
    from sts2_ai.neural_net import encode_entity_macro_sample
    from sts2_ai.ppo_net import (
        Sts2CombatActorCritic,
        decode_combat_action,
        encode_combat_obs,
        encode_expert_combat_action,
    )

    os.environ["STS2_LIB"] = "/vol/gamebin/patched"
    meta = GameMetadata(Path("/vol/gamebin/meta/latest.json"))
    device = torch.device("cpu")

    if macro_ckpt and Path(macro_ckpt).exists():
        macro_agent: HeuristicNoSlAgent = NeuralMacroNoSlAgent.from_checkpoint(
            Path(macro_ckpt),
            meta=meta,
            device=device,
            explore_temp=0.012 if mode in ("ppo_train", "search_distill") else 0.0,
        )
    else:
        macro_agent = HeuristicNoSlAgent(meta)

    combat_model: Sts2CombatActorCritic | None = None
    if combat_ckpt and Path(combat_ckpt).exists():
        payload = torch.load(combat_ckpt, map_location=device, weights_only=True)
        cfg = payload.get("config") or {}
        combat_model = Sts2CombatActorCritic(
            d_model=int(cfg.get("d_model", 160)),
            n_heads=int(cfg.get("n_heads", 4)),
            n_layers=int(cfg.get("n_layers", 2)),
        ).to(device)
        combat_model.load_state_dict(payload["state_dict"])
        combat_model.eval()

    combat_searcher = NeuralGuidedCombatSearch(
        meta=meta,
        combat_model=combat_model,
        device=device,
        beam_width=20,
        max_depth=6,
        neural_prior_weight=10.0,
        ismc_samples=4,
        seed=hash(tuple(jobs[:2])) & 0xFFFFFFFF,
    )

    # STRICT RULE: Evaluation NEVER enables --allow-debug!
    allow_debug = (mode in ("bc", "ppo_train", "search_distill"))
    rng = random.Random(hash(tuple(jobs[:2])) & 0xFFFFFFFF)

    summaries: list[dict[str, Any]] = []
    combat_transitions: list[dict[str, Any]] = []
    macro_samples: list[dict[str, Any]] = []
    new_failure_saves: list[str] = []

    tmp_save = Path(f"/tmp/sts2_ckpt_{os.getpid()}.json")

    with Sts2HeadlessEnv(dll_path=Path(PREBUILT_DLL), quiet=True, lang="en", allow_debug=allow_debug) as env:
        for seed, ascension in jobs:
            macro_agent.reset_run_log()
            restarted_from_failure = False

            if allow_debug and failure_saves and rng.random() < fdr_prob:
                save_json = rng.choice(failure_saves)
                state = env.send({"cmd": "load_save", "json": save_json, "lang": "en"})
                if state.get("type") == "error":
                    state = env.start_run("Ironclad", ascension, seed)
                else:
                    restarted_from_failure = True
            else:
                state = env.start_run("Ironclad", ascension, seed)

            steps = 0
            errors = 0
            ep_combat: list[dict[str, Any]] = []
            ep_macro: list[tuple[list[float], list[list[float]]]] = []
            prev_floor_total = 0
            prev_hp = int((state.get("player") or {}).get("hp", 64))
            last_saved_floor = -1
            latest_save_json: str | None = None
            in_combat_prev = False
            combat_start_hp = prev_hp
            prev_enemy_hp = 0

            while state.get("decision") != "game_over" and steps < 2200:
                if state.get("type") == "error":
                    errors += 1
                    if errors >= 5:
                        break
                    state = env.step("proceed")
                    steps += 1
                    continue

                ctx = state.get("context") or {}
                cur_act = int(ctx.get("act", state.get("act", 1)))
                cur_fl = int(ctx.get("floor", state.get("floor", 0)))
                cur_total_fl = (cur_act - 1) * 17 + cur_fl
                p = state.get("player") or {}
                cur_hp = int(p.get("hp", prev_hp))
                dec = state.get("decision")

                # Snapshot pre-room save on deep floors (Act 1 Boss / Act 2 / Act 3) for Failure-Driven Restarts
                if (
                    allow_debug
                    and dec == "map_select"
                    and cur_total_fl >= 14
                    and cur_total_fl != last_saved_floor
                    and len(new_failure_saves) < 12
                ):
                    last_saved_floor = cur_total_fl
                    sv = env.send({"cmd": "write_continue_save", "path": str(tmp_save)})
                    if sv.get("success") and tmp_save.exists():
                        try:
                            latest_save_json = tmp_save.read_text(encoding="utf-8")
                        except Exception:
                            pass

                # Floor clear reward attached to most recent combat step
                if cur_total_fl > prev_floor_total and ep_combat:
                    floor_bonus = 0.35
                    if cur_act > (prev_floor_total // 17) + 1:
                        floor_bonus += 3.0 if cur_act == 2 else 5.0
                    ep_combat[-1]["r"] += floor_bonus
                prev_floor_total = cur_total_fl

                if dec == "combat_play":
                    enemies = [e for e in (state.get("enemies") or []) if int(e.get("hp", 0)) > 0]
                    cur_enemy_hp = sum(int(e.get("hp", 0)) + int(e.get("block", 0)) for e in enemies)

                    if not in_combat_prev:
                        in_combat_prev = True
                        combat_start_hp = cur_hp
                        prev_enemy_hp = cur_enemy_hp
                    elif ep_combat:
                        # Step shaping: reward dealing damage & penalize taking HP damage
                        dmg_delta = max(0, prev_enemy_hp - cur_enemy_hp)
                        hp_delta = cur_hp - prev_hp
                        ep_combat[-1]["r"] += (dmg_delta * 0.008) + (hp_delta * 0.04)
                        prev_enemy_hp = cur_enemy_hp

                    obs = encode_combat_obs(state, meta)

                    if mode in ("search_distill", "eval_search"):
                        action, action_args = combat_searcher.choose_action(state)
                        if mode == "search_distill":
                            aid = encode_expert_combat_action(action, action_args, obs)
                            ep_combat.append({
                                "g": obs["g"],
                                "h": obs["hand"],
                                "e": obs["enemies"],
                                "p": obs["potions"],
                                "m": obs["mask"],
                                "a": aid,
                                "logp": 0.0,
                                "v": 0.0,
                                "r": 0.0,
                            })
                    elif mode == "bc" or combat_model is None:
                        action, action_args = macro_agent.act(state)
                        aid = encode_expert_combat_action(action, action_args, obs)
                        if mode == "bc":
                            ep_combat.append({
                                "g": obs["g"],
                                "h": obs["hand"],
                                "e": obs["enemies"],
                                "p": obs["potions"],
                                "m": obs["mask"],
                                "a": aid,
                                "logp": 0.0,
                                "v": 0.0,
                                "r": 0.0,
                            })
                    else:
                        aid, logp, val = combat_model.act_single(
                            obs, device=device, deterministic=(mode == "eval")
                        )
                        action, action_args = decode_combat_action(aid, obs)
                        if mode == "ppo_train":
                            ep_combat.append({
                                "g": obs["g"],
                                "h": obs["hand"],
                                "e": obs["enemies"],
                                "p": obs["potions"],
                                "m": obs["mask"],
                                "a": aid,
                                "logp": logp,
                                "v": val,
                                "r": 0.0,
                            })
                else:
                    if in_combat_prev:
                        in_combat_prev = False
                        if ep_combat:
                            # Combat victory shaping!
                            hp_diff = cur_hp - combat_start_hp
                            ep_combat[-1]["r"] += 1.2 + 0.025 * hp_diff

                    if not restarted_from_failure and mode in ("bc", "ppo_train", "search_distill") and dec in ("card_reward", "map_select", "rest_site", "shop"):
                        ep_macro.append(encode_entity_macro_sample(state, meta))

                    if dec == "card_select" and str(ctx.get("room_type", "")) in ("Monster", "Elite", "Boss"):
                        action, action_args = choose_combat_card_select(state, meta)
                    else:
                        action, action_args = macro_agent.act(state)

                prev_hp = cur_hp
                state = env.step(action, action_args)
                steps += 1

            ctx = state.get("context") or {}
            act = int(ctx.get("act", state.get("act", 1)))
            floor = int(ctx.get("floor", state.get("floor", 0)))
            victory = bool(state.get("victory", False))
            completed = state.get("decision") == "game_over"
            total_floor = (act - 1) * 17 + floor

            if ep_combat:
                ep_combat[-1]["r"] += 15.0 if victory else -3.0
                if mode == "ppo_train":
                    advs, rets = _compute_gae(
                        [t["r"] for t in ep_combat], [t["v"] for t in ep_combat]
                    )
                    for t, adv, ret in zip(ep_combat, advs, rets):
                        t["adv"] = adv
                        t["ret"] = ret
                elif mode in ("bc", "search_distill"):
                    # Discounted Monte Carlo returns for value head warm-start / distillation
                    ret = 0.0
                    for t in reversed(ep_combat):
                        ret = t["r"] + 0.99 * ret
                        t["ret"] = ret
                        t["adv"] = 0.0
                combat_transitions.extend(ep_combat)

            if not victory and latest_save_json and total_floor >= 14 and len(new_failure_saves) < 12:
                new_failure_saves.append(latest_save_json)

            if not restarted_from_failure and ep_macro:
                y_vec = [
                    1.0 if victory else 0.0,
                    1.0 if (act >= 2 or victory) else 0.0,
                    1.0 if (act >= 3 or victory) else 0.0,
                    1.0 if victory else 0.0,
                    min(1.0, total_floor / 52.0),
                ]
                for gv, cv in ep_macro:
                    macro_samples.append({"seed": seed, "g": gv, "c": cv, "y": y_vec})

            if not restarted_from_failure:
                summaries.append({
                    "seed": seed,
                    "ascension": ascension,
                    "completed": completed,
                    "victory": victory,
                    "act": act,
                    "floor": floor,
                    "total_floor": total_floor,
                    "steps": steps,
                    "errors": errors,
                })

    if tmp_save.exists():
        try:
            tmp_save.unlink()
        except Exception:
            pass

    return {
        "summaries": summaries,
        "combat_transitions": combat_transitions,
        "macro_samples": macro_samples,
        "new_failure_saves": new_failure_saves,
    }


@app.function(
    image=sts2_image,
    cpu=4.0,
    memory=4096,
    timeout=600,
    volumes={"/vol/gamebin": gamebin_vol, "/vol/runs": runs_vol},
)
def ppo_rollout_worker(
    worker_id: int,
    jobs: list[tuple[str, int]],
    mode: str,
    macro_ckpt: str | None = None,
    combat_ckpt: str | None = None,
    combat_shard_out: str | None = None,
    macro_shard_out: str | None = None,
    fdr_prob: float = 0.0,
) -> dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    _link_gamebin()
    runs_vol.reload()

    failure_saves: list[str] = []
    if fdr_prob > 0.0 and mode in ("ppo_train", "search_distill"):
        fdir = Path(FAILURE_POOL_DIR)
        if fdir.exists():
            files = sorted(fdir.glob("*.json"))
            rng = random.Random(worker_id + int(time.time()))
            rng.shuffle(files)
            for f in files[:64]:
                try:
                    failure_saves.append(f.read_text(encoding="utf-8"))
                except Exception:
                    pass

    n_sub = max(1, min(4, len(jobs)))
    chunks: list[list[tuple[str, int]]] = [[] for _ in range(n_sub)]
    for i, j in enumerate(jobs):
        chunks[i % n_sub].append(j)

    all_sums: list[dict[str, Any]] = []
    all_combat: list[dict[str, Any]] = []
    all_macro: list[dict[str, Any]] = []
    all_fdr: list[str] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_sub) as ex:
        tasks = [
            (chunks[k], mode, macro_ckpt, combat_ckpt, failure_saves, fdr_prob)
            for k in range(n_sub)
        ]
        for res in ex.map(_subproc_rollout, tasks):
            all_sums.extend(res["summaries"])
            all_combat.extend(res["combat_transitions"])
            all_macro.extend(res["macro_samples"])
            all_fdr.extend(res["new_failure_saves"])

    committed = False
    if combat_shard_out and all_combat:
        p = Path(combat_shard_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Pack compactly as tensors to keep disk I/O fast
        packed = {
            "g": torch.tensor([x["g"] for x in all_combat], dtype=torch.float32),
            "h": torch.tensor([x["h"] for x in all_combat], dtype=torch.float32),
            "e": torch.tensor([x["e"] for x in all_combat], dtype=torch.float32),
            "p": torch.tensor([x["p"] for x in all_combat], dtype=torch.float32),
            "m": torch.tensor([x["m"] for x in all_combat], dtype=torch.bool),
            "a": torch.tensor([x["a"] for x in all_combat], dtype=torch.long),
            "logp": torch.tensor([x["logp"] for x in all_combat], dtype=torch.float32),
            "adv": torch.tensor([x["adv"] for x in all_combat], dtype=torch.float32),
            "ret": torch.tensor([x["ret"] for x in all_combat], dtype=torch.float32),
        }
        torch.save(packed, p)
        committed = True

    if macro_shard_out and all_macro:
        mp = Path(macro_shard_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(all_macro, mp)
        committed = True

    if all_fdr and mode in ("bc", "ppo_train", "search_distill"):
        fdir = Path(FAILURE_POOL_DIR)
        fdir.mkdir(parents=True, exist_ok=True)
        # Keep rotating ring buffer of up to 240 failure checkpoints
        for idx, sv_json in enumerate(all_fdr[:12]):
            slot = (worker_id * 12 + idx) % 240
            (fdir / f"fdr_{slot:04d}.json").write_text(sv_json, encoding="utf-8")
        committed = True

    if committed:
        runs_vol.commit()

    return {
        "worker_id": worker_id,
        "summaries": all_sums,
        "num_combat_steps": len(all_combat),
        "num_macro_samples": len(all_macro),
        "num_fdr_saved": len(all_fdr),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@app.function(
    image=sts2_image,
    gpu="A10G",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol/runs": runs_vol},
)
def train_macro_gpu(
    shard_dirs: list[str],
    out_ckpt: str,
    init_ckpt: str | None = None,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 6e-4,
) -> dict[str, Any]:
    """Co-train Relic-aware Sts2EntityValueNet on A10G GPU over rolling macro trajectory shards."""
    import sys
    import torch
    import torch.nn as nn

    sys.path.insert(0, "/workspace/python")
    from sts2_ai.neural_net import Sts2EntityValueNet, collate_entity_batch

    t0 = time.perf_counter()
    runs_vol.reload()

    rows: list[dict[str, Any]] = []
    for sdir in shard_dirs:
        p = Path(sdir)
        if not p.exists():
            continue
        for f in sorted(p.glob("*.pt")):
            rows.extend(torch.load(f, map_location="cpu", weights_only=False))

    if len(rows) < 200:
        return {"status": "too_few_samples", "samples": len(rows)}

    seeds = sorted({r["seed"] for r in rows})
    rng = random.Random(42)
    rng.shuffle(seeds)
    val_seeds = set(seeds[: max(1, len(seeds) // 10)])
    tr_rows = [r for r in rows if r["seed"] not in val_seeds]
    va_rows = [r for r in rows if r["seed"] in val_seeds]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Sts2EntityValueNet(d_model=128, n_heads=4, n_layers=2).to(device)
    if init_ckpt and Path(init_ckpt).exists():
        prev = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(prev["state_dict"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    mse_none = nn.MSELoss(reduction="none")

    def run_ep(data_rows: list[dict[str, Any]], train: bool) -> float:
        model.train(train)
        if train:
            rng.shuffle(data_rows)
        tot = 0.0
        nb = 0
        for i in range(0, len(data_rows), batch_size):
            batch = data_rows[i : i + batch_size]
            g, c, mask = collate_entity_batch([(r["g"], r["c"]) for r in batch], device)
            y = torch.tensor([r["y"] for r in batch], dtype=torch.float32, device=device)
            # Victory & Act 3 importance weighting so rare deep/winning runs strongly calibrate V_theta(s)
            w = 1.0 + 1.5 * y[:, 2] + 5.0 * y[:, 0]  # [B]
            w = w / w.mean().clamp(min=1e-6)
            with torch.set_grad_enabled(train):
                logits = model(g, c, mask)
                l_win = bce_none(logits[:, 0], y[:, 0])
                l_act = bce_none(logits[:, 1:4], y[:, 1:4]).mean(dim=-1)
                l_prog = mse_none(torch.sigmoid(logits[:, 4]), y[:, 4])
                loss = ((1.8 * l_win + 1.0 * l_act + 0.8 * l_prog) * w).mean()
                if train:
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            tot += float(loss.item())
            nb += 1
        return tot / max(1, nb)

    best_val = 1e9
    best_sd = None
    for _ in range(epochs):
        run_ep(tr_rows, True)
        vl = run_ep(va_rows, False)
        sched.step()
        if vl < best_val:
            best_val = vl
            best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    out_p = Path(out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sd_cpu = best_sd or {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "config": {"d_model": 128, "n_heads": 4, "n_layers": 2},
        "state_dict": sd_cpu,
    }
    torch.save(payload, out_p)
    torch.save(payload, out_p.parent / "entity_value_v2_latest.pt")

    # Also auto-export pure-C# `.sts2w` binary weights for Sts2AssistantMod
    try:
        import struct

        sts2w_path = out_p.parent / "entity_value_v2_latest.sts2w"
        card_dim = int(sd_cpu["card_proj.0.weight"].shape[1])
        global_dim = int(sd_cpu["global_proj.0.weight"].shape[1])
        with sts2w_path.open("wb") as fh:
            fh.write(b"S2VN")
            fh.write(struct.pack("<7i", 1, card_dim, global_dim, 128, 4, 2, len(sd_cpu)))
            for k, tensor in sd_cpu.items():
                t = tensor.detach().cpu().contiguous().to(torch.float32)
                kb = k.encode("utf-8")
                fh.write(struct.pack("<i", len(kb)))
                fh.write(kb)
                fh.write(struct.pack("<i", len(t.shape)))
                for dim in t.shape:
                    fh.write(struct.pack("<i", int(dim)))
                fh.write(t.numpy().tobytes())
    except Exception:
        pass
    runs_vol.commit()
    return {
        "status": "ok",
        "samples": len(tr_rows),
        "best_val_loss": round(best_val, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ckpt": str(out_p),
    }


@app.function(
    image=sts2_image,
    gpu="A10G",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol/runs": runs_vol},
)
def train_combat_gpu(
    shard_dir: str,
    out_ckpt: str,
    init_ckpt: str | None = None,
    algo: str = "ppo",  # "bc" | "ppo" | "distill"
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 3e-4,
    clip_eps: float = 0.2,
    ent_coef: float = 0.015,
    kl_coef: float = 0.04,
    d_model: int = 160,
) -> dict[str, Any]:
    import copy
    import sys
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical

    sys.path.insert(0, "/workspace/python")
    from sts2_ai.ppo_net import Sts2CombatActorCritic

    t0 = time.perf_counter()
    runs_vol.reload()

    files = sorted(Path(shard_dir).glob("*.pt"))
    if not files:
        return {"status": "empty_shards"}

    blobs = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    g = torch.cat([b["g"] for b in blobs], dim=0)
    h = torch.cat([b["h"] for b in blobs], dim=0)
    e = torch.cat([b["e"] for b in blobs], dim=0)
    p = torch.cat([b["p"] for b in blobs], dim=0)
    m = torch.cat([b["m"] for b in blobs], dim=0)
    a = torch.cat([b["a"] for b in blobs], dim=0)
    old_logp = torch.cat([b["logp"] for b in blobs], dim=0)
    adv = torch.cat([b["adv"] for b in blobs], dim=0)
    ret = torch.cat([b["ret"] for b in blobs], dim=0)

    n = g.shape[0]
    if algo == "ppo":
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Sts2CombatActorCritic(d_model=d_model, n_heads=4, n_layers=2).to(device)
    ref_model: Sts2CombatActorCritic | None = None
    if init_ckpt and Path(init_ckpt).exists():
        prev = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(prev["state_dict"])
        if kl_coef > 0.0 and algo in ("ppo", "distill"):
            ref_model = copy.deepcopy(model).eval()
            for param in ref_model.parameters():
                param.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    huber = nn.SmoothL1Loss()

    last_pi_loss = 0.0
    last_v_loss = 0.0
    last_ent = 0.0
    last_acc = 0.0

    for _ in range(epochs):
        perm = torch.randperm(n)
        pi_sum = v_sum = ent_sum = acc_sum = 0.0
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            bg = g[idx].to(device)
            bh = h[idx].to(device)
            be = e[idx].to(device)
            bp = p[idx].to(device)
            bm = m[idx].to(device)
            ba = a[idx].to(device)
            bret = ret[idx].to(device)

            logits, val = model(bg, bh, be, bp, bm)
            dist = Categorical(logits=logits)
            ent = dist.entropy().mean()

            kl_pen = torch.tensor(0.0, device=device)
            if ref_model is not None:
                with torch.no_grad():
                    ref_logits, _ = ref_model(bg, bh, be, bp, bm)
                ref_probs = torch.softmax(ref_logits, dim=-1)
                cur_log_probs = torch.log_softmax(logits, dim=-1)
                ref_log_probs = torch.log_softmax(ref_logits, dim=-1)
                kl_pen = (ref_probs * (ref_log_probs - cur_log_probs)).sum(dim=-1).mean()

            if algo in ("bc", "distill"):
                pi_loss = ce(logits, ba)
                v_loss = huber(val, bret)
                loss = pi_loss + 0.30 * v_loss + (0.02 * kl_pen if algo == "distill" else 0.0)
                acc_sum += float((logits.argmax(dim=-1) == ba).float().mean().item())
            else:
                bold = old_logp[idx].to(device)
                badv = adv[idx].to(device)
                new_logp = dist.log_prob(ba)
                ratio = torch.exp((new_logp - bold).clamp(-10.0, 10.0))
                surr1 = ratio * badv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = huber(val, bret)
                loss = pi_loss + 0.5 * v_loss - ent_coef * ent + kl_coef * kl_pen

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

            pi_sum += float(pi_loss.item())
            v_sum += float(v_loss.item())
            ent_sum += float(ent.item())
            nb += 1

        last_pi_loss = pi_sum / max(1, nb)
        last_v_loss = v_sum / max(1, nb)
        last_ent = ent_sum / max(1, nb)
        last_acc = acc_sum / max(1, nb) if algo in ("bc", "distill") else 0.0

    out_p = Path(out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {"d_model": d_model, "n_heads": 4, "n_layers": 2},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "algo": algo,
        "steps": n,
    }
    torch.save(payload, out_p)
    torch.save(payload, out_p.parent / "combat_ppo_v2_latest.pt")
    runs_vol.commit()

    return {
        "status": "ok",
        "algo": algo,
        "steps": n,
        "pi_loss": round(last_pi_loss, 4),
        "v_loss": round(last_v_loss, 4),
        "entropy": round(last_ent, 4),
        "bc_acc": round(last_acc, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ckpt": str(out_p),
    }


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


@app.function(
    image=sts2_image,
    cpu=1.0,
    memory=2048,
    timeout=10800,
    volumes={"/vol/runs": runs_vol},
)
def run_v2_sprint(
    force_prebuild: bool = True,
    bc_games: int = 600,
    ppo_iters: int = 20,
    ppo_games: int = 800,
    eval_games: int = 200,
    eval_every: int = 2,
    macro_every: int = 4,
    workers: int = 16,
    d_model: int = 160,
) -> dict[str, Any]:
    """Cloud-side sprint orchestrator so `modal run --detach` survives laptop sleep."""
    runs_vol.reload()
    hist_path = Path("/vol/runs/ckpts_v2/sprint_history.jsonl")
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    def _log_hist(rec: dict[str, Any]) -> None:
        runs_vol.reload()
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        runs_vol.commit()

    ledger = budget_rpc.remote("check")
    print(f"=== Budget Start: ${ledger['total_estimated_usd']:.4f} / ${ledger['hard_stop_budget_usd']:.2f} ===")

    pb = prebuild_headless.remote(force=force_prebuild)
    print(f"[Prebuild] {pb}")
    if pb.get("status") == "built":
        budget_rpc.remote("record", {
            "job_name": "prebuild_headless_v3",
            "wall_seconds": pb["elapsed_s"],
            "num_containers": 1,
            "cpu_cores": 4.0,
            "mem_gib": 4.0,
        })

    macro_ckpt: str | None = None
    macro_shard_history: list[str] = []

    def run_workers(
        jobs: list[tuple[str, int]],
        mode: str,
        cur_macro_ckpt: str | None,
        combat_ckpt: str | None,
        combat_dir: str | None,
        macro_dir: str | None,
        fdr_prob: float,
        tag: str,
    ) -> list[dict[str, Any]]:
        budget_rpc.remote("check")
        w = max(1, min(workers, len(jobs)))
        chunks: list[list[tuple[str, int]]] = [[] for _ in range(w)]
        for i, jb in enumerate(jobs):
            chunks[i % w].append(jb)
        t0 = time.perf_counter()
        tasks = [
            (
                wid,
                chunks[wid],
                mode,
                cur_macro_ckpt,
                combat_ckpt,
                f"{combat_dir}/w{wid:03d}.pt" if combat_dir else None,
                f"{macro_dir}/w{wid:03d}.pt" if macro_dir else None,
                fdr_prob,
            )
            for wid in range(w)
        ]
        res = list(ppo_rollout_worker.starmap(tasks))
        wall = time.perf_counter() - t0
        sum_w = sum(r["elapsed_s"] for r in res)
        c_steps = sum(r["num_combat_steps"] for r in res)
        fdr_cnt = sum(r["num_fdr_saved"] for r in res)
        sums = [s for r in res for s in r["summaries"]]
        print(
            f"[{tag}] {len(sums)} fresh runs in {wall:.1f}s | "
            f"{c_steps} combat steps | +{fdr_cnt} FDR checkpoints"
        )
        budget_rpc.remote("record", {
            "job_name": tag,
            "wall_seconds": sum_w / max(1, w),
            "num_containers": w,
            "cpu_cores": 4.0,
            "mem_gib": 4.0,
            "notes": f"{len(sums)} runs, {c_steps} combat steps",
        })
        return sums

    # ─── Stage A: BC Warm-Start (v2 Buff+Relic Features) + Initial Macro Value Net ───
    print("\n================ STAGE A: V2 BC WARM-START (BUFF+RELIC) + MACRO INIT ================")
    bc_jobs = (
        [(f"v2_bc_a0_{i:05d}", 0) for i in range(bc_games // 2)]
        + [(f"v2_bc_a5_{i:05d}", 5) for i in range(bc_games // 4)]
        + [(f"v2_bc_a10_{i:05d}", 10) for i in range(bc_games - (bc_games // 2) - (bc_games // 4))]
    )
    bc_macro_dir = "/vol/runs/shards_v2/bc_00"
    bc_sums = run_workers(
        bc_jobs,
        mode="bc",
        cur_macro_ckpt=None,
        combat_ckpt=None,
        combat_dir="/vol/runs/ppo_shards_v2/bc_00",
        macro_dir=bc_macro_dir,
        fdr_prob=0.0,
        tag="v2_bc_collect",
    )
    macro_shard_history.append(bc_macro_dir)
    _summarize([s for s in bc_sums if s["ascension"] == 0], "V2 BC Expert A0")
    _summarize([s for s in bc_sums if s["ascension"] == 10], "V2 BC Expert A10")

    budget_rpc.remote("check")
    combat_ckpt = "/vol/runs/ckpts_v2/combat_bc_v2.pt"
    bc_train = train_combat_gpu.remote(
        shard_dir="/vol/runs/ppo_shards_v2/bc_00",
        out_ckpt=combat_ckpt,
        init_ckpt=None,
        algo="bc",
        epochs=12,
        batch_size=512,
        lr=1e-3,
        d_model=d_model,
    )
    print(f"[A10G V2 BC Train] {json.dumps(bc_train)}")
    budget_rpc.remote("record", {
        "job_name": "v2_train_combat_bc",
        "wall_seconds": bc_train.get("elapsed_s", 10.0),
        "num_containers": 1,
        "cpu_cores": 4.0,
        "mem_gib": 16.0,
        "gpu": "A10G",
        "notes": f"bc_acc={bc_train.get('bc_acc')}",
    })

    # Train initial v2 Relic-aware Macro Value Net
    budget_rpc.remote("check")
    macro_ckpt = "/vol/runs/ckpts_v2/entity_value_v2_00.pt"
    m_tr = train_macro_gpu.remote(
        shard_dirs=macro_shard_history,
        out_ckpt=macro_ckpt,
        init_ckpt=None,
        epochs=16,
        lr=8e-4,
    )
    print(f"[A10G V2 Macro Init] {json.dumps(m_tr)}")
    budget_rpc.remote("record", {
        "job_name": "v2_train_macro_00",
        "wall_seconds": m_tr.get("elapsed_s", 10.0),
        "num_containers": 1,
        "cpu_cores": 4.0,
        "mem_gib": 16.0,
        "gpu": "A10G",
    })

    eval_jobs = (
        [(f"heldout_a10_{i + 1:04d}", 10) for i in range(eval_games)]
        + [(f"heldout_a0_{i + 1:04d}", 0) for i in range(min(100, eval_games))]
    )
    ev0 = run_workers(
        eval_jobs, mode="eval", cur_macro_ckpt=macro_ckpt, combat_ckpt=combat_ckpt,
        combat_dir=None, macro_dir=None, fdr_prob=0.0, tag="v2_eval_bc",
    )
    s0_a10 = _summarize([s for s in ev0 if s["ascension"] == 10], "V2 BC HELD-OUT A10 (Strict No-SL)")
    s0_a0 = _summarize([s for s in ev0 if s["ascension"] == 0], "V2 BC HELD-OUT A0 (Strict No-SL)")
    _log_hist({"iter": 0, "stage": "bc", "a10": s0_a10, "a0": s0_a0, "spend_usd": budget_rpc.remote("status")["total_estimated_usd"]})

    # ─── Stage B: 20-Iter Joint Macro + Combat MaskablePPO + FDR Sprint ───
    for it in range(1, ppo_iters + 1):
        print(f"\n================ STAGE B: V2 JOINT PPO + FDR ITER {it}/{ppo_iters} ================")
        frac_a0 = 0.40 if it <= 6 else (0.25 if it <= 12 else 0.15)
        frac_a5 = 0.20 if it <= 12 else 0.15
        n_a0 = int(ppo_games * frac_a0)
        n_a5 = int(ppo_games * frac_a5)
        n_a10 = ppo_games - n_a0 - n_a5
        ppo_jobs = (
            [(f"v2_ppo{it}_a0_{i:05d}", 0) for i in range(n_a0)]
            + [(f"v2_ppo{it}_a5_{i:05d}", 5) for i in range(n_a5)]
            + [(f"v2_ppo{it}_a10_{i:05d}", 10) for i in range(n_a10)]
        )
        c_shard = f"/vol/runs/ppo_shards_v2/ppo_{it:02d}"
        m_shard = f"/vol/runs/shards_v2/ppo_{it:02d}"
        run_workers(
            ppo_jobs,
            mode="ppo_train",
            cur_macro_ckpt=macro_ckpt,
            combat_ckpt=combat_ckpt,
            combat_dir=c_shard,
            macro_dir=m_shard,
            fdr_prob=0.35,
            tag=f"v2_ppo_rollout_{it:02d}",
        )
        macro_shard_history.append(m_shard)

        budget_rpc.remote("check")
        next_c_ckpt = f"/vol/runs/ckpts_v2/combat_ppo_v2_{it:02d}.pt"
        lr_cur = 2.5e-4 if it <= 10 else 1.5e-4
        tr = train_combat_gpu.remote(
            shard_dir=c_shard,
            out_ckpt=next_c_ckpt,
            init_ckpt=combat_ckpt,
            algo="ppo",
            epochs=4,
            batch_size=512,
            lr=lr_cur,
            clip_eps=0.2,
            ent_coef=0.015 if it <= 12 else 0.008,
            d_model=d_model,
        )
        print(f"[A10G V2 PPO Iter {it}] {json.dumps(tr)}")
        budget_rpc.remote("record", {
            "job_name": f"v2_train_combat_ppo_{it:02d}",
            "wall_seconds": tr.get("elapsed_s", 10.0),
            "num_containers": 1,
            "cpu_cores": 4.0,
            "mem_gib": 16.0,
            "gpu": "A10G",
            "notes": f"steps={tr.get('steps')}, ent={tr.get('entropy')}",
        })
        combat_ckpt = next_c_ckpt

        # Jointly refresh Macro Entity Value Net every `macro_every` iterations
        if it % macro_every == 0:
            budget_rpc.remote("check")
            next_m_ckpt = f"/vol/runs/ckpts_v2/entity_value_v2_{it:02d}.pt"
            mtr = train_macro_gpu.remote(
                shard_dirs=macro_shard_history[-4:],
                out_ckpt=next_m_ckpt,
                init_ckpt=macro_ckpt,
                epochs=14,
                lr=4e-4,
            )
            print(f"[A10G V2 Macro Co-Train Iter {it}] {json.dumps(mtr)}")
            budget_rpc.remote("record", {
                "job_name": f"v2_train_macro_{it:02d}",
                "wall_seconds": mtr.get("elapsed_s", 10.0),
                "num_containers": 1,
                "cpu_cores": 4.0,
                "mem_gib": 16.0,
                "gpu": "A10G",
            })
            macro_ckpt = next_m_ckpt

        if it % eval_every == 0 or it == ppo_iters:
            ev = run_workers(
                eval_jobs,
                mode="eval",
                cur_macro_ckpt=macro_ckpt,
                combat_ckpt=combat_ckpt,
                combat_dir=None,
                macro_dir=None,
                fdr_prob=0.0,
                tag=f"v2_eval_ppo_{it:02d}",
            )
            sa10 = _summarize([s for s in ev if s["ascension"] == 10], f"V2 PPO{it} HELD-OUT A10 (Strict No-SL)")
            sa0 = _summarize([s for s in ev if s["ascension"] == 0], f"V2 PPO{it} HELD-OUT A0 (Strict No-SL)")
            _log_hist({"iter": it, "stage": "ppo", "a10": sa10, "a0": sa0, "spend_usd": budget_rpc.remote("status")["total_estimated_usd"]})

    final_ledger = budget_rpc.remote("status")
    print(
        f"\n=== V2 20-ITER SPRINT DONE | Total Estimated Modal Spend: "
        f"${final_ledger['total_estimated_usd']:.4f} / ${final_ledger['hard_stop_budget_usd']:.2f} ==="
    )
    return {"final_spend_usd": final_ledger["total_estimated_usd"], "combat_ckpt": combat_ckpt, "macro_ckpt": macro_ckpt}


@app.function(
    image=sts2_image,
    cpu=2.0,
    memory=2048,
    timeout=300,
    volumes={"/vol/runs": runs_vol},
)
def export_sts2w_modal(pt_path: str, out_sts2w: str) -> dict[str, Any]:
    """Convert any Sts2EntityValueNet `.pt` on Modal volume into pure-C# `.sts2w` binary format."""
    import struct
    import torch

    runs_vol.reload()
    p = Path(pt_path)
    if not p.exists():
        return {"status": "not_found", "path": pt_path}
    payload = torch.load(p, map_location="cpu", weights_only=True)
    sd = payload["state_dict"] if "state_dict" in payload else payload
    cfg = payload.get("config") or {}
    card_dim = int(sd["card_proj.0.weight"].shape[1])
    global_dim = int(sd["global_proj.0.weight"].shape[1])
    d_model = int(cfg.get("d_model", sd["card_proj.0.weight"].shape[0]))
    n_heads = int(cfg.get("n_heads", 4))
    n_layers = int(cfg.get("n_layers", 2))

    out_p = Path(out_sts2w)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as fh:
        fh.write(b"S2VN")
        fh.write(struct.pack("<7i", 1, card_dim, global_dim, d_model, n_heads, n_layers, len(sd)))
        for k, tensor in sd.items():
            t = tensor.detach().cpu().contiguous().to(torch.float32)
            kb = k.encode("utf-8")
            fh.write(struct.pack("<i", len(kb)))
            fh.write(kb)
            fh.write(struct.pack("<i", len(t.shape)))
            for dim in t.shape:
                fh.write(struct.pack("<i", int(dim)))
            fh.write(t.numpy().tobytes())
    runs_vol.commit()
    return {
        "status": "ok",
        "out": str(out_p),
        "bytes": out_p.stat().st_size,
        "card_dim": card_dim,
        "global_dim": global_dim,
        "d_model": d_model,
    }


@app.function(
    image=sts2_image,
    cpu=1.0,
    memory=2048,
    timeout=10800,
    volumes={"/vol/runs": runs_vol},
)
def run_v3_sprint(
    init_combat_ckpt: str = "/vol/runs/ckpts_v2/combat_ppo_v2_12.pt",
    init_macro_ckpt: str = "/vol/runs/ckpts_v2/entity_value_v2_12.pt",
    iters: int = 16,
    distill_games: int = 600,
    ppo_games: int = 700,
    eval_games: int = 200,
    eval_every: int = 2,
    macro_every: int = 2,
    workers: int = 16,
    d_model: int = 160,
) -> dict[str, Any]:
    """V3 Cloud Orchestrator: ISMC Search-Distillation + KL-Anchored PPO + Victory-Weighted Macro + Best-Model Gating."""
    import shutil

    runs_vol.reload()
    out_dir = Path("/vol/runs/ckpts_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "sprint_v3_history.jsonl"

    def _log_hist(rec: dict[str, Any]) -> None:
        runs_vol.reload()
        out_dir.mkdir(parents=True, exist_ok=True)
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        runs_vol.commit()

    def _score_eval(sa10: dict[str, Any], sa0: dict[str, Any]) -> float:
        return (
            sa10["win_rate_pct"] * 100.0
            + sa10["act3_pct"] * 12.0
            + sa10["act2_pct"] * 2.5
            + sa10["avg_floor"] * 1.5
            + 0.35 * (sa0["win_rate_pct"] * 100.0 + sa0["act3_pct"] * 6.0 + sa0["act2_pct"] * 1.0 + sa0["avg_floor"])
        )

    ledger = budget_rpc.remote("check")
    print(f"=== V3 Sprint Budget Start: ${ledger['total_estimated_usd']:.4f} / ${ledger['hard_stop_budget_usd']:.2f} ===")

    # Ensure headless DLL is prebuilt
    pb = prebuild_headless.remote(force=False)
    print(f"[Prebuild] {pb}")

    # Export v2 peak macro weights to `.sts2w` right away for Mod deployment
    exp0 = export_sts2w_modal.remote(init_macro_ckpt, "/vol/runs/ckpts_v3/entity_value_best.sts2w")
    print(f"[Export v2 peak .sts2w] {exp0}")

    combat_ckpt = init_combat_ckpt
    macro_ckpt = init_macro_ckpt
    best_combat_ckpt = str(out_dir / "combat_best.pt")
    best_macro_ckpt = str(out_dir / "entity_value_best.pt")

    runs_vol.reload()
    if Path(combat_ckpt).exists():
        shutil.copy2(combat_ckpt, best_combat_ckpt)
    if Path(macro_ckpt).exists():
        shutil.copy2(macro_ckpt, best_macro_ckpt)
    runs_vol.commit()

    macro_shard_history: list[str] = []

    def run_workers(
        jobs: list[tuple[str, int]],
        mode: str,
        cur_macro_ckpt: str | None,
        cur_combat_ckpt: str | None,
        combat_dir: str | None,
        macro_dir: str | None,
        fdr_prob: float,
        tag: str,
    ) -> list[dict[str, Any]]:
        budget_rpc.remote("check")
        w = max(1, min(workers, len(jobs)))
        chunks: list[list[tuple[str, int]]] = [[] for _ in range(w)]
        for i, jb in enumerate(jobs):
            chunks[i % w].append(jb)
        t0 = time.perf_counter()
        tasks = [
            (
                wid,
                chunks[wid],
                mode,
                cur_macro_ckpt,
                cur_combat_ckpt,
                f"{combat_dir}/w{wid:03d}.pt" if combat_dir else None,
                f"{macro_dir}/w{wid:03d}.pt" if macro_dir else None,
                fdr_prob,
            )
            for wid in range(w)
        ]
        res = list(ppo_rollout_worker.starmap(tasks))
        wall = time.perf_counter() - t0
        sum_w = sum(r["elapsed_s"] for r in res)
        c_steps = sum(r["num_combat_steps"] for r in res)
        fdr_cnt = sum(r["num_fdr_saved"] for r in res)
        sums = [s for r in res for s in r["summaries"]]
        print(f"[{tag}] {len(sums)} fresh runs in {wall:.1f}s | {c_steps} combat steps | +{fdr_cnt} FDR")
        budget_rpc.remote("record", {
            "job_name": tag,
            "wall_seconds": sum_w / max(1, w),
            "num_containers": w,
            "cpu_cores": 4.0,
            "mem_gib": 4.0,
            "notes": f"{len(sums)} runs, {c_steps} combat steps",
        })
        return sums

    eval_jobs = (
        [(f"heldout_a10_{i + 1:04d}", 10) for i in range(eval_games)]
        + [(f"heldout_a0_{i + 1:04d}", 0) for i in range(min(100, eval_games))]
    )

    # ─── Initial Dual Baseline Eval (Zero-Search vs Neural+ISMC Search) ───
    print("\n================ V3 BASELINE DUAL EVAL (FROM V2 PEAK) ================")
    ev_z0 = run_workers(eval_jobs, "eval", macro_ckpt, combat_ckpt, None, None, 0.0, "v3_eval0_zero")
    z0_a10 = _summarize([s for s in ev_z0 if s["ascension"] == 10], "V3-INIT ZERO-SEARCH HELD-OUT A10")
    z0_a0 = _summarize([s for s in ev_z0 if s["ascension"] == 0], "V3-INIT ZERO-SEARCH HELD-OUT A0")

    ev_s0 = run_workers(eval_jobs, "eval_search", macro_ckpt, combat_ckpt, None, None, 0.0, "v3_eval0_search")
    s0_a10 = _summarize([s for s in ev_s0 if s["ascension"] == 10], "V3-INIT NEURAL+ISMC HELD-OUT A10")
    s0_a0 = _summarize([s for s in ev_s0 if s["ascension"] == 0], "V3-INIT NEURAL+ISMC HELD-OUT A0")

    best_zero_score = _score_eval(z0_a10, z0_a0)
    best_search_score = _score_eval(s0_a10, s0_a0)
    _log_hist({
        "iter": 0, "stage": "init",
        "zero_a10": z0_a10, "zero_a0": z0_a0,
        "search_a10": s0_a10, "search_a0": s0_a0,
        "spend_usd": budget_rpc.remote("status")["total_estimated_usd"],
    })

    # ─── 16-Iter Alternating ISMC Search-Distillation + KL-Anchored PPO + Victory-Weighted Macro ───
    for it in range(1, iters + 1):
        is_distill = (it % 2 == 1)
        stage_name = "SEARCH_DISTILL" if is_distill else "KL_PPO"
        print(f"\n================ V3 ITER {it}/{iters} ({stage_name}) ================")

        n_games = distill_games if is_distill else ppo_games
        # Keep healthy A0 + A5 mix early so real Act 3 & Victory trajectories enter Macro buffer!
        frac_a0 = 0.45 if it <= 6 else (0.35 if it <= 12 else 0.25)
        frac_a5 = 0.20
        n_a0 = int(n_games * frac_a0)
        n_a5 = int(n_games * frac_a5)
        n_a10 = n_games - n_a0 - n_a5
        jobs = (
            [(f"v3_it{it}_a0_{i:05d}", 0) for i in range(n_a0)]
            + [(f"v3_it{it}_a5_{i:05d}", 5) for i in range(n_a5)]
            + [(f"v3_it{it}_a10_{i:05d}", 10) for i in range(n_a10)]
        )
        c_shard = f"/vol/runs/ppo_shards_v3/it_{it:02d}"
        m_shard = f"/vol/runs/shards_v3/it_{it:02d}"
        sums = run_workers(
            jobs,
            mode="search_distill" if is_distill else "ppo_train",
            cur_macro_ckpt=macro_ckpt,
            cur_combat_ckpt=combat_ckpt,
            combat_dir=c_shard,
            macro_dir=m_shard,
            fdr_prob=0.30 if is_distill else 0.35,
            tag=f"v3_rollout_{it:02d}_{stage_name.lower()}",
        )
        macro_shard_history.append(m_shard)
        _summarize([s for s in sums if s["ascension"] == 0], f"V3-IT{it} TRAIN A0 ({stage_name})")
        _summarize([s for s in sums if s["ascension"] == 10], f"V3-IT{it} TRAIN A10 ({stage_name})")

        # Combat update (Search Distillation on odd iters, KL-Anchored PPO on even iters)
        budget_rpc.remote("check")
        next_c_ckpt = f"/vol/runs/ckpts_v3/combat_v3_{it:02d}.pt"
        tr = train_combat_gpu.remote(
            shard_dir=c_shard,
            out_ckpt=next_c_ckpt,
            init_ckpt=combat_ckpt,
            algo="distill" if is_distill else "ppo",
            epochs=5 if is_distill else 4,
            batch_size=512,
            lr=3e-4 if is_distill else 1.5e-4,
            clip_eps=0.18,
            ent_coef=0.010,
            kl_coef=0.02 if is_distill else 0.05,
            d_model=d_model,
        )
        print(f"[A10G V3 Combat Iter {it} ({stage_name})] {json.dumps(tr)}")
        budget_rpc.remote("record", {
            "job_name": f"v3_train_combat_{it:02d}",
            "wall_seconds": tr.get("elapsed_s", 10.0),
            "num_containers": 1,
            "cpu_cores": 4.0,
            "mem_gib": 16.0,
            "gpu": "A10G",
            "notes": f"algo={tr.get('algo')}, acc={tr.get('bc_acc')}, ent={tr.get('entropy')}",
        })
        combat_ckpt = next_c_ckpt

        # Victory-weighted Macro Co-Train every `macro_every` iters
        if it % macro_every == 0:
            budget_rpc.remote("check")
            next_m_ckpt = f"/vol/runs/ckpts_v3/entity_value_v3_{it:02d}.pt"
            mtr = train_macro_gpu.remote(
                shard_dirs=macro_shard_history[-6:],
                out_ckpt=next_m_ckpt,
                init_ckpt=macro_ckpt,
                epochs=14,
                lr=3.5e-4,
            )
            print(f"[A10G V3 Macro Co-Train Iter {it}] {json.dumps(mtr)}")
            budget_rpc.remote("record", {
                "job_name": f"v3_train_macro_{it:02d}",
                "wall_seconds": mtr.get("elapsed_s", 10.0),
                "num_containers": 1,
                "cpu_cores": 4.0,
                "mem_gib": 16.0,
                "gpu": "A10G",
            })
            macro_ckpt = next_m_ckpt

        # Dual Held-Out Eval + Best-Model Gating
        if it % eval_every == 0 or it == iters:
            ev_z = run_workers(eval_jobs, "eval", macro_ckpt, combat_ckpt, None, None, 0.0, f"v3_eval{it:02d}_zero")
            za10 = _summarize([s for s in ev_z if s["ascension"] == 10], f"V3-IT{it} ZERO-SEARCH HELD-OUT A10")
            za0 = _summarize([s for s in ev_z if s["ascension"] == 0], f"V3-IT{it} ZERO-SEARCH HELD-OUT A0")

            ev_s = run_workers(eval_jobs, "eval_search", macro_ckpt, combat_ckpt, None, None, 0.0, f"v3_eval{it:02d}_search")
            sa10 = _summarize([s for s in ev_s if s["ascension"] == 10], f"V3-IT{it} NEURAL+ISMC HELD-OUT A10")
            sa0 = _summarize([s for s in ev_s if s["ascension"] == 0], f"V3-IT{it} NEURAL+ISMC HELD-OUT A0")

            z_score = _score_eval(za10, za0)
            s_score = _score_eval(sa10, sa0)
            gated = "kept"

            runs_vol.reload()
            if z_score > best_zero_score:
                best_zero_score = z_score
                shutil.copy2(combat_ckpt, best_combat_ckpt)
                gated = "new_best_combat"
            if s_score > best_search_score:
                best_search_score = s_score
                shutil.copy2(macro_ckpt, best_macro_ckpt)
                runs_vol.commit()
                export_sts2w_modal.remote(best_macro_ckpt, str(out_dir / "entity_value_best.sts2w"))
                gated = "new_best_both" if gated == "new_best_combat" else "new_best_macro"
            elif z_score < best_zero_score * 0.93 and s_score < best_search_score * 0.93:
                # Anti-drift rollback to best gated checkpoints!
                combat_ckpt = best_combat_ckpt
                macro_ckpt = best_macro_ckpt
                gated = "rolled_back_to_best"
            runs_vol.commit()

            print(f"[V3 Gating Iter {it}] z_score={z_score:.2f} (best={best_zero_score:.2f}) | s_score={s_score:.2f} (best={best_search_score:.2f}) -> {gated}")
            _log_hist({
                "iter": it, "stage": stage_name, "gated": gated,
                "zero_a10": za10, "zero_a0": za0,
                "search_a10": sa10, "search_a0": sa0,
                "spend_usd": budget_rpc.remote("status")["total_estimated_usd"],
            })

    final_ledger = budget_rpc.remote("status")
    print(
        f"\n=== V3 16-ITER SPRINT DONE | Total Estimated Modal Spend: "
        f"${final_ledger['total_estimated_usd']:.4f} / ${final_ledger['hard_stop_budget_usd']:.2f} ==="
    )
    return {
        "final_spend_usd": final_ledger["total_estimated_usd"],
        "best_combat_ckpt": best_combat_ckpt,
        "best_macro_ckpt": best_macro_ckpt,
        "best_sts2w": str(out_dir / "entity_value_best.sts2w"),
    }


@app.local_entrypoint()
def main(
    sprint: str = "v3",
    export_only: bool = False,
    export_pt: str = "/vol/runs/ckpts_v2/entity_value_v2_12.pt",
    export_out: str = "/vol/runs/ckpts_v2/entity_value_v2_12.sts2w",
    force_prebuild: bool = False,
    bc_games: int = 600,
    ppo_iters: int = 16,
    ppo_games: int = 700,
    distill_games: int = 600,
    eval_games: int = 200,
    eval_every: int = 2,
    macro_every: int = 2,
    workers: int = 16,
    d_model: int = 160,
):
    if export_only:
        res = export_sts2w_modal.remote(export_pt, export_out)
        print(f"[Export Done] {json.dumps(res, ensure_ascii=False)}")
        return

    if sprint == "v3":
        res = run_v3_sprint.remote(
            iters=ppo_iters,
            distill_games=distill_games,
            ppo_games=ppo_games,
            eval_games=eval_games,
            eval_every=eval_every,
            macro_every=macro_every,
            workers=workers,
            d_model=d_model,
        )
    else:
        res = run_v2_sprint.remote(
            force_prebuild=force_prebuild,
            bc_games=bc_games,
            ppo_iters=ppo_iters,
            ppo_games=ppo_games,
            eval_games=eval_games,
            eval_every=eval_every,
            macro_every=macro_every,
            workers=workers,
            d_model=d_model,
        )
    print(f"[Sprint Finished] {json.dumps(res, ensure_ascii=False)}")
