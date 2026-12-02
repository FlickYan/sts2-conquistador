"""Modal Cloud Distributed Self-Play & A10G Training Pipeline for STS2 Ironclad A10 No-SL AI.

Features:
- Prebuilt Linux .NET 9 `Sts2Headless.dll` cached in `/vol/gamebin/prebuilt/` (0s worker build overhead).
- 4 parallel .NET engines per 4-vCPU Modal worker (high throughput, pennies per 1,000 games).
- Low-cost A10G GPU training of version-adaptive `Sts2EntityValueNet` (multi-task: Win + Act1/2/3 + Floor).
- Built-in persistent cost ledger (`cost_guard.py`) with $25 warning and $30 automatic hard stop.

Usage:
  modal run modal_app/train_modal.py --iterations 2 --games-per-iter 1200 --workers 16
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

APP_NAME = "sts2-nosl-ai"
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
    """Compile Sts2Headless.dll once for Linux x86_64 and cache in sts2-gamebin Volume."""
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


def _run_subproc_chunk(args: tuple[list[tuple[str, int]], str, str | None, float, bool]) -> dict[str, Any]:
    """Run a chunk of (seed, ascension) games inside one dedicated .NET process."""
    jobs, character, ckpt_path, explore_temp, collect_samples = args
    import sys

    sys.path.insert(0, "/workspace/python")
    from sts2_ai.baseline_agent import HeuristicNoSlAgent
    from sts2_ai.env import Sts2HeadlessEnv
    from sts2_ai.metadata import GameMetadata
    from sts2_ai.neural_net import encode_entity_macro_sample

    os.environ["STS2_LIB"] = "/vol/gamebin/patched"
    meta = GameMetadata(Path("/vol/gamebin/meta/latest.json"))

    if ckpt_path and Path(ckpt_path).exists():
        import torch
        from sts2_ai.neural_agent import NeuralMacroNoSlAgent

        torch.set_num_threads(1)
        agent = NeuralMacroNoSlAgent.from_checkpoint(
            Path(ckpt_path), meta=meta, device=torch.device("cpu"), explore_temp=explore_temp
        )
    else:
        agent = HeuristicNoSlAgent(meta)

    summaries: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []

    with Sts2HeadlessEnv(dll_path=Path(PREBUILT_DLL), quiet=True, lang="en") as env:
        for seed, ascension in jobs:
            agent.reset_run_log()
            state = env.start_run(character=character, ascension=ascension, seed=seed)
            steps = 0
            errors = 0
            ep_obs: list[tuple[list[float], list[list[float]]]] = []
            max_act_reached = 1

            while state.get("decision") != "game_over" and steps < 2500:
                if state.get("type") == "error":
                    errors += 1
                    if errors >= 5:
                        break
                    state = env.step("proceed")
                    steps += 1
                    continue

                ctx = state.get("context") or {}
                cur_act = int(ctx.get("act", state.get("act", 1)))
                if cur_act > max_act_reached:
                    max_act_reached = cur_act

                dec = state.get("decision")
                if collect_samples and dec in ("card_reward", "map_select", "rest_site", "shop"):
                    ep_obs.append(encode_entity_macro_sample(state, meta))

                action, action_args = agent.act(state)
                state = env.step(action, action_args)
                steps += 1

            ctx = state.get("context") or {}
            act = int(ctx.get("act", state.get("act", max_act_reached)))
            floor = int(ctx.get("floor", state.get("floor", 0)))
            victory = bool(state.get("victory", False))
            completed = state.get("decision") == "game_over"
            total_floor = (act - 1) * 17 + floor

            cleared_act1 = 1.0 if (act >= 2 or victory) else 0.0
            cleared_act2 = 1.0 if (act >= 3 or victory) else 0.0
            cleared_act3 = 1.0 if victory else 0.0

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

            if collect_samples:
                for g_vec, card_vecs in ep_obs:
                    samples.append({
                        "seed": seed,
                        "g": g_vec,
                        "c": card_vecs,
                        "y": [
                            1.0 if victory else 0.0,
                            cleared_act1,
                            cleared_act2,
                            cleared_act3,
                            min(1.0, total_floor / 52.0),
                        ],
                    })

    return {"summaries": summaries, "samples": samples}


@app.function(
    image=sts2_image,
    cpu=4.0,
    memory=4096,
    timeout=600,
    volumes={"/vol/gamebin": gamebin_vol, "/vol/runs": runs_vol},
)
def rollout_worker(
    worker_id: int,
    jobs: list[tuple[str, int]],
    character: str = "Ironclad",
    ckpt_path: str | None = None,
    explore_temp: float = 0.0,
    shard_out: str | None = None,
    procs_per_container: int = 4,
) -> dict[str, Any]:
    """Run 4 parallel STS2 engines inside one 4-vCPU container, writing trajectory shard to Volume."""
    import torch

    t0 = time.perf_counter()
    _link_gamebin()
    runs_vol.reload()

    n_sub = max(1, min(procs_per_container, len(jobs)))
    sub_chunks: list[list[tuple[str, int]]] = [[] for _ in range(n_sub)]
    for i, j in enumerate(jobs):
        sub_chunks[i % n_sub].append(j)

    collect = shard_out is not None
    all_summaries: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_sub) as ex:
        tasks = [(sub_chunks[k], character, ckpt_path, explore_temp, collect) for k in range(n_sub)]
        for res in ex.map(_run_subproc_chunk, tasks):
            all_summaries.extend(res["summaries"])
            all_samples.extend(res["samples"])

    if shard_out and all_samples:
        out_p = Path(shard_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(all_samples, out_p)
        runs_vol.commit()

    return {
        "worker_id": worker_id,
        "summaries": all_summaries,
        "num_samples": len(all_samples),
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
def train_entity_value_gpu(
    shard_dirs: list[str],
    out_ckpt: str,
    init_ckpt: str | None = None,
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 8e-4,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
) -> dict[str, Any]:
    """Train Sts2EntityValueNet on A10G GPU over collected multi-iteration shards."""
    import sys
    import torch
    import torch.nn as nn

    sys.path.insert(0, "/workspace/python")
    from sts2_ai.neural_net import Sts2EntityValueNet, collate_entity_batch

    t0 = time.perf_counter()
    runs_vol.reload()

    all_rows: list[dict[str, Any]] = []
    for sdir in shard_dirs:
        p = Path(sdir)
        if not p.exists():
            continue
        for f in sorted(p.glob("*.pt")):
            all_rows.extend(torch.load(f, map_location="cpu", weights_only=False))

    if len(all_rows) < 100:
        return {"status": "too_few_samples", "samples": len(all_rows)}

    # Split train / val strictly by seed so there is zero run leakage across splits
    seeds = sorted({r["seed"] for r in all_rows})
    rng = random.Random(42)
    rng.shuffle(seeds)
    val_seed_set = set(seeds[: max(1, len(seeds) // 10)])
    train_rows = [r for r in all_rows if r["seed"] not in val_seed_set]
    val_rows = [r for r in all_rows if r["seed"] in val_seed_set]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Sts2EntityValueNet(d_model=d_model, n_heads=n_heads, n_layers=n_layers).to(device)
    if init_ckpt and Path(init_ckpt).exists():
        prev = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(prev["state_dict"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    def run_epoch(rows: list[dict[str, Any]], train: bool) -> float:
        model.train(train)
        if train:
            rng.shuffle(rows)
        total_loss = 0.0
        steps = 0
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            g, c, mask = collate_entity_batch([(r["g"], r["c"]) for r in batch], device)
            y = torch.tensor([r["y"] for r in batch], dtype=torch.float32, device=device)
            with torch.set_grad_enabled(train):
                logits = model(g, c, mask)
                # Multi-task loss: Victory + Act1/2/3 clears + Floor survival progress
                loss_win = bce(logits[:, 0], y[:, 0])
                loss_acts = bce(logits[:, 1:4], y[:, 1:4])
                loss_prog = mse(torch.sigmoid(logits[:, 4]), y[:, 4])
                loss = 1.5 * loss_win + 1.0 * loss_acts + 0.8 * loss_prog
                if train:
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            total_loss += float(loss.item())
            steps += 1
        return total_loss / max(1, steps)

    best_val = 1e9
    best_state = None
    last_train = 0.0
    for _ in range(epochs):
        last_train = run_epoch(train_rows, train=True)
        val_loss = run_epoch(val_rows, train=False)
        sched.step()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    out_path = Path(out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {"d_model": d_model, "n_heads": n_heads, "n_layers": n_layers},
        "state_dict": best_state or model.state_dict(),
        "metrics": {
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "train_loss": round(last_train, 5),
            "best_val_loss": round(best_val, 5),
        },
    }
    torch.save(payload, out_path)
    latest_path = out_path.parent / "entity_value_latest.pt"
    torch.save(payload, latest_path)
    runs_vol.commit()

    return {
        "status": "ok",
        "device": str(device),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "train_loss": round(last_train, 5),
        "best_val_loss": round(best_val, 5),
        "ckpt": str(out_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@app.function(
    image=sts2_image,
    cpu=1.0,
    memory=512,
    timeout=60,
    volumes={"/vol/runs": runs_vol},
)
def budget_rpc(action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read or update the persistent Modal cost ledger ($25 warn / $30 hard stop)."""
    import sys

    sys.path.insert(0, "/workspace")
    import cost_guard

    runs_vol.reload()
    p = Path(LEDGER_REMOTE)
    if action == "check":
        allow = bool((payload or {}).get("allow_over_limit", False))
        return cost_guard.check_budget_before_run(p, allow_over_limit=allow)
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


def _summarize_runs(summaries: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = max(1, len(summaries))
    wins = sum(1 for s in summaries if s["victory"])
    act2 = sum(1 for s in summaries if s["act"] >= 2)
    act3 = sum(1 for s in summaries if s["act"] >= 3)
    comp = sum(1 for s in summaries if s["completed"])
    avg_fl = sum(s["total_floor"] for s in summaries) / n
    max_fl = max((s["total_floor"] for s in summaries), default=0)
    # Longest No-SL streak
    best_st = cur_st = 0
    for s in sorted(summaries, key=lambda r: r["seed"]):
        if s["victory"]:
            cur_st += 1
            best_st = max(best_st, cur_st)
        else:
            cur_st = 0
    info = {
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
    print(f"[{label}] {json.dumps(info, ensure_ascii=False)}")
    return info


@app.local_entrypoint()
def main(
    iterations: int = 2,
    games_per_iter: int = 1200,
    eval_games: int = 200,
    workers: int = 16,
    force_prebuild: bool = False,
    start_iter: int = 0,
):
    # 0. Budget check & one-time Linux .NET prebuild
    ledger = budget_rpc.remote("check")
    print(f"=== Modal Budget Status: ${ledger['total_estimated_usd']:.4f} / ${ledger['hard_stop_budget_usd']:.2f} ===")

    pb = prebuild_headless.remote(force=force_prebuild)
    print(f"[Prebuild] {pb}")
    if pb.get("status") == "built":
        budget_rpc.remote("record", {
            "job_name": "prebuild_headless",
            "wall_seconds": pb["elapsed_s"],
            "num_containers": 1,
            "cpu_cores": 4.0,
            "mem_gib": 4.0,
        })

    def dispatch_rollouts(
        jobs: list[tuple[str, int]],
        ckpt_path: str | None,
        explore_temp: float,
        shard_dir: str | None,
        job_tag: str,
    ) -> list[dict[str, Any]]:
        budget_rpc.remote("check")
        w = max(1, min(workers, len(jobs)))
        chunks: list[list[tuple[str, int]]] = [[] for _ in range(w)]
        for idx, jb in enumerate(jobs):
            chunks[idx % w].append(jb)

        t0 = time.perf_counter()
        tasks = [
            (
                wid,
                chunks[wid],
                "Ironclad",
                ckpt_path,
                explore_temp,
                f"{shard_dir}/w{wid:03d}.pt" if shard_dir else None,
                4,
            )
            for wid in range(w)
        ]
        results = list(rollout_worker.starmap(tasks))
        wall = time.perf_counter() - t0
        sum_worker_s = sum(r["elapsed_s"] for r in results)
        total_samples = sum(r["num_samples"] for r in results)
        all_sums = [s for r in results for s in r["summaries"]]
        total_steps = sum(s["steps"] for s in all_sums)
        print(
            f"[{job_tag}] {len(all_sums)} runs in {wall:.2f}s "
            f"({len(all_sums)/max(wall,1e-6):.1f} runs/s, {total_steps/max(wall,1e-6):.0f} steps/s, "
            f"{total_samples} macro samples)"
        )
        budget_rpc.remote("record", {
            "job_name": job_tag,
            "wall_seconds": sum_worker_s / max(1, w),
            "num_containers": w,
            "cpu_cores": 4.0,
            "mem_gib": 4.0,
            "notes": f"{len(all_sums)} runs, {total_samples} samples",
        })
        return all_sums

    shard_history: list[str] = [f"/vol/runs/shards/iter_{i:02d}" for i in range(start_iter)]
    current_ckpt: str | None = (
        f"/vol/runs/ckpts/entity_value_iter_{start_iter - 1:02d}.pt" if start_iter > 0 else None
    )

    for it in range(start_iter, start_iter + iterations):
        print(f"\n================ PHASE 3 ITERATION {it} ================")
        # Curriculum schedule:
        # Iter 0: 30% A0 + 30% A5 + 40% A10 (dense Act 2/3 & win signals!)
        # Iter >= 1: 15% A0 + 20% A5 + 65% A10 (focus heavily on A10 self-play!)
        if it == 0:
            n_a0 = int(games_per_iter * 0.30)
            n_a5 = int(games_per_iter * 0.30)
            n_a10 = games_per_iter - n_a0 - n_a5
            explore_temp = 0.0
        else:
            n_a0 = int(games_per_iter * 0.15)
            n_a5 = int(games_per_iter * 0.20)
            n_a10 = games_per_iter - n_a0 - n_a5
            explore_temp = 0.018

        train_jobs = (
            [(f"train_it{it}_a0_{i:05d}", 0) for i in range(n_a0)]
            + [(f"train_it{it}_a5_{i:05d}", 5) for i in range(n_a5)]
            + [(f"train_it{it}_a10_{i:05d}", 10) for i in range(n_a10)]
        )
        shard_dir = f"/vol/runs/shards/iter_{it:02d}"
        train_sums = dispatch_rollouts(
            train_jobs, ckpt_path=current_ckpt, explore_temp=explore_temp,
            shard_dir=shard_dir, job_tag=f"rollout_iter_{it:02d}",
        )
        _summarize_runs([s for s in train_sums if s["ascension"] == 0], f"Iter{it} Train A0")
        _summarize_runs([s for s in train_sums if s["ascension"] == 10], f"Iter{it} Train A10")

        shard_history.append(shard_dir)
        # Keep rolling replay window of last 4 iterations
        active_shards = shard_history[-4:]

        # Train Entity-Attention Value Network on A10G GPU
        budget_rpc.remote("check")
        next_ckpt = f"/vol/runs/ckpts/entity_value_iter_{it:02d}.pt"
        train_res = train_entity_value_gpu.remote(
            shard_dirs=active_shards,
            out_ckpt=next_ckpt,
            init_ckpt=current_ckpt,
            epochs=20,
            batch_size=256,
            lr=8e-4 if it == 0 else 4e-4,
        )
        print(f"[A10G Train Iter {it}] {json.dumps(train_res, ensure_ascii=False)}")
        budget_rpc.remote("record", {
            "job_name": f"train_a10g_iter_{it:02d}",
            "wall_seconds": train_res.get("elapsed_s", 10.0),
            "num_containers": 1,
            "cpu_cores": 4.0,
            "mem_gib": 16.0,
            "gpu": "A10G",
            "notes": f"val_loss={train_res.get('best_val_loss')}",
        })
        current_ckpt = next_ckpt

        # Strict Held-Out No-SL Evaluation (fixed seeds across all iterations!)
        eval_a10_jobs = [(f"heldout_a10_{i + 1:04d}", 10) for i in range(eval_games)]
        eval_a0_jobs = [(f"heldout_a0_{i + 1:04d}", 0) for i in range(min(100, eval_games))]
        eval_sums = dispatch_rollouts(
            eval_a10_jobs + eval_a0_jobs,
            ckpt_path=current_ckpt,
            explore_temp=0.0,
            shard_dir=None,
            job_tag=f"eval_iter_{it:02d}",
        )
        _summarize_runs([s for s in eval_sums if s["ascension"] == 10], f"Iter{it} HELD-OUT A10")
        _summarize_runs([s for s in eval_sums if s["ascension"] == 0], f"Iter{it} HELD-OUT A0")

    final_ledger = budget_rpc.remote("status")
    print(
        f"\n=== ALL DONE | Total Estimated Modal Spend: "
        f"${final_ledger['total_estimated_usd']:.4f} / ${final_ledger['hard_stop_budget_usd']:.2f} ==="
    )
