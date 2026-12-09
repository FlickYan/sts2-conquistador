#!/usr/bin/env python3
"""Universal Cross-Platform v4 Pure-PPO Trainer (Apple M5 MPS / Kaggle T4 / Linux CUDA).

Examples:
  # Local Apple M5 overnight (free, 6 workers x 3 envs = 18 concurrent games, 7h cap, HF auto-sync)
  python scripts/train_universal.py --profile m5_night --run-tag v43 --stage a0 --iters 40 --hf-repo <user>/sts2-private

  # Local Apple M5 daytime background (quiet, 3 workers x 2 envs)
  python scripts/train_universal.py --profile m5_day --run-tag v43 --stage a0 --iters 40 --hf-repo <user>/sts2-private

  # Kaggle 12h free T4/P100 background session (4 workers x 4 envs, auto-stops at 11h + syncs HF)
  python scripts/train_universal.py --profile kaggle_t4 --run-tag v43 --stage a0 --iters 60 --hf-repo <user>/sts2-private
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.ppo_trainer import run_v4_training  # noqa: E402


PROFILES: dict[str, dict[str, int | float]] = {
    # Apple M5 (10 cores, 16GB unified): overnight high throughput (~5 iters/hr, ~40 iters/night, $0!)
    "m5_night": {
        "num_workers": 6,
        "envs_per_worker": 3,
        "games_per_iter": 400,
        "eval_games": 150,
        "eval_every": 4,
        "batch_size": 256,
        "hf_push_every": 2,
        "max_minutes": 480.0,
    },
    # Apple M5 daytime: low CPU footprint so daily browsing/coding stays snappy
    "m5_day": {
        "num_workers": 3,
        "envs_per_worker": 2,
        "games_per_iter": 300,
        "eval_games": 100,
        "eval_every": 4,
        "batch_size": 128,
        "hf_push_every": 2,
        "max_minutes": 0.0,
    },
    # Kaggle T4 x2 (4 vCPU, 30GB RAM, 12h session limit -> clean stop at 10.6h = 640 min)
    # 4 workers x 2 envs = 8 concurrent .NET envs matches 4 Xeon vCPUs cleanly without JIT/GC thrashing!
    "kaggle_t4": {
        "num_workers": 4,
        "envs_per_worker": 2,
        "games_per_iter": 400,
        "eval_games": 150,
        "eval_every": 4,
        "batch_size": 512,
        "hf_push_every": 2,
        "max_minutes": 640.0,
    },
    # Windows laptop / desktop with 8C/16T CPU + RTX 3060 6GB (Ampere bf16) + 32-40GB RAM
    # 6 workers x 3 envs = 18 concurrent .NET envs (~5-6 min/iter, ~2.5x faster than Kaggle T4!)
    "win_3060": {
        "num_workers": 6,
        "envs_per_worker": 3,
        "games_per_iter": 400,
        "eval_games": 150,
        "eval_every": 4,
        "batch_size": 512,
        "hf_push_every": 2,
        "max_minutes": 0.0,
    },
}


def _colab_gpu_profile() -> dict[str, int | float]:
    ncpu = os.cpu_count() or 2
    if ncpu >= 10:
        # Colab L4 / A100 (12 vCPU, Ampere/Ada bf16): 6 workers x 3 envs = 18 concurrent games (~4-5 min/iter!)
        return {
            "num_workers": 6,
            "envs_per_worker": 3,
            "games_per_iter": 400,
            "eval_games": 150,
            "eval_every": 4,
            "batch_size": 512,
            "hf_push_every": 2,
            "max_minutes": 0.0,
        }
    if ncpu >= 6:
        return {
            "num_workers": 5,
            "envs_per_worker": 3,
            "games_per_iter": 400,
            "eval_games": 150,
            "eval_every": 4,
            "batch_size": 512,
            "hf_push_every": 2,
            "max_minutes": 0.0,
        }
    # Standard Colab T4 (2 vCPU, 12GB RAM): 2 workers x 3 envs = 6 concurrent .NET envs avoids vCPU thrashing!
    return {
        "num_workers": 2,
        "envs_per_worker": 3,
        "games_per_iter": 400,
        "eval_games": 150,
        "eval_every": 4,
        "batch_size": 512,
        "hf_push_every": 2,
        "max_minutes": 0.0,
    }


def _auto_profile() -> dict[str, int | float]:
    ncpu = os.cpu_count() or 4
    w = max(2, min(8, ncpu - 2 if ncpu >= 6 else ncpu))
    return {
        "num_workers": w,
        "envs_per_worker": 3 if ncpu <= 10 else 4,
        "games_per_iter": 600 if ncpu <= 10 else 800,
        "eval_games": 200,
        "eval_every": 4,
        "batch_size": 1024,
        "hf_push_every": 2,
        "max_minutes": 0.0,
    }


def _find_default_dll() -> Path | None:
    candidates = [
        REPO_ROOT / "prebuilt/Sts2Headless.dll",
        REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll",
        REPO_ROOT / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal STS2 v4 Pure-PPO Trainer")
    ap.add_argument("--profile", choices=("auto", "m5_night", "m5_day", "kaggle_t4", "win_3060", "colab_gpu"), default="auto")
    ap.add_argument("--stage", choices=("a0", "a10"), default="a0")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--run-tag", default="v43")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--init-ckpt", default=None, help="Local path or HF relative path (e.g. runs/ckpts_v48_a0/v48_best.pt)")
    ap.add_argument("--init-sil", default=None, help="Optional local or HF relative path to seed SIL victory buffer (e.g. runs/ckpts_v48_a0/v48_sil_buffer.npz)")
    ap.add_argument("--reset-critic", action="store_true")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--envs-per-worker", type=int, default=None)
    ap.add_argument("--games-per-iter", type=int, default=None)
    ap.add_argument("--eval-games", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None, help="Graceful stop wall-clock limit in minutes (0 = unlimited)")
    ap.add_argument("--hf-repo", default=os.environ.get("STS2_HF_REPO"), help="Private HF Dataset repo ID (e.g. user/sts2-private)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="HF access token (or set HF_TOKEN env var)")
    ap.add_argument("--hf-push-every", type=int, default=None)
    ap.add_argument("--a10-mix", type=float, default=0.0, help="Fraction of A10 runs mixed into stage=a0 training (e.g. 0.20 for v5.1)")
    ap.add_argument("--paired-seeds", action="store_true", help="Enable v5.1 Seed-Paired GRPO variance reduction (2 stochastic rollouts per seed)")
    ap.add_argument("--dll-path", default=None)
    ap.add_argument("--meta-path", default=str(REPO_ROOT / "data/meta/latest.json"))
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "checkpoints/universal_runs"))
    args = ap.parse_args()

    if args.profile in PROFILES:
        prof = PROFILES[args.profile]
    elif args.profile == "colab_gpu":
        prof = _colab_gpu_profile()
    else:
        prof = _auto_profile()
    num_workers = args.num_workers or int(prof["num_workers"])
    envs_per_worker = args.envs_per_worker or int(prof["envs_per_worker"])
    games_per_iter = args.games_per_iter or int(prof["games_per_iter"])
    eval_games = args.eval_games or int(prof["eval_games"])
    eval_every = args.eval_every or int(prof["eval_every"])
    batch_size = args.batch_size or int(prof["batch_size"])
    hf_push_every = args.hf_push_every if args.hf_push_every is not None else int(prof["hf_push_every"])
    max_minutes = args.max_minutes if args.max_minutes is not None else float(prof["max_minutes"])

    runs_root = Path(args.runs_root)
    out_dir = runs_root / f"ckpts_{args.run_tag}_{args.stage}"
    fdr_dir = runs_root / "failure_pool_v4"
    dll_p = Path(args.dll_path) if args.dll_path else _find_default_dll()

    # Make sure STS2_LIB points to patched gamebin if not already exported
    if not os.environ.get("STS2_LIB"):
        patched = REPO_ROOT / "gamebin/patched"
        if patched.exists():
            os.environ["STS2_LIB"] = str(patched)

    res = run_v4_training(
        meta_path=Path(args.meta_path),
        out_dir=out_dir,
        fdr_dir=fdr_dir,
        dll_path=dll_p,
        stage=args.stage,
        init_ckpt=args.init_ckpt,
        init_sil=args.init_sil,
        character=args.character,
        iters=args.iters,
        games_per_iter=games_per_iter,
        eval_games=eval_games,
        eval_every=eval_every,
        num_workers=num_workers,
        envs_per_worker=envs_per_worker,
        batch_size=batch_size,
        device_str=args.device,
        reset_critic=args.reset_critic,
        run_tag=args.run_tag,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        hf_push_every=hf_push_every,
        max_minutes=max_minutes,
        a10_mix=args.a10_mix,
        paired_seeds=args.paired_seeds,
    )
    print(f"[Universal Trainer Finished] {res}", flush=True)


if __name__ == "__main__":
    main()
