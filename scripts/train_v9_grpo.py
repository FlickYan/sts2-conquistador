#!/usr/bin/env python3
"""Brain v9.02 Same-Seed Head-Only GRPO Trainer CLI."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.v9_grpo import run_v9_grpo  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Brain v9.02 Same-Seed Head-Only GRPO")
    ap.add_argument("--run-tag", default="v9_02_grpo")
    ap.add_argument("--stage", default="a10")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--init-v7-ckpt", default="runs/ckpts_v8_02_arena_a10/v8_02_arena_best.pt")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--a10-seeds", type=int, default=150)
    ap.add_argument("--a0-seeds", type=int, default=25)
    ap.add_argument("--group-k", type=int, default=4)
    ap.add_argument("--eval-games", type=int, default=50)
    ap.add_argument("--eval-a10-games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grpo-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--kl-coef", type=float, default=0.18)
    ap.add_argument("--ema-decay", type=float, default=0.990)
    ap.add_argument("--soup-top-k", type=int, default=4)
    ap.add_argument("--hf-repo", default=os.environ.get("STS2_HF_REPO", "").strip() or None)
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", "").strip() or None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dll_path = REPO_ROOT / "prebuilt/Sts2Headless.dll"
    if not dll_path.exists():
        dll_path = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"

    out_dir = REPO_ROOT / "checkpoints/universal_runs" / f"ckpts_{args.run_tag}_{args.stage}"
    res = run_v9_grpo(
        meta_path=REPO_ROOT / "data/meta/latest.json",
        out_dir=out_dir,
        dll_path=dll_path,
        init_v7_ckpt=args.init_v7_ckpt,
        character=args.character,
        rounds=args.rounds,
        a10_seeds_per_round=args.a10_seeds,
        a0_seeds_per_round=args.a0_seeds,
        group_k=args.group_k,
        eval_games=args.eval_games,
        eval_a10_games=args.eval_a10_games,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        batch_size=args.batch_size,
        grpo_epochs=args.grpo_epochs,
        lr=args.lr,
        clip_eps=args.clip_eps,
        kl_coef=args.kl_coef,
        ema_decay=args.ema_decay,
        soup_top_k=args.soup_top_k,
        run_tag=args.run_tag,
        stage=args.stage,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        device_req=args.device,
    )
    print(f"[GRPO FINISHED] {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
