#!/usr/bin/env python3
"""Universal Brain v7.0 Decoupled Entity Transformer Trainer (Colab L4 / Local CUDA / Mac MPS).

Supports Phase 0 (Zero-Shock v6->v7 Distillation) + Decoupled Combat/Macro Joint PPO
for Ironclad (and later Silent / Defect / Regent / Necrobinder individually).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.v7_trainer import run_v7_training  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Brain v7 Decoupled Entity Transformer")
    ap.add_argument("--run-tag", default="v7_00")
    ap.add_argument("--stage", default="a0")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--teacher-ckpt", default="runs/ckpts_v6_03_a0/v6_03_best.pt")
    ap.add_argument("--init-v7-ckpt", default=None, help="Optional v7 checkpoint for zero-shock direct warm-start (skips v6->v7 distillation)")
    ap.add_argument("--iters", type=int, default=48)
    ap.add_argument("--games-per-iter", type=int, default=400)
    ap.add_argument("--distill-games", type=int, default=450)
    ap.add_argument("--distill-epochs", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--eval-games", type=int, default=150)
    ap.add_argument("--eval-a10-games", type=int, default=None, help="Held-out A10 eval runs (default: 200 in pure A10, else min(100, eval_games))")
    ap.add_argument("--soup-top-k", type=int, default=5, help="Top-K EMA checkpoints kept for end-of-run Model Soup")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--envs-per-worker", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--a10-mix", type=float, default=0.25)
    ap.add_argument("--fdr-ratio", type=float, default=0.25)
    ap.add_argument("--combat-target-ent", type=float, default=0.34)
    ap.add_argument("--combat-ent-weight", type=float, default=0.025)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--hf-repo", default=os.environ.get("STS2_HF_REPO", "").strip() or None)
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", "").strip() or None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dll_path = REPO_ROOT / "prebuilt/Sts2Headless.dll"
    if not dll_path.exists():
        dll_path = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"

    out_dir = REPO_ROOT / "checkpoints/universal_runs" / f"ckpts_{args.run_tag}_{args.stage}"
    fdr_dir = out_dir / "fdr_pool"

    res = run_v7_training(
        meta_path=REPO_ROOT / "data/meta/latest.json",
        out_dir=out_dir,
        fdr_dir=fdr_dir,
        dll_path=dll_path,
        stage=args.stage,
        teacher_ckpt=args.teacher_ckpt,
        init_v7_ckpt=(args.init_v7_ckpt or None),
        character=args.character,
        iters=args.iters,
        games_per_iter=args.games_per_iter,
        distill_games=args.distill_games,
        distill_epochs=args.distill_epochs,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        eval_a10_games=args.eval_a10_games,
        soup_top_k=args.soup_top_k,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        batch_size=args.batch_size,
        a10_mix=args.a10_mix,
        fdr_ratio=args.fdr_ratio,
        combat_target_ent=args.combat_target_ent,
        combat_ent_weight=args.combat_ent_weight,
        ppo_epochs=args.ppo_epochs,
        ema_decay=args.ema_decay,
        optimizer_type=args.optimizer,
        run_tag=args.run_tag,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        device_req=args.device,
    )
    print(f"[V7 FINISHED] {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
