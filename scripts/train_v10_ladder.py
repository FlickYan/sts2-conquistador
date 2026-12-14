#!/usr/bin/env python3
"""Brain v10 Ascension Ladder (A0 -> A10 progressive curriculum) trainer CLI for a new character."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.v10_ladder import run_v10_ladder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Brain v10 Ascension Ladder")
    ap.add_argument("--run-tag", default="v10_silent")
    ap.add_argument("--character", default="Silent")
    ap.add_argument("--init-v7-ckpt", default="runs/ckpts_v9_05b_arena_a10/v9_05b_arena_latest.pt")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--games-per-iter", type=int, default=480)
    ap.add_argument("--group-k", type=int, default=4)
    ap.add_argument("--rehearsal", type=float, default=0.20)
    ap.add_argument("--fdr-ratio", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--eval-target-games", type=int, default=150)
    ap.add_argument("--eval-a0-games", type=int, default=50)
    ap.add_argument("--eval-a10-games", type=int, default=100)
    ap.add_argument("--min-stage-iters", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--envs-per-worker", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--hf-repo", default=os.environ.get("STS2_HF_REPO", "").strip() or None)
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", "").strip() or None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--semantics", default="", help="v9.07 LLM card_semantics.json path (zero-shock adapters + arch prior)")
    ap.add_argument("--no-attach-semantics", action="store_true", help="use --semantics only as exploration prior, do not attach adapters")
    ap.add_argument("--arch-explore-frac", type=float, default=0.0, help="fraction of each twin group assigned a per-run archetype goal")
    ap.add_argument("--arch-eps", type=float, default=0.35)
    ap.add_argument("--arch-beta", type=float, default=6.0)
    ap.add_argument("--arch-skip-score", type=float, default=0.45)
    ap.add_argument("--archetypes", default="", help="override configs/card_archetypes.json path")
    ap.add_argument("--sem-lr-mult", type=float, default=15.0, help="LR multiplier for card_sem_* adapters")
    ap.add_argument("--arch-seed-prob", type=float, default=0.0, help="training-only Floor-1 core engine seed probability")
    ap.add_argument("--arch-imit-coef", type=float, default=0.0, help="same-seed archetype-winner macro imitation CE coef")
    ap.add_argument("--keep-macro-heads", action="store_true", help="keep macro_actor/macro_critic/aux_head from init ckpt (same-character Round 2)")
    args = ap.parse_args()

    dll_path = REPO_ROOT / "prebuilt/Sts2Headless.dll"
    if not dll_path.exists():
        dll_path = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    out_dir = REPO_ROOT / "checkpoints/universal_runs" / f"ckpts_{args.run_tag}_ladder"
    res = run_v10_ladder(
        meta_path=REPO_ROOT / "data/meta/latest.json",
        out_dir=out_dir,
        fdr_dir=out_dir / "fdr_pool",
        dll_path=dll_path,
        init_v7_ckpt=args.init_v7_ckpt,
        character=args.character,
        iters=args.iters,
        games_per_iter=args.games_per_iter,
        group_k=args.group_k,
        rehearsal=args.rehearsal,
        fdr_ratio=args.fdr_ratio,
        eval_every=args.eval_every,
        eval_target_games=args.eval_target_games,
        eval_a0_games=args.eval_a0_games,
        eval_a10_games=args.eval_a10_games,
        min_stage_iters=args.min_stage_iters,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        optimizer_type=args.optimizer,
        run_tag=args.run_tag,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        device_req=args.device,
        semantics_path=args.semantics,
        attach_semantics=not args.no_attach_semantics,
        arch_explore_frac=args.arch_explore_frac,
        arch_eps=args.arch_eps,
        arch_beta=args.arch_beta,
        arch_skip_score=args.arch_skip_score,
        archetypes_path=args.archetypes,
        sem_lr_mult=args.sem_lr_mult,
        arch_seed_prob=args.arch_seed_prob,
        arch_imit_coef=args.arch_imit_coef,
        keep_macro_heads=args.keep_macro_heads,
    )
    print(f"[V10 FINISHED] {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
