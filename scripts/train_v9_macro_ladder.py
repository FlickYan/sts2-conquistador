#!/usr/bin/env python3
"""Brain v9.06/v9.07 Stage B: Twin-Seed Ascension Ladder (A7/A8/A9/A10) + Macro Icebreaker CLI.

v9.07 adds --semantics (LLM card semantics, Part A) and --arch-explore-frac (archetype-consistent exploration, Part B).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.v9_macro_ladder import run_v9_macro_ladder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Brain v9.06 Stage B Macro Ascension Ladder")
    ap.add_argument("--run-tag", default="v9_06_macro_ladder")
    ap.add_argument("--stage", default="a10")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--init-v7-ckpt", default="runs/ckpts_v9_05b_arena_a10/v9_05b_arena_latest.pt")
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--games-per-iter", type=int, default=576)
    ap.add_argument("--group-k", type=int, default=6)
    ap.add_argument("--arch-seed-prob", type=float, default=0.35)
    ap.add_argument("--ladder-mix", default="7:0.25,8:0.25,9:0.30,10:0.20")
    ap.add_argument("--macro-soften", type=float, default=0.60)
    ap.add_argument("--card-temp", type=float, default=1.6)
    ap.add_argument("--card-eps", type=float, default=0.20)
    ap.add_argument("--dv-eta", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--eval-a0-games", type=int, default=50)
    ap.add_argument("--eval-a9-games", type=int, default=100)
    ap.add_argument("--eval-a10-games", type=int, default=200)
    ap.add_argument("--eval-a0-prefix", default="unseen_truth_a0_")
    ap.add_argument("--eval-a9-prefix", default="fresh_a9_")
    ap.add_argument("--eval-a10-prefix", default="fresh200_a10_")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs-per-worker", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--soup-top-k", type=int, default=5)
    ap.add_argument("--hf-repo", default=os.environ.get("STS2_HF_REPO", "").strip() or None)
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", "").strip() or None)
    ap.add_argument("--device", default="auto")
    # v9.07 Part A: LLM card semantics (built offline by scripts/build_card_semantics.py)
    ap.add_argument("--semantics", default="", help="data/semantics/card_semantics.json -> zero-shock semantic card adapters")
    ap.add_argument("--no-attach-semantics", action="store_true", help="use --semantics only as the exploration prior (Part B)")
    # v9.07 Part B: archetype-consistent card_reward exploration
    ap.add_argument("--arch-explore-frac", type=float, default=0.0, help="fraction of each Twin-Seed group with a fixed archetype goal (e.g. 0.67)")
    ap.add_argument("--arch-eps", type=float, default=0.35, help="mixture weight of the archetype prior on card_reward steps")
    ap.add_argument("--arch-beta", type=float, default=6.0, help="sharpness of softmax(beta * affinity)")
    ap.add_argument("--arch-skip-score", type=float, default=0.45, help="affinity assigned to Skip (higher = skip off-plan cards more)")
    ap.add_argument("--archetypes", default="", help="archetype config used when --semantics is not given")
    args = ap.parse_args()

    dll_path = REPO_ROOT / "prebuilt/Sts2Headless.dll"
    if not dll_path.exists():
        dll_path = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"

    out_dir = REPO_ROOT / "checkpoints/universal_runs" / f"ckpts_{args.run_tag}_{args.stage}"
    res = run_v9_macro_ladder(
        meta_path=REPO_ROOT / "data/meta/latest.json",
        out_dir=out_dir,
        dll_path=dll_path,
        init_v7_ckpt=args.init_v7_ckpt,
        character=args.character,
        iters=args.iters,
        games_per_iter=args.games_per_iter,
        group_k=args.group_k,
        arch_seed_prob=args.arch_seed_prob,
        ladder_mix=args.ladder_mix,
        macro_soften=args.macro_soften,
        card_temp=args.card_temp,
        card_eps=args.card_eps,
        dv_eta=args.dv_eta,
        eval_every=args.eval_every,
        eval_a0_games=args.eval_a0_games,
        eval_a9_games=args.eval_a9_games,
        eval_a10_games=args.eval_a10_games,
        eval_a0_prefix=args.eval_a0_prefix,
        eval_a9_prefix=args.eval_a9_prefix,
        eval_a10_prefix=args.eval_a10_prefix,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        ema_decay=args.ema_decay,
        optimizer_type=args.optimizer,
        soup_top_k=args.soup_top_k,
        run_tag=args.run_tag,
        stage=args.stage,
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
    )
    print(f"[STAGE-B FINISHED] {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
