#!/usr/bin/env python3
"""Brain v8.02 Stage-1 Combat Arena + Strict No-SL Search Distillation Trainer CLI."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.v8_combat_arena import run_v8_combat_arena  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Brain v8 Stage-1 Combat Arena + Strict No-SL Search Distillation")
    ap.add_argument("--run-tag", default="v8_02_arena")
    ap.add_argument("--stage", default="a10")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--init-v7-ckpt", default="runs/ckpts_v8_01_a10/v8_01_best.pt")
    ap.add_argument("--iters", type=int, default=32)
    ap.add_argument("--fights-per-iter", type=int, default=1200)
    ap.add_argument("--harvest-games", type=int, default=720)
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--eval-games", type=int, default=50)
    ap.add_argument("--eval-a10-games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs-per-worker", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--search-prob", type=float, default=0.20)
    ap.add_argument("--search-kl-coef", type=float, default=0.10)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--soup-top-k", type=int, default=5)
    ap.add_argument("--boss-focus", action="store_true")
    ap.add_argument("--synth-boss-ratio", type=float, default=0.0)
    ap.add_argument("--boss-explorer-ratio", type=float, default=0.0)
    ap.add_argument("--calibrate-vmacro", action="store_true")
    ap.add_argument("--eval-a0-prefix", default="heldout_a0_")
    ap.add_argument("--eval-a10-prefix", default="heldout_a10_")
    ap.add_argument("--hf-repo", default=os.environ.get("STS2_HF_REPO", "").strip() or None)
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", "").strip() or None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dll_path = REPO_ROOT / "prebuilt/Sts2Headless.dll"
    if not dll_path.exists():
        dll_path = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"

    out_dir = REPO_ROOT / "checkpoints/universal_runs" / f"ckpts_{args.run_tag}_{args.stage}"
    res = run_v8_combat_arena(
        meta_path=REPO_ROOT / "data/meta/latest.json",
        out_dir=out_dir,
        dll_path=dll_path,
        init_v7_ckpt=args.init_v7_ckpt,
        character=args.character,
        iters=args.iters,
        fights_per_iter=args.fights_per_iter,
        harvest_games=args.harvest_games,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        eval_a10_games=args.eval_a10_games,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        batch_size=args.batch_size,
        search_prob=args.search_prob,
        search_kl_coef=args.search_kl_coef,
        ppo_epochs=args.ppo_epochs,
        ema_decay=args.ema_decay,
        optimizer_type=args.optimizer,
        soup_top_k=args.soup_top_k,
        boss_focus=args.boss_focus,
        synth_boss_ratio=args.synth_boss_ratio,
        boss_explorer_ratio=args.boss_explorer_ratio,
        calibrate_vmacro=args.calibrate_vmacro,
        eval_a0_prefix=args.eval_a0_prefix,
        eval_a10_prefix=args.eval_a10_prefix,
        run_tag=args.run_tag,
        stage=args.stage,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        device_req=args.device,
    )
    print(f"[ARENA FINISHED] {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
