#!/usr/bin/env python3
"""1-Command Hugging Face Private Relay Utility (Modal <-> Local Apple M5 <-> Kaggle).

Usage:
  export HF_TOKEN=hf_xxx
  export STS2_HF_REPO=yourname/sts2-conquistador-private

  # 1. One-time upload of private headless gamebin + prebuilt Sts2Headless.dll (NEVER goes to public GitHub!)
  python scripts/hf_relay.py push-gamebin

  # 2. Pull gamebin on Kaggle / fresh cloud box
  python scripts/hf_relay.py pull-gamebin

  # 3. Push a local checkpoint folder (e.g. downloaded from Modal) to HF so Mac/Kaggle can resume from it
  python scripts/hf_relay.py push-run --run-tag v43 --stage a0 --local-dir checkpoints/universal_runs/ckpts_v43_a0

  # 4. Pull latest checkpoint folder from HF to local Mac
  python scripts/hf_relay.py pull-run --run-tag v43 --stage a0 --local-dir checkpoints/universal_runs/ckpts_v43_a0
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.hf_sync import (  # noqa: E402
    sync_pull_gamebin_bundle,
    sync_pull_run_state,
    sync_push_gamebin_bundle,
    sync_push_run_state,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="HF Private Dataset Relay for STS2 v4")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("push-gamebin", "pull-gamebin", "push-run", "pull-run", "modal-to-hf", "hf-to-modal"):
        sp = sub.add_parser(name)
        sp.add_argument("--hf-repo", default=os.environ.get("STS2_HF_REPO"), required=not bool(os.environ.get("STS2_HF_REPO")))
        sp.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
        if name in ("push-run", "pull-run", "modal-to-hf", "hf-to-modal"):
            sp.add_argument("--run-tag", required=True)
            sp.add_argument("--stage", choices=("a0", "a10"), default="a0")
            sp.add_argument("--local-dir", default=None)
            sp.add_argument("--fdr-dir", default=str(REPO_ROOT / "checkpoints/universal_runs/failure_pool_v4"))
        if name in ("modal-to-hf", "hf-to-modal"):
            sp.add_argument("--modal-bin", default="/Users/flicker/miniconda3/bin/modal")

    args = ap.parse_args()
    if args.cmd == "push-gamebin":
        sync_push_gamebin_bundle(args.hf_repo, REPO_ROOT, token=args.hf_token)
    elif args.cmd == "pull-gamebin":
        sync_pull_gamebin_bundle(args.hf_repo, REPO_ROOT, token=args.hf_token)
    elif args.cmd == "push-run":
        ldir = Path(args.local_dir or (REPO_ROOT / f"checkpoints/universal_runs/ckpts_{args.run_tag}_{args.stage}"))
        sync_push_run_state(args.hf_repo, args.run_tag, args.stage, ldir, fdr_dir=Path(args.fdr_dir), include_fdr=True, token=args.hf_token)
    elif args.cmd == "pull-run":
        ldir = Path(args.local_dir or (REPO_ROOT / f"checkpoints/universal_runs/ckpts_{args.run_tag}_{args.stage}"))
        sync_pull_run_state(args.hf_repo, args.run_tag, args.stage, ldir, fdr_dir=Path(args.fdr_dir), token=args.hf_token)
    elif args.cmd == "modal-to-hf":
        ldir = Path(args.local_dir or (REPO_ROOT / f"checkpoints/universal_runs/ckpts_{args.run_tag}_{args.stage}"))
        ldir.mkdir(parents=True, exist_ok=True)
        rdir = f"ckpts_{args.run_tag}_{args.stage}"
        for fname in (
            f"{args.run_tag}_state.json",
            f"{args.run_tag}_latest.pt",
            f"{args.run_tag}_best.pt",
            f"sprint_{args.run_tag}_history.jsonl",
        ):
            subprocess.run([args.modal_bin, "volume", "get", "--force", "sts2-runs", f"{rdir}/{fname}", str(ldir / fname)], check=False)
        sync_push_run_state(args.hf_repo, args.run_tag, args.stage, ldir, fdr_dir=Path(args.fdr_dir), include_fdr=False, token=args.hf_token)
    elif args.cmd == "hf-to-modal":
        ldir = Path(args.local_dir or (REPO_ROOT / f"checkpoints/universal_runs/ckpts_{args.run_tag}_{args.stage}"))
        sync_pull_run_state(args.hf_repo, args.run_tag, args.stage, ldir, fdr_dir=Path(args.fdr_dir), token=args.hf_token)
        rdir = f"ckpts_{args.run_tag}_{args.stage}"
        for fname in (
            f"{args.run_tag}_state.json",
            f"{args.run_tag}_latest.pt",
            f"{args.run_tag}_best.pt",
            f"sprint_{args.run_tag}_history.jsonl",
        ):
            fp = ldir / fname
            if fp.exists():
                subprocess.run([args.modal_bin, "volume", "put", "--force", "sts2-runs", str(fp), f"{rdir}/{fname}"], check=True)


if __name__ == "__main__":
    main()
