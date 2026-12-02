#!/usr/bin/env python3
"""Pull trained Modal checkpoints and inspect / export weights for C# Mod integration.

Usage:
  python3 scripts/export_weights_for_mod.py --pull
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "checkpoints"


def resolve_modal() -> str:
    for cand in (
        "/Users/flicker/miniconda3/bin/modal",
        shutil.which("modal") or "",
    ):
        if cand and Path(cand).exists():
            return cand
    return "modal"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull", action="store_true", help="Download latest checkpoints & cost ledger from Modal sts2-runs volume")
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if args.pull:
        modal = resolve_modal()
        for remote, local in (
            ("/ckpts/entity_value_latest.pt", CKPT_DIR / "entity_value_latest.pt"),
            ("/ckpts/combat_ppo_latest.pt", CKPT_DIR / "combat_ppo_latest.pt"),
            ("/cost_ledger.json", CKPT_DIR / "cost_ledger.json"),
        ):
            print(f"Downloading {remote} -> {local} ...")
            subprocess.run([modal, "volume", "get", "-f", "sts2-runs", remote, str(local)], check=False)

    ledger = CKPT_DIR / "cost_ledger.json"
    if ledger.exists():
        print("\nLatest cost ledger:")
        print(ledger.read_text(encoding="utf-8")[-800:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
