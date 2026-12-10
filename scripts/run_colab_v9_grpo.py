#!/usr/bin/env python3
"""Google Colab Bootstrapper & Launcher for Brain v9.02 Same-Seed Head-Only GRPO."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/FlickYan/sts2-conquistador.git"
REPO_DIR = Path("/content/sts2")
DOTNET_DIR = Path("/root/.dotnet")
DOTNET_BIN = DOTNET_DIR / "dotnet"

RUN_TAG = os.environ.get("STS2_RUN_TAG", "v9_02_grpo")
STAGE = os.environ.get("STS2_STAGE", "a10")
CHARACTER = os.environ.get("STS2_CHARACTER", "Ironclad")
INIT_V7_CKPT = os.environ.get("STS2_INIT_V7_CKPT", "runs/ckpts_v8_02_arena_a10/v8_02_arena_best.pt").strip()
ROUNDS = os.environ.get("STS2_ROUNDS", "8")
A10_SEEDS = os.environ.get("STS2_A10_SEEDS", "150")
A0_SEEDS = os.environ.get("STS2_A0_SEEDS", "25")
GROUP_K = os.environ.get("STS2_GROUP_K", "4")
EVAL_GAMES = os.environ.get("STS2_EVAL_GAMES", "50")
EVAL_A10_GAMES = os.environ.get("STS2_EVAL_A10_GAMES", "200")
WORKERS = os.environ.get("STS2_WORKERS", "3")
ENVS_PER_WORKER = os.environ.get("STS2_ENVS_PER_WORKER", "4")
GRPO_EPOCHS = os.environ.get("STS2_GRPO_EPOCHS", "3")
LR = os.environ.get("STS2_LR", "4.0e-5")
CLIP_EPS = os.environ.get("STS2_CLIP_EPS", "0.15")
KL_COEF = os.environ.get("STS2_KL_COEF", "0.18")
EMA_DECAY = os.environ.get("STS2_EMA_DECAY", "0.990")
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[COLAB-GRPO] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def ensure_dotnet9() -> str:
    existing = shutil.which("dotnet")
    cand = str(DOTNET_BIN) if DOTNET_BIN.exists() else (existing or "")
    if cand:
        out = subprocess.run([cand, "--list-runtimes"], capture_output=True, text=True).stdout
        if "Microsoft.NETCore.App 9." in out:
            return cand
    install_sh = Path("/tmp/dotnet-install.sh")
    run(["curl", "-sSL", "https://dot.net/v1/dotnet-install.sh", "-o", str(install_sh)])
    run(["bash", str(install_sh), "--channel", "9.0", "--runtime", "dotnet", "--install-dir", str(DOTNET_DIR)])
    return str(DOTNET_BIN)


def main() -> None:
    if not HF_REPO or not HF_TOKEN:
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO before running scripts/run_colab_v9_grpo.py")

    dotnet_bin = ensure_dotnet9()
    if (REPO_DIR / ".git").exists():
        run(["git", "pull", "--ff-only"], cwd=REPO_DIR)
    else:
        run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])

    env = os.environ.copy()
    env["DOTNET_BIN"] = dotnet_bin
    env["DOTNET_ROOT"] = str(DOTNET_DIR)
    env["DOTNET_ROLL_FORWARD"] = "Minor"
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PATH"] = f"{DOTNET_DIR}:{env.get('PATH', '')}"
    env["STS2_LIB"] = str(REPO_DIR / "gamebin/patched")

    if not ((REPO_DIR / "prebuilt/Sts2Headless.dll").exists() and (REPO_DIR / "gamebin/patched/sts2.dll").exists()):
        run([sys.executable, "scripts/hf_relay.py", "pull-gamebin", "--hf-repo", HF_REPO], cwd=REPO_DIR, env=env)

    cmd = [
        sys.executable,
        "-u",
        "scripts/train_v9_grpo.py",
        "--run-tag", RUN_TAG,
        "--stage", STAGE,
        "--character", CHARACTER,
        "--init-v7-ckpt", INIT_V7_CKPT,
        "--rounds", ROUNDS,
        "--a10-seeds", A10_SEEDS,
        "--a0-seeds", A0_SEEDS,
        "--group-k", GROUP_K,
        "--eval-games", EVAL_GAMES,
        "--eval-a10-games", EVAL_A10_GAMES,
        "--workers", WORKERS,
        "--envs-per-worker", ENVS_PER_WORKER,
        "--grpo-epochs", GRPO_EPOCHS,
        "--lr", LR,
        "--clip-eps", CLIP_EPS,
        "--kl-coef", KL_COEF,
        "--ema-decay", EMA_DECAY,
        "--hf-repo", HF_REPO,
    ]
    run(cmd, cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
