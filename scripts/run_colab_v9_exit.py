#!/usr/bin/env python3
"""Google Colab L4 Bootstrapper & Launcher for Brain v9.00 Strict No-SL Expert Iteration (ExIt)."""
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

RUN_TAG = os.environ.get("STS2_RUN_TAG", "v9_00_exit")
STAGE = os.environ.get("STS2_STAGE", "a10")
CHARACTER = os.environ.get("STS2_CHARACTER", "Ironclad")
INIT_V7_CKPT = os.environ.get("STS2_INIT_V7_CKPT", "runs/ckpts_v8_02_arena_a10/v8_02_arena_best.pt").strip()
ROUNDS = os.environ.get("STS2_ROUNDS", "5")
A10_GAMES = os.environ.get("STS2_A10_GAMES", "1000")
A0_GAMES = os.environ.get("STS2_A0_GAMES", "200")
EVAL_GAMES = os.environ.get("STS2_EVAL_GAMES", "50")
EVAL_A10_GAMES = os.environ.get("STS2_EVAL_A10_GAMES", "200")
WORKERS = os.environ.get("STS2_WORKERS", "8")
ENVS_PER_WORKER = os.environ.get("STS2_ENVS_PER_WORKER", "6")
DISTILL_EPOCHS = os.environ.get("STS2_DISTILL_EPOCHS", "3")
LR = os.environ.get("STS2_LR", "6.5e-5")
KL_COEF = os.environ.get("STS2_KL_COEF", "0.12")
EMA_DECAY = os.environ.get("STS2_EMA_DECAY", "0.990")
POLICY_MODE = os.environ.get("STS2_POLICY_MODE", "rft")
EVAL_A0_PREFIX = os.environ.get("STS2_EVAL_A0_PREFIX", "heldout_a0_")
EVAL_A10_PREFIX = os.environ.get("STS2_EVAL_A10_PREFIX", "heldout_a10_")
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[COLAB-EXIT] $ {' '.join(cmd)}", flush=True)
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
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO before running scripts/run_colab_v9_exit.py")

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
        "scripts/train_v9_exit.py",
        "--run-tag", RUN_TAG,
        "--stage", STAGE,
        "--character", CHARACTER,
        "--init-v7-ckpt", INIT_V7_CKPT,
        "--rounds", ROUNDS,
        "--a10-games", A10_GAMES,
        "--a0-games", A0_GAMES,
        "--eval-games", EVAL_GAMES,
        "--eval-a10-games", EVAL_A10_GAMES,
        "--workers", WORKERS,
        "--envs-per-worker", ENVS_PER_WORKER,
        "--distill-epochs", DISTILL_EPOCHS,
        "--lr", LR,
        "--kl-coef", KL_COEF,
        "--ema-decay", EMA_DECAY,
        "--policy-mode", POLICY_MODE,
        "--eval-a0-prefix", EVAL_A0_PREFIX,
        "--eval-a10-prefix", EVAL_A10_PREFIX,
        "--hf-repo", HF_REPO,
    ]
    run(cmd, cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
