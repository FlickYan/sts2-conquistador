#!/usr/bin/env python3
"""Google Colab L4 Bootstrapper & Launcher for Brain v8.02 Stage-1 Combat Arena + Search Distillation."""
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

RUN_TAG = os.environ.get("STS2_RUN_TAG", "v8_02_arena")
STAGE = os.environ.get("STS2_STAGE", "a10")
CHARACTER = os.environ.get("STS2_CHARACTER", "Ironclad")
INIT_V7_CKPT = os.environ.get("STS2_INIT_V7_CKPT", "runs/ckpts_v8_01_a10/v8_01_best.pt").strip()
ITERS = os.environ.get("STS2_ITERS", "32")
FIGHTS_PER_ITER = os.environ.get("STS2_FIGHTS_PER_ITER", "1200")
HARVEST_GAMES = os.environ.get("STS2_HARVEST_GAMES", "720")
EVAL_EVERY = os.environ.get("STS2_EVAL_EVERY", "6")
EVAL_GAMES = os.environ.get("STS2_EVAL_GAMES", "50")
EVAL_A10_GAMES = os.environ.get("STS2_EVAL_A10_GAMES", "200")
SEARCH_PROB = os.environ.get("STS2_SEARCH_PROB", "0.20")
SEARCH_KL_COEF = os.environ.get("STS2_SEARCH_KL_COEF", "0.10")
WORKERS = os.environ.get("STS2_WORKERS", "8")
ENVS_PER_WORKER = os.environ.get("STS2_ENVS_PER_WORKER", "6")
OPTIMIZER = os.environ.get("STS2_OPTIMIZER", "muon")
BOSS_FOCUS = os.environ.get("STS2_BOSS_FOCUS", "0").strip() in ("1", "true", "True", "yes")
SYNTH_BOSS_RATIO = os.environ.get("STS2_SYNTH_BOSS_RATIO", "0.0").strip()
BOSS_EXPLORER_RATIO = os.environ.get("STS2_BOSS_EXPLORER_RATIO", "0.0").strip()
CALIBRATE_VMACRO = os.environ.get("STS2_CALIBRATE_VMACRO", "0").strip() in ("1", "true", "True", "yes")
EVAL_A0_PREFIX = os.environ.get("STS2_EVAL_A0_PREFIX", "heldout_a0_")
EVAL_A10_PREFIX = os.environ.get("STS2_EVAL_A10_PREFIX", "heldout_a10_")
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[COLAB-ARENA] $ {' '.join(cmd)}", flush=True)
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
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO before running scripts/run_colab_v8_arena.py")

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
        "scripts/train_v8_arena.py",
        "--run-tag", RUN_TAG,
        "--stage", STAGE,
        "--character", CHARACTER,
        "--init-v7-ckpt", INIT_V7_CKPT,
        "--iters", ITERS,
        "--fights-per-iter", FIGHTS_PER_ITER,
        "--harvest-games", HARVEST_GAMES,
        "--eval-every", EVAL_EVERY,
        "--eval-games", EVAL_GAMES,
        "--eval-a10-games", EVAL_A10_GAMES,
        "--search-prob", SEARCH_PROB,
        "--search-kl-coef", SEARCH_KL_COEF,
        "--workers", WORKERS,
        "--envs-per-worker", ENVS_PER_WORKER,
        "--optimizer", OPTIMIZER,
        "--eval-a0-prefix", EVAL_A0_PREFIX,
        "--eval-a10-prefix", EVAL_A10_PREFIX,
        "--synth-boss-ratio", SYNTH_BOSS_RATIO,
        "--boss-explorer-ratio", BOSS_EXPLORER_RATIO,
        "--hf-repo", HF_REPO,
    ]
    if BOSS_FOCUS:
        cmd.append("--boss-focus")
    if CALIBRATE_VMACRO:
        cmd.append("--calibrate-vmacro")
    run(cmd, cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
