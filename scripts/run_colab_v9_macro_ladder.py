#!/usr/bin/env python3
"""Google Colab L4 Bootstrapper & Launcher for Brain v9.06 Stage B Macro Ascension Ladder."""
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

RUN_TAG = os.environ.get("STS2_RUN_TAG", "v9_06_macro_ladder")
STAGE = os.environ.get("STS2_STAGE", "a10")
CHARACTER = os.environ.get("STS2_CHARACTER", "Ironclad")
INIT_V7_CKPT = os.environ.get("STS2_INIT_V7_CKPT", "runs/ckpts_v9_05b_arena_a10/v9_05b_arena_latest.pt").strip()
ITERS = os.environ.get("STS2_ITERS", "24")
GAMES_PER_ITER = os.environ.get("STS2_GAMES_PER_ITER", "576")
GROUP_K = os.environ.get("STS2_GROUP_K", "6")
ARCH_SEED_PROB = os.environ.get("STS2_ARCH_SEED_PROB", "0.35")
LADDER_MIX = os.environ.get("STS2_LADDER_MIX", "7:0.25,8:0.25,9:0.30,10:0.20")
MACRO_SOFTEN = os.environ.get("STS2_MACRO_SOFTEN", "0.60")
CARD_TEMP = os.environ.get("STS2_CARD_TEMP", "1.6")
CARD_EPS = os.environ.get("STS2_CARD_EPS", "0.20")
DV_ETA = os.environ.get("STS2_DV_ETA", "0.25")
EVAL_EVERY = os.environ.get("STS2_EVAL_EVERY", "3")
EVAL_A0_GAMES = os.environ.get("STS2_EVAL_A0_GAMES", "50")
EVAL_A9_GAMES = os.environ.get("STS2_EVAL_A9_GAMES", "100")
EVAL_A10_GAMES = os.environ.get("STS2_EVAL_A10_GAMES", "200")
WORKERS = os.environ.get("STS2_WORKERS", "12")
ENVS_PER_WORKER = os.environ.get("STS2_ENVS_PER_WORKER", "8")
OPTIMIZER = os.environ.get("STS2_OPTIMIZER", "adamw")
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
GIT_BRANCH = os.environ.get("STS2_GIT_BRANCH", "").strip()  # e.g. a feature branch with v9.07
# v9.07 Part A / Part B (empty = disabled, i.e. identical to v9.06)
SEMANTICS = os.environ.get("STS2_SEMANTICS", "").strip()            # e.g. data/semantics/card_semantics.json
ARCH_EXPLORE_FRAC = os.environ.get("STS2_ARCH_EXPLORE_FRAC", "").strip()  # e.g. 0.67
ARCH_EPS = os.environ.get("STS2_ARCH_EPS", "0.35")
ARCH_BETA = os.environ.get("STS2_ARCH_BETA", "6.0")
ARCH_SKIP_SCORE = os.environ.get("STS2_ARCH_SKIP_SCORE", "0.45")


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[COLAB-STAGE-B] $ {' '.join(cmd)}", flush=True)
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
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO before running scripts/run_colab_v9_macro_ladder.py")

    dotnet_bin = ensure_dotnet9()
    if (REPO_DIR / ".git").exists():
        if GIT_BRANCH:
            run(["git", "fetch", "--depth", "1", "origin", GIT_BRANCH], cwd=REPO_DIR)
            run(["git", "checkout", "-B", GIT_BRANCH, "FETCH_HEAD"], cwd=REPO_DIR)
        else:
            run(["git", "pull", "--ff-only"], cwd=REPO_DIR)
    else:
        clone = ["git", "clone", "--depth", "1"] + (["--branch", GIT_BRANCH] if GIT_BRANCH else []) + [REPO_URL, str(REPO_DIR)]
        run(clone)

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
        "scripts/train_v9_macro_ladder.py",
        "--run-tag", RUN_TAG,
        "--stage", STAGE,
        "--character", CHARACTER,
        "--init-v7-ckpt", INIT_V7_CKPT,
        "--iters", ITERS,
        "--games-per-iter", GAMES_PER_ITER,
        "--group-k", GROUP_K,
        "--arch-seed-prob", ARCH_SEED_PROB,
        "--ladder-mix", LADDER_MIX,
        "--macro-soften", MACRO_SOFTEN,
        "--card-temp", CARD_TEMP,
        "--card-eps", CARD_EPS,
        "--dv-eta", DV_ETA,
        "--eval-every", EVAL_EVERY,
        "--eval-a0-games", EVAL_A0_GAMES,
        "--eval-a9-games", EVAL_A9_GAMES,
        "--eval-a10-games", EVAL_A10_GAMES,
        "--workers", WORKERS,
        "--envs-per-worker", ENVS_PER_WORKER,
        "--optimizer", OPTIMIZER,
        "--hf-repo", HF_REPO,
    ]
    if SEMANTICS:
        cmd += ["--semantics", SEMANTICS]
    if ARCH_EXPLORE_FRAC:
        cmd += [
            "--arch-explore-frac", ARCH_EXPLORE_FRAC,
            "--arch-eps", ARCH_EPS,
            "--arch-beta", ARCH_BETA,
            "--arch-skip-score", ARCH_SKIP_SCORE,
        ]
    run(cmd, cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
