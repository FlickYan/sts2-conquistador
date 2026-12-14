#!/usr/bin/env python3
"""Google Colab L4 Bootstrapper & Launcher for Brain v10 Ascension Ladder (new character)."""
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

ENV_ARGS = {
    "STS2_RUN_TAG": ("--run-tag", "v10_silent"),
    "STS2_CHARACTER": ("--character", "Silent"),
    "STS2_INIT_V7_CKPT": ("--init-v7-ckpt", "runs/ckpts_v9_05b_arena_a10/v9_05b_arena_latest.pt"),
    "STS2_ITERS": ("--iters", "150"),
    "STS2_GAMES_PER_ITER": ("--games-per-iter", "480"),
    "STS2_GROUP_K": ("--group-k", "4"),
    "STS2_REHEARSAL": ("--rehearsal", "0.20"),
    "STS2_FDR_RATIO": ("--fdr-ratio", "0.15"),
    "STS2_EVAL_EVERY": ("--eval-every", "3"),
    "STS2_EVAL_TARGET_GAMES": ("--eval-target-games", "150"),
    "STS2_EVAL_A0_GAMES": ("--eval-a0-games", "50"),
    "STS2_EVAL_A10_GAMES": ("--eval-a10-games", "100"),
    "STS2_MIN_STAGE_ITERS": ("--min-stage-iters", "4"),
    "STS2_WORKERS": ("--workers", "12"),
    "STS2_ENVS_PER_WORKER": ("--envs-per-worker", "8"),
    "STS2_OPTIMIZER": ("--optimizer", "muon"),
    "STS2_ARCH_EXPLORE_FRAC": ("--arch-explore-frac", "0.0"),
    "STS2_ARCH_EPS": ("--arch-eps", "0.35"),
    "STS2_ARCH_BETA": ("--arch-beta", "6.0"),
    "STS2_ARCH_SKIP_SCORE": ("--arch-skip-score", "0.45"),
    "STS2_SEM_LR_MULT": ("--sem-lr-mult", "15.0"),
    "STS2_ARCH_SEED_PROB": ("--arch-seed-prob", "0.0"),
    "STS2_ARCH_IMIT_COEF": ("--arch-imit-coef", "0.0"),
}
OPT_ENV_ARGS = {
    "STS2_SEMANTICS": "--semantics",
    "STS2_ARCHETYPES": "--archetypes",
}
GIT_BRANCH = os.environ.get("STS2_GIT_BRANCH", "main").strip()
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[COLAB-V10] $ {' '.join(cmd)}", flush=True)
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
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO before running scripts/run_colab_v10_ladder.py")
    dotnet_bin = ensure_dotnet9()
    if (REPO_DIR / ".git").exists():
        run(["git", "fetch", "--depth", "1", "origin", GIT_BRANCH], cwd=REPO_DIR)
        run(["git", "checkout", "-B", GIT_BRANCH, "FETCH_HEAD"], cwd=REPO_DIR)
    else:
        run(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, REPO_URL, str(REPO_DIR)])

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

    sem_rel = os.environ.get("STS2_SEMANTICS", "").strip()
    if sem_rel:
        sem_dst = REPO_DIR / sem_rel
        if not sem_dst.exists():
            from huggingface_hub import hf_hub_download

            p = hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=f"semantics/{sem_dst.name}", token=HF_TOKEN)
            sem_dst.parent.mkdir(parents=True, exist_ok=True)
            sem_dst.write_bytes(Path(p).read_bytes())
            print(f"[COLAB-V10] pulled {sem_dst} from hf://{HF_REPO}/semantics/{sem_dst.name}", flush=True)

    cmd = [sys.executable, "-u", "scripts/train_v10_ladder.py", "--hf-repo", HF_REPO]
    for ek, (flag, default) in ENV_ARGS.items():
        cmd += [flag, os.environ.get(ek, default).strip()]
    for ek, flag in OPT_ENV_ARGS.items():
        val = os.environ.get(ek, "").strip()
        if val:
            cmd += [flag, val]
    if os.environ.get("STS2_NO_ATTACH_SEMANTICS", "") == "1":
        cmd.append("--no-attach-semantics")
    if os.environ.get("STS2_KEEP_MACRO_HEADS", "") == "1":
        cmd.append("--keep-macro-heads")
    run(cmd, cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
