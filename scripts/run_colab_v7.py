#!/usr/bin/env python3
"""Google Colab L4 Bootstrapper & Launcher for Brain v7.0 Decoupled Entity Transformer."""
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

RUN_TAG = os.environ.get("STS2_RUN_TAG", "v7_00")
STAGE = os.environ.get("STS2_STAGE", "a0")
CHARACTER = os.environ.get("STS2_CHARACTER", "Ironclad")
ITERS = os.environ.get("STS2_ITERS", "48")
TEACHER_CKPT = os.environ.get("STS2_TEACHER_CKPT", "runs/ckpts_v6_03_a0/v6_03_best.pt")
INIT_V7_CKPT = os.environ.get("STS2_INIT_V7_CKPT", "").strip()
A10_MIX = os.environ.get("STS2_A10_MIX", "0.25")
FDR_RATIO = os.environ.get("STS2_FDR_RATIO", "0.25")
COMBAT_TARGET_ENT = os.environ.get("STS2_COMBAT_TARGET_ENT", "0.34")
COMBAT_ENT_WEIGHT = os.environ.get("STS2_COMBAT_ENT_WEIGHT", "0.025")
GAMES_PER_ITER = os.environ.get("STS2_GAMES_PER_ITER", "600")
EVAL_GAMES = os.environ.get("STS2_EVAL_GAMES", "").strip()
EVAL_A10_GAMES = os.environ.get("STS2_EVAL_A10_GAMES", "").strip()
SOUP_TOP_K = os.environ.get("STS2_SOUP_TOP_K", "5")
WORKERS = os.environ.get("STS2_WORKERS", "8")
ENVS_PER_WORKER = os.environ.get("STS2_ENVS_PER_WORKER", "6")
PPO_EPOCHS = os.environ.get("STS2_PPO_EPOCHS", "2")
EMA_DECAY = os.environ.get("STS2_EMA_DECAY", "0.996")
OPTIMIZER = os.environ.get("STS2_OPTIMIZER", "muon")
DISTILL_GAMES = os.environ.get("STS2_DISTILL_GAMES", "450")
DISTILL_EPOCHS = os.environ.get("STS2_DISTILL_EPOCHS", "12")
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[COLAB-V7] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def ensure_dotnet9() -> str:
    existing = shutil.which("dotnet")
    cand = str(DOTNET_BIN) if DOTNET_BIN.exists() else (existing or "")
    if cand:
        out = subprocess.run([cand, "--list-runtimes"], capture_output=True, text=True).stdout
        if "Microsoft.NETCore.App 9." in out:
            print(f"[COLAB-V7] .NET 9 Runtime OK: {cand}", flush=True)
            return cand
    print("[COLAB-V7] Installing .NET 9.0 Runtime into /root/.dotnet ...", flush=True)
    install_sh = Path("/tmp/dotnet-install.sh")
    run(["curl", "-sSL", "https://dot.net/v1/dotnet-install.sh", "-o", str(install_sh)])
    run(["bash", str(install_sh), "--channel", "9.0", "--runtime", "dotnet", "--install-dir", str(DOTNET_DIR)])
    if not DOTNET_BIN.exists():
        raise RuntimeError(".NET 9 installation failed")
    return str(DOTNET_BIN)


def main() -> None:
    if not HF_REPO or not HF_TOKEN:
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO before running scripts/run_colab_v7.py")

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    print(f"[COLAB-V7] Hardware: {os.cpu_count()} vCPU | GPU={gpu} | bf16={bf16}", flush=True)

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])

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

    probe = subprocess.run(
        [dotnet_bin, "--roll-forward", "Minor", str(REPO_DIR / "prebuilt/Sts2Headless.dll"), "--compact"],
        input='{"cmd":"start_run","character":"Ironclad","ascension":0,"seed":"colab_v7_preflight","lang":"en"}\n',
        capture_output=True,
        text=True,
        cwd=str(REPO_DIR),
        env=env,
        timeout=30,
    )
    if '"compact":true' not in probe.stdout or "Patched LocTable.GetRawText" not in (probe.stdout + probe.stderr):
        raise RuntimeError(f".NET 9 Harmony + --compact preflight failed!\nSTDOUT:\n{probe.stdout[:600]}\nSTDERR:\n{probe.stderr[:1200]}")
    print("[COLAB-V7] Pre-flight .NET 9 + Harmony + --compact OK (0 errors)!", flush=True)

    train_cmd = [
        sys.executable,
        "-u",
        "scripts/train_v7.py",
        "--run-tag", RUN_TAG,
        "--stage", STAGE,
        "--character", CHARACTER,
        "--teacher-ckpt", TEACHER_CKPT,
        "--iters", ITERS,
        "--games-per-iter", GAMES_PER_ITER,
        "--a10-mix", A10_MIX,
        "--fdr-ratio", FDR_RATIO,
        "--combat-target-ent", COMBAT_TARGET_ENT,
        "--combat-ent-weight", COMBAT_ENT_WEIGHT,
        "--ppo-epochs", PPO_EPOCHS,
        "--ema-decay", EMA_DECAY,
        "--optimizer", OPTIMIZER,
        "--soup-top-k", SOUP_TOP_K,
        "--distill-games", DISTILL_GAMES,
        "--distill-epochs", DISTILL_EPOCHS,
        "--workers", WORKERS,
        "--envs-per-worker", ENVS_PER_WORKER,
        "--batch-size", "512",
        "--hf-repo", HF_REPO,
    ]
    if EVAL_GAMES:
        train_cmd.extend(["--eval-games", EVAL_GAMES])
    if EVAL_A10_GAMES:
        train_cmd.extend(["--eval-a10-games", EVAL_A10_GAMES])
    if INIT_V7_CKPT:
        train_cmd.extend(["--init-v7-ckpt", INIT_V7_CKPT])
    run(train_cmd, cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
