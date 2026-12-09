#!/usr/bin/env python3
"""Google Colab VM Bootstrapper & Trainer Launcher for STS2 Conquistador.

Designed to be executed via `colab exec -s <name> --env HF_TOKEN=... --env STS2_HF_REPO=... -f scripts/run_colab.py`
or `colab run --gpu L4 ...`. Never hardcodes secrets or personal repo IDs.
"""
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

RUN_TAG = os.environ.get("STS2_RUN_TAG", "v6_04")
STAGE = os.environ.get("STS2_STAGE", "a0")
ITERS = os.environ.get("STS2_ITERS", "48")
INIT_CKPT = os.environ.get("STS2_INIT_CKPT", "runs/ckpts_v6_03_a0/v6_03_best.pt")
A10_MIX = os.environ.get("STS2_A10_MIX", "0.20")
MAX_MINUTES = os.environ.get("STS2_MAX_MINUTES", "0")
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[COLAB] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def ensure_dotnet9() -> str:
    existing = shutil.which("dotnet")
    cand = str(DOTNET_BIN) if DOTNET_BIN.exists() else (existing or "")
    if cand:
        out = subprocess.run([cand, "--list-runtimes"], capture_output=True, text=True).stdout
        if "Microsoft.NETCore.App 9." in out:
            print(f"[COLAB] .NET 9 Runtime OK: {cand}", flush=True)
            return cand
    print("[COLAB] Installing .NET 9.0 Runtime into /root/.dotnet ...", flush=True)
    install_sh = Path("/tmp/dotnet-install.sh")
    run(["curl", "-sSL", "https://dot.net/v1/dotnet-install.sh", "-o", str(install_sh)])
    run(["bash", str(install_sh), "--channel", "9.0", "--runtime", "dotnet", "--install-dir", str(DOTNET_DIR)])
    if not DOTNET_BIN.exists():
        raise RuntimeError(".NET 9 installation failed")
    return str(DOTNET_BIN)


def main() -> None:
    if not HF_REPO or not HF_TOKEN:
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO via --env before running scripts/run_colab.py")

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    print(f"[COLAB] Hardware: {os.cpu_count()} vCPU | GPU={gpu} | bf16={bf16}", flush=True)

    # 1. Ensure huggingface_hub
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])

    # 2. Ensure .NET 9 Runtime
    dotnet_bin = ensure_dotnet9()

    # 3. Clone or update repo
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

    # 4. Pull private headless gamebin bundle
    if not ((REPO_DIR / "prebuilt/Sts2Headless.dll").exists() and (REPO_DIR / "gamebin/patched/sts2.dll").exists()):
        run([sys.executable, "scripts/hf_relay.py", "pull-gamebin", "--hf-repo", HF_REPO], cwd=REPO_DIR, env=env)

    # 5. Pre-flight .NET 9 + Harmony verification
    probe = subprocess.run(
        [dotnet_bin, "--roll-forward", "Minor", str(REPO_DIR / "prebuilt/Sts2Headless.dll")],
        input='{"cmd":"start_run","character":"Ironclad","ascension":0,"seed":"colab_preflight","lang":"en"}\n',
        capture_output=True,
        text=True,
        cwd=str(REPO_DIR),
        env=env,
        timeout=30,
    )
    if "Patched LocTable.GetRawText" not in (probe.stdout + probe.stderr):
        raise RuntimeError(f".NET 9 Harmony preflight failed!\nSTDERR:\n{probe.stderr[:1200]}")
    print("[COLAB] Pre-flight .NET 9 + Harmony OK (0 errors)!", flush=True)

    # 6. Launch universal trainer on colab_gpu profile
    train_cmd = [
        sys.executable,
        "-u",
        "scripts/train_universal.py",
        "--profile", "colab_gpu",
        "--run-tag", RUN_TAG,
        "--stage", STAGE,
        "--iters", ITERS,
        "--init-ckpt", INIT_CKPT,
        "--a10-mix", A10_MIX,
        "--paired-seeds",
        "--hf-repo", HF_REPO,
    ]
    if float(MAX_MINUTES) > 0:
        train_cmd += ["--max-minutes", MAX_MINUTES]

    run(train_cmd, cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
