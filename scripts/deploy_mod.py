#!/usr/bin/env python3
"""Cross-platform (macOS / Windows) builder & installer for Sts2AssistantMod.

Builds `src/Sts2AssistantMod` in Release mode and copies:
  - Sts2AssistantMod.dll
  - Sts2AssistantMod.json
  - rating_labels.json
into the local Steam Slay the Spire 2 `mods/Sts2AssistantMod/` directory.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MOD_PROJ = REPO_ROOT / "src/Sts2AssistantMod/Sts2AssistantMod.csproj"
MOD_BIN = REPO_ROOT / "src/Sts2AssistantMod/bin/Release/net9.0"


def resolve_dotnet() -> str:
    for cand in (
        os.environ.get("DOTNET_BIN") or "",
        "/opt/homebrew/opt/dotnet@9/bin/dotnet",
        "/usr/local/share/dotnet/dotnet",
        shutil.which("dotnet") or "",
    ):
        if cand and Path(cand).exists():
            return cand
    return "dotnet"


def detect_mods_dir() -> Path:
    system = platform.system()
    home = Path.home()
    if system == "Darwin":
        return (
            home
            / "Library/Application Support/Steam/steamapps/common/Slay the Spire 2"
            / "SlayTheSpire2.app/Contents/MacOS/mods/Sts2AssistantMod"
        )
    if system == "Windows":
        for drive in ("C:", "D:", "E:", "F:"):
            for sub in (
                "Program Files (x86)/Steam/steamapps/common/Slay the Spire 2",
                "SteamLibrary/steamapps/common/Slay the Spire 2",
            ):
                base = Path(f"{drive}/{sub}")
                if base.exists():
                    return base / "mods/Sts2AssistantMod"
    return home / ".local/share/Steam/steamapps/common/Slay the Spire 2/mods/Sts2AssistantMod"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mods-dir", type=Path, default=None, help="Override destination mod directory")
    parser.add_argument("--build-only", action="store_true", help="Compile Mod DLL without copying into Steam")
    args = parser.parse_args()

    env = os.environ.copy()
    if platform.system() != "Windows":
        env.setdefault("DOTNET_CLI_HOME", str(REPO_ROOT / ".dotnet"))
        env.setdefault("NUGET_PACKAGES", str(REPO_ROOT / ".nuget"))
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"

    print("Building Sts2AssistantMod (Release)...")
    subprocess.run(
        [resolve_dotnet(), "build", "-c", "Release", str(MOD_PROJ)],
        check=True,
        env=env,
    )

    if args.build_only:
        print(f"Build complete: {MOD_BIN / 'Sts2AssistantMod.dll'}")
        return 0

    dest = args.mods_dir or detect_mods_dir()
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("Sts2AssistantMod.dll", "Sts2AssistantMod.json", "rating_labels.json", "ancient_rules.json", "boss_counter_rules.json"):
        src = MOD_BIN / fname
        if not src.exists():
            raise FileNotFoundError(f"Expected build artifact missing: {src}")
        shutil.copy2(src, dest / fname)
        print(f"  [DEPLOYED] {fname} -> {dest / fname}")

    policy_weights_src = REPO_ROOT / "checkpoints/policy.sts2w"
    if not policy_weights_src.exists():
        policy_weights_src = REPO_ROOT / "checkpoints/v4_policy.sts2w"
    if policy_weights_src.exists():
        shutil.copy2(policy_weights_src, dest / policy_weights_src.name)
        print(f"  [DEPLOYED] {policy_weights_src.name} ({policy_weights_src.stat().st_size / 1e6:.2f} MB) -> {dest / policy_weights_src.name}")
    else:
        print("  [INFO] No checkpoints/policy.sts2w found yet; run scripts/export_policy_for_mod.py to export.")

    weights_src = REPO_ROOT / "checkpoints/entity_value.sts2w"
    if weights_src.exists():
        shutil.copy2(weights_src, dest / "entity_value.sts2w")
        print(f"  [DEPLOYED] entity_value.sts2w -> {dest / 'entity_value.sts2w'}")
    else:
        print("  [INFO] No checkpoints/entity_value.sts2w found yet; Mod will use analytical evaluator until exported.")

    print(f"\nDone! Launch Slay the Spire 2 from Steam to see the STS2 AI Assistant overlay.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
