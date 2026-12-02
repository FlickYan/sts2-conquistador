#!/usr/bin/env python3
"""Cross-platform importer for Slay the Spire 2 binaries and localization tables.

Copies proprietary game assemblies from a local Steam installation into the
gitignored `gamebin/` directory, records version metadata, and extracts
English/Chinese localization JSON tables from the Godot `.pck` archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import sys
from pathlib import Path

REQUIRED_DLLS = [
    "sts2.dll",
    "SmartFormat.dll",
    "SmartFormat.ZString.dll",
    "Sentry.dll",
    "Sentry.Godot.dll",
    "Steamworks.NET.dll",
    "MonoMod.Backports.dll",
    "MonoMod.ILHelpers.dll",
    "0Harmony.dll",
    "System.IO.Hashing.dll",
]


def detect_game_roots() -> list[Path]:
    system = platform.system()
    home = Path.home()
    candidates: list[Path] = []

    env_dir = os.environ.get("STS2_GAME_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    if system == "Darwin":
        app_res = (
            home
            / "Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources"
        )
        arch = platform.machine().lower()
        if "arm" in arch or "aarch64" in arch:
            candidates.append(app_res / "data_sts2_macos_arm64")
            candidates.append(app_res / "data_sts2_macos_x86_64")
        else:
            candidates.append(app_res / "data_sts2_macos_x86_64")
            candidates.append(app_res / "data_sts2_macos_arm64")
        candidates.append(app_res)
    elif system == "Windows":
        for drive in ("C:", "D:", "E:", "F:"):
            base = Path(f"{drive}/Program Files (x86)/Steam/steamapps/common/Slay the Spire 2")
            candidates.append(base / "data_sts2_windows_x86_64")
            candidates.append(base)
            alt = Path(f"{drive}/SteamLibrary/steamapps/common/Slay the Spire 2")
            candidates.append(alt / "data_sts2_windows_x86_64")
            candidates.append(alt)
    else:
        for base in (
            home / ".steam/steam/steamapps/common/Slay the Spire 2",
            home / ".local/share/Steam/steamapps/common/Slay the Spire 2",
        ):
            candidates.append(base / "data_sts2_linuxbsd_x86_64")
            candidates.append(base)

    return candidates


def find_dll_dir(manual_dir: Path | None) -> Path:
    candidates = [manual_dir.expanduser()] if manual_dir else detect_game_roots()
    for cand in candidates:
        if not cand.exists():
            continue
        if (cand / "sts2.dll").is_file():
            return cand.resolve()
        found = next(cand.rglob("sts2.dll"), None)
        if found:
            return found.parent.resolve()
    raise FileNotFoundError(
        "Could not locate sts2.dll. Pass --game-dir or set STS2_GAME_DIR."
    )


def find_sibling_file(dll_dir: Path, pattern: str) -> Path | None:
    for search_root in (dll_dir, dll_dir.parent, dll_dir.parent.parent):
        if not search_root.exists():
            continue
        matches = list(search_root.glob(pattern))
        if matches:
            return matches[0]
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_localization(pck_path: Path, out_root: Path) -> int:
    tables: list[tuple[list[str], int, int, bytes]] = []
    with pck_path.open("rb") as stream:
        def read(fmt: str):
            return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))

        magic, version, _, _, _, flags = read("<6I")
        if magic != 0x43504447 or version not in (2, 3) or (flags & 1):
            raise ValueError("Expected an unencrypted Godot PCK v2 or v3 archive")
        (base,) = read("<Q")
        if version == 3:
            (directory,) = read("<Q")
            stream.seek(directory)
        else:
            stream.seek(64, 1)
        (count,) = read("<I")
        for _ in range(count):
            (length,) = read("<I")
            name = stream.read(length).rstrip(b"\0").decode("utf-8")
            offset, size = read("<QQ")
            digest = stream.read(16)
            (entry_flags,) = read("<I")
            parts = name.removeprefix("res://").split("/")
            if (
                len(parts) == 3
                and parts[0] == "localization"
                and parts[1] in ("eng", "zhs")
                and parts[2].endswith(".json")
            ):
                if entry_flags:
                    raise ValueError(f"Unsupported PCK entry flags: {name}")
                tables.append((parts, base + offset, size, digest))

        contents: list[tuple[Path, bytes]] = []
        for parts, offset, size, digest in tables:
            stream.seek(offset)
            data = stream.read(size)
            if hashlib.md5(data).digest() != digest:
                raise ValueError(f"PCK MD5 mismatch: {parts}")
            json.loads(data)
            contents.append((out_root / f"localization_{parts[1]}" / parts[2], data))

    if not contents:
        raise ValueError("No eng/zhs localization tables found in PCK")

    for target, data in contents:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return len(contents)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", type=Path, default=None, help="Path to STS2 game directory")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "gamebin",
        help="Destination directory (default: <repo>/gamebin)",
    )
    args = parser.parse_args()

    dll_dir = find_dll_dir(args.game_dir)
    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found STS2 DLL directory: {dll_dir}")

    copied: dict[str, str] = {}
    missing: list[str] = []
    for dll in REQUIRED_DLLS:
        src = dll_dir / dll
        if not src.is_file():
            found = next(dll_dir.rglob(dll), None)
            src = found if found else src
        if src.is_file():
            dst = raw_dir / dll
            shutil.copy2(src, dst)
            copied[dll] = sha256_file(dst)
            print(f"  [OK] {dll}")
        else:
            missing.append(dll)
            print(f"  [WARN] Missing {dll}")

    # Also copy real GodotSharp.dll into gamebin/mod_refs/ for compiling in-game C# Mods
    # (kept strictly separate from gamebin/patched/ so headless builds continue using GodotStubs)
    godot_src = dll_dir / "GodotSharp.dll"
    if godot_src.is_file():
        mod_refs = args.out_dir / "mod_refs"
        mod_refs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(godot_src, mod_refs / "GodotSharp.dll")
        print("  [OK] GodotSharp.dll -> mod_refs/ (for in-game Mod compilation)")

    release_info = {}
    release_file = find_sibling_file(dll_dir, "release_info.json")
    if release_file and release_file.is_file():
        release_info = json.loads(release_file.read_text(encoding="utf-8"))
        shutil.copy2(release_file, args.out_dir / "release_info.json")
        print(
            f"  [OK] release_info.json -> version={release_info.get('version')} "
            f"commit={release_info.get('commit')}"
        )

    loc_count = 0
    pck_file = find_sibling_file(dll_dir, "*.pck")
    if pck_file and pck_file.is_file():
        loc_count = extract_localization(pck_file, args.out_dir)
        print(f"  [OK] Extracted {loc_count} localization JSON tables from {pck_file.name}")
    else:
        print("  [WARN] No .pck file found; skipped localization extraction")

    manifest = {
        "source_dll_dir": str(dll_dir),
        "platform": platform.system(),
        "arch": platform.machine(),
        "release_info": release_info,
        "localization_tables": loc_count,
        "missing_dlls": missing,
        "dll_sha256": copied,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
