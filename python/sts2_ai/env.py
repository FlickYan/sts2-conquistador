"""Strict No-SL Python interface to the STS2Headless (.NET 9)真引擎 runner."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

try:
    import orjson as _orjson

    def _loads_json(line: str) -> dict[str, Any]:
        return _orjson.loads(line)
except ImportError:
    def _loads_json(line: str) -> dict[str, Any]:
        return json.loads(line)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DLL = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"


def resolve_dotnet() -> str:
    env_bin = os.environ.get("DOTNET_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in (
        "/opt/homebrew/opt/dotnet@9/bin/dotnet",
        "/usr/local/share/dotnet/dotnet",
        r"C:\Program Files\dotnet\dotnet.exe",
        shutil.which("dotnet") or "",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return "dotnet"


class Sts2HeadlessEnv:
    """Persistent single-process client for Sts2Headless.dll with strict No-SL enforced."""

    def __init__(
        self,
        dll_path: Path = DEFAULT_DLL,
        quiet: bool = True,
        lang: str = "zh",
        allow_debug: bool = False,
        compact: bool = False,
    ) -> None:
        self.dll_path = Path(dll_path)
        self.lang = lang
        self.compact = compact
        self._cached_deck: list[dict[str, Any]] | None = None
        env = os.environ.copy()
        env.setdefault("STS2_LIB", str(REPO_ROOT / "gamebin/patched"))
        if platform.system() != "Windows":
            env.setdefault("DOTNET_CLI_HOME", str(REPO_ROOT / ".dotnet"))
        env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
        # Pin strictly to .NET 9.x: 0Harmony/MonoMod in sts2.dll does NOT support CoreCLR 10+!
        env["DOTNET_ROLL_FORWARD"] = "Minor"
        # Workstation GC prevents N processes x M Server-GC threads from thrashing 4-vCPU cloud boxes (Kaggle)
        env.setdefault("DOTNET_gcServer", "0")

        cmd = [resolve_dotnet(), "--roll-forward", "Minor", str(self.dll_path)]
        if quiet:
            cmd.append("--quiet")
        if allow_debug:
            cmd.append("--allow-debug")
        if compact:
            cmd.append("--compact")

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if quiet else None,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(REPO_ROOT),
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            rc = self.proc.wait(timeout=3)
            # Re-run without --quiet to capture exact startup stderr for diagnostics
            diag = subprocess.run(
                [resolve_dotnet(), "--roll-forward", "Minor", str(self.dll_path)],
                input='{"cmd":"quit"}\n',
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=str(REPO_ROOT),
                timeout=10,
            )
            raise RuntimeError(
                f"Sts2Headless failed to start (rc={rc}, cmd={cmd}).\n"
                f"diag_rc={diag.returncode}\nSTDOUT:\n{diag.stdout[:800]}\nSTDERR:\n{diag.stderr[:1200]}"
            )
        self.ready: dict[str, Any] = _loads_json(ready_line)
        if not allow_debug and not self.ready.get("nosl_enforced", False):
            raise RuntimeError("Strict No-SL must be enforced for evaluation/standard runs")

    def send(self, payload: dict[str, Any], timeout_s: float = 12.0) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        cmd_name = payload.get("cmd")
        if cmd_name in ("start_run", "load_save"):
            self._cached_deck = None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
        self.proc.stdin.flush()
        if platform.system() != "Windows":
            import select

            ready, _, _ = select.select([self.proc.stdout], [], [], timeout_s)
            if not ready:
                raise TimeoutError(f"Sts2Headless timed out after {timeout_s}s on {cmd_name}/{payload.get('action')}")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Sts2Headless process exited unexpectedly")
        obj = _loads_json(line)
        if self.compact and isinstance(obj, dict):
            p = obj.get("player")
            if isinstance(p, dict):
                if "deck" in p and p["deck"] is not None:
                    self._cached_deck = p["deck"]
                elif self._cached_deck is not None:
                    p["deck"] = self._cached_deck
        return obj

    def start_run(
        self,
        character: str = "Ironclad",
        ascension: int = 10,
        seed: str | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "cmd": "start_run",
            "character": character,
            "ascension": ascension,
            "lang": self.lang,
        }
        if seed is not None:
            req["seed"] = seed
        # First start_run inside a fresh .NET process triggers ModelDb/LocManager JIT; allow 45s on 4-vCPU cloud boxes
        return self.send(req, timeout_s=45.0)

    def step(self, action: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"cmd": "action", "action": action}
        if args:
            req["args"] = args
        return self.send(req)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send({"cmd": "quit"})
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()

    def __enter__(self) -> "Sts2HeadlessEnv":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
