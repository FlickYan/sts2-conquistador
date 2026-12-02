#!/usr/bin/env python3
"""Smoke test & speed benchmark: run Ironclad A10 headless games on STS2 v0.114.0."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DLL_PATH = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
DOTNET_BIN = os.environ.get("DOTNET_BIN", "/opt/homebrew/opt/dotnet@9/bin/dotnet")


def pick_action(state: dict) -> dict:
    dec = state.get("decision")
    if dec == "map_select":
        nodes = state.get("choices") or []
        if not nodes:
            return {"cmd": "action", "action": "proceed"}
        n = nodes[0]
        return {
            "cmd": "action",
            "action": "select_map_node",
            "args": {"col": n["col"], "row": n["row"]},
        }
    if dec == "event_choice":
        opts = [o for o in (state.get("options") or []) if not o.get("is_locked")]
        if not opts:
            return {"cmd": "action", "action": "leave_room"}
        return {"cmd": "action", "action": "choose_option", "args": {"option_index": opts[0]["index"]}}
    if dec == "rest_site":
        opts = [o for o in (state.get("options") or []) if o.get("is_enabled", True)]
        if not opts:
            return {"cmd": "action", "action": "leave_room"}
        heal = next((o for o in opts if o.get("option_id") == "HEAL"), opts[0])
        return {"cmd": "action", "action": "choose_option", "args": {"option_index": heal["index"]}}
    if dec == "combat_play":
        hand = state.get("hand") or []
        energy = state.get("energy", 0)
        enemies = [e for e in (state.get("enemies") or []) if e.get("hp", 0) > 0]
        target = enemies[0]["index"] if enemies else 0
        for card in hand:
            if card.get("can_play") and card.get("cost", 0) <= energy:
                args = {"card_index": card["index"]}
                if card.get("target_type") == "AnyEnemy" and enemies:
                    args["target_index"] = target
                return {"cmd": "action", "action": "play_card", "args": args}
        return {"cmd": "action", "action": "end_turn"}
    if dec == "card_reward":
        cards = state.get("cards") or []
        if cards:
            return {"cmd": "action", "action": "select_card_reward", "args": {"card_index": 0}}
        return {"cmd": "action", "action": "skip_card_reward"}
    if dec == "card_select":
        cards = state.get("cards") or []
        min_sel = max(1, int(state.get("min_select", 1)))
        indices = ",".join(str(c["index"]) for c in cards[:min_sel])
        return {"cmd": "action", "action": "select_cards", "args": {"indices": indices}}
    if dec == "bundle_select":
        return {"cmd": "action", "action": "select_bundle", "args": {"bundle_index": 0}}
    if dec == "shop":
        return {"cmd": "action", "action": "leave_room"}
    return {"cmd": "action", "action": "proceed"}


def run_benchmark(num_runs: int = 5, ascension: int = 10, lang: str = "zh") -> int:
    env = os.environ.copy()
    env["STS2_LIB"] = str(REPO_ROOT / "gamebin/patched")
    env["DOTNET_CLI_HOME"] = str(REPO_ROOT / ".dotnet")
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"

    proc = subprocess.Popen(
        [DOTNET_BIN, str(DLL_PATH)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )

    def send(payload: dict) -> dict:
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Headless process exited unexpectedly. stderr:\n{err}")
        return json.loads(line)

    ready = json.loads(proc.stdout.readline())
    print(f"Host ready: {ready}")

    total_steps = 0
    t0 = time.perf_counter()

    for i in range(num_runs):
        seed = f"a10_smoke_{i + 1}"
        run_t0 = time.perf_counter()
        state = send({
            "cmd": "start_run",
            "character": "Ironclad",
            "ascension": ascension,
            "seed": seed,
            "lang": lang,
        })

        if i == 0:
            p = state.get("player", {})
            print(
                f"[Seed {seed} initial check] decision={state.get('decision')} "
                f"hp={p.get('hp')}/{p.get('max_hp')} gold={p.get('gold')} "
                f"deck_size={len(p.get('deck') or [])} "
                f"potion_slots={p.get('max_potions', p.get('potion_slots'))} "
                f"deck_sample={[c.get('name') for c in (p.get('deck') or [])[-3:]]}"
            )

        steps = 0
        errors = 0
        while state.get("decision") != "game_over" and state.get("type") not in ("game_over", "victory") and steps < 2000:
            if state.get("type") == "error":
                errors += 1
                print(f"  [ERROR on {seed} step {steps}]: {state.get('message')}")
                if errors >= 3:
                    break
                state = send({"cmd": "action", "action": "proceed"})
                steps += 1
                continue
            cmd = pick_action(state)
            state = send(cmd)
            steps += 1

        elapsed = time.perf_counter() - run_t0
        total_steps += steps
        ctx = state.get("context") or {}
        print(
            f"Run {i + 1}/{num_runs} ({seed}): type={state.get('type')} "
            f"victory={state.get('victory')} act={ctx.get('act', state.get('act'))} "
            f"floor={ctx.get('floor', state.get('floor'))} steps={steps} "
            f"time={elapsed:.2f}s ({steps / max(elapsed, 1e-6):.1f} steps/s)"
        )

    total_elapsed = time.perf_counter() - t0
    send({"cmd": "quit"})
    proc.wait(timeout=5)
    print(
        f"\nTOTAL: {num_runs} Ironclad A{ascension} runs, {total_steps} decisions "
        f"in {total_elapsed:.2f}s ({total_steps / max(total_elapsed, 1e-6):.1f} decisions/s, "
        f"{num_runs / max(total_elapsed, 1e-6):.2f} runs/s single-process)"
    )
    return 0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    sys.exit(run_benchmark(num_runs=n))
