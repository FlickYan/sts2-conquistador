#!/usr/bin/env python3
"""Automated verification tests for the Strict No-SL Observation Barrier and Schema v1.0."""
from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DLL_PATH = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
DOTNET_BIN = os.environ.get("DOTNET_BIN", "/opt/homebrew/opt/dotnet@9/bin/dotnet")


class HeadlessClient:
    def __init__(self, extra_args: list[str] | None = None):
        env = os.environ.copy()
        env["STS2_LIB"] = str(REPO_ROOT / "gamebin/patched")
        env["DOTNET_CLI_HOME"] = str(REPO_ROOT / ".dotnet")
        env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
        cmd = [DOTNET_BIN, str(DLL_PATH)] + (extra_args or [])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
            cwd=str(REPO_ROOT),
        )
        assert self.proc.stdout is not None
        self.ready = json.loads(self.proc.stdout.readline())

    def send(self, payload: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Headless process closed stdout unexpectedly")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.send({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def _find_forbidden_keys(obj, path="") -> list[str]:
    forbidden = {"seed", "rng", "serializable_rng", "rng_state"}
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{path}.{k}" if path else k
            if k.lower() in forbidden:
                hits.append(full)
            hits.extend(_find_forbidden_keys(v, full))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(_find_forbidden_keys(item, f"{path}[{i}]"))
    return hits


class TestStrictNoSlBarrier(unittest.TestCase):
    def test_strict_nosl_blocks_cheat_commands_and_enforces_schema(self):
        client = HeadlessClient(extra_args=["--quiet"])
        try:
            self.assertTrue(client.ready.get("nosl_enforced"))
            self.assertEqual(client.ready.get("schema_version"), "1.0")

            state = client.send({
                "cmd": "start_run",
                "character": "Ironclad",
                "ascension": 10,
                "seed": "nosl_unit_1",
                "lang": "zh",
            })

            # Schema v1.0 & future-proofing checks
            self.assertEqual(state.get("schema_version"), "1.0")
            self.assertEqual(state.get("game_mode"), "standard")
            self.assertEqual(state.get("ascension"), 10)
            self.assertTrue(state.get("nosl_enforced"))
            self.assertIsInstance(state.get("players"), list)
            self.assertEqual(len(state["players"]), 1)

            # A10 rule verification
            p = state["player"]
            self.assertEqual(p["character_id"], "CHARACTER.IRONCLAD")
            self.assertEqual(p["hp"], 64)
            self.assertEqual(p["max_hp"], 80)
            self.assertEqual(p["max_potions"], 2)  # A4 TightBelt
            deck_ids = [c["id"] for c in p["deck"]]
            self.assertIn("CARD.ASCENDERS_BANE", deck_ids)  # A5 AscendersBane
            self.assertEqual(p["relics"][0]["id"], "RELIC.BURNING_BLOOD")

            # Zero RNG / seed leakage
            self.assertEqual(_find_forbidden_keys(state), [])

            # Cheat / SL commands must be rejected
            for bad_cmd in (
                {"cmd": "set_player", "hp": 999},
                {"cmd": "set_draw_order", "cards": ["BASH"]},
                {"cmd": "enter_room", "type": "shop"},
                {"cmd": "load_save", "json": "{}"},
                {"cmd": "write_continue_save", "path": "/tmp/nope.json"},
            ):
                resp = client.send(bad_cmd)
                self.assertEqual(resp.get("type"), "error")
                self.assertEqual(resp.get("error_code"), "nosl_violation")
        finally:
            client.close()

    def test_combat_and_map_expose_human_visible_fields_without_draw_order_leak(self):
        # Use --allow-debug ONLY to test whether permuting internal draw order leaks into observation
        client = HeadlessClient(extra_args=["--quiet", "--allow-debug"])
        try:
            s = client.send({
                "cmd": "start_run",
                "character": "Ironclad",
                "ascension": 10,
                "seed": "nosl_draw_order_test",
                "lang": "en",
            })
            # Finish Neow event
            if s.get("decision") == "event_choice":
                s = client.send({"cmd": "action", "action": "choose_option", "args": {"option_index": 0}})
            # Handle possible card_reward/card_select from Neow
            for _ in range(5):
                if s.get("decision") == "card_reward":
                    s = client.send({"cmd": "action", "action": "skip_card_reward"})
                elif s.get("decision") == "card_select":
                    s = client.send({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
                else:
                    break

            self.assertEqual(s.get("decision"), "map_select")
            self.assertIn("map", s)
            self.assertGreater(len(s.get("choices", [])), 0)

            # Enter first combat room
            node = s["choices"][0]
            combat = client.send({
                "cmd": "action",
                "action": "select_map_node",
                "args": {"col": node["col"], "row": node["row"]},
            })
            self.assertEqual(combat.get("decision"), "combat_play")
            self.assertIn("draw_pile", combat)
            self.assertIn("discard_pile", combat)
            self.assertIn("exhaust_pile", combat)
            self.assertGreater(len(combat["draw_pile"]), 1)
            self.assertIn("id", combat["enemies"][0])
            self.assertIn("upgraded", combat["hand"][0])

            # Verify draw_pile is canonically sorted by (id, upgraded, cost)
            keys = [(c["id"], int(c["upgraded"]), c["cost"]) for c in combat["draw_pile"]]
            self.assertEqual(keys, sorted(keys), "draw_pile must be canonically sorted!")

            # Now reverse the internal draw pile order using debug command and re-verify
            entries = [c["id"].split(".", 1)[-1] for c in combat["draw_pile"]]
            reversed_entries = list(reversed(entries))
            client.send({"cmd": "set_draw_order", "cards": reversed_entries})
            # Check draw_pile order after a no-op / next decision or verify ordering invariant holds
            # Play a non-drawing Defend if available, or simply re-verify sortedness
            defend = next((c for c in combat["hand"] if c["id"] == "CARD.DEFEND_IRONCLAD" and c.get("can_play")), None)
            if defend:
                after = client.send({"cmd": "action", "action": "play_card", "args": {"card_index": defend["index"]}})
                self.assertEqual(after["draw_pile"], combat["draw_pile"])
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
