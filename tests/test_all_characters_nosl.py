#!/usr/bin/env python3
"""Strict No-SL A10 data-readiness smoke tests for Silent, Defect, Regent, Necrobinder (and Fool)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.baseline_agent import HeuristicNoSlAgent
from sts2_ai.env import Sts2HeadlessEnv
from sts2_ai.metadata import GameMetadata


class TestAllCharactersNoSlReadiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = GameMetadata()
        cls.agent = HeuristicNoSlAgent(cls.meta)
        cls.env = Sts2HeadlessEnv(quiet=True, lang="zh")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def _verify_character_a10_smoke(self, character: str, expected_id: str, expected_extra_field: str | None = None):
        pack_path = REPO_ROOT / f"data/characters/{character.lower()}.json"
        self.assertTrue(pack_path.exists(), f"Missing character pack {pack_path}")
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(pack["counts"]["character_cards"], 85)
        self.assertEqual(len(pack["eval_seed_manifest"]["a10_heldout_200"]), 200)

        s = self.env.start_run(character=character, ascension=10, seed=f"char_smoke_{character.lower()}_a10")
        self.assertEqual(s.get("ascension"), 10)
        self.assertTrue(s.get("nosl_enforced"))
        p = s["player"]
        self.assertEqual(p["character_id"], expected_id)
        self.assertEqual(p["max_potions"], 2)  # A4 TightBelt
        deck_ids = [c["id"] for c in p["deck"]]
        self.assertIn("CARD.ASCENDERS_BANE", deck_ids)  # A5 AscendersBane

        saw_combat = False
        saw_extra = expected_extra_field is None
        errors = 0
        for _ in range(300):
            if s.get("decision") == "game_over":
                break
            if s.get("type") == "error":
                errors += 1
                self.assertLess(errors, 3, f"{character} hit repeated error: {s.get('message')}")
                s = self.env.step("proceed")
                continue
            if s.get("decision") == "combat_play":
                saw_combat = True
                # Verify strict No-SL canonical draw pile sorting
                keys = [(c["id"], int(c["upgraded"]), c["cost"]) for c in s.get("draw_pile") or []]
                self.assertEqual(keys, sorted(keys))
                if expected_extra_field and expected_extra_field in s:
                    saw_extra = True
            act, args = self.agent.act(s)
            s = self.env.step(act, args)

        self.assertTrue(saw_combat, f"{character} did not reach combat_play")
        self.assertTrue(saw_extra, f"{character} missing expected combat field '{expected_extra_field}'")

    def test_silent_a10_ready(self):
        self._verify_character_a10_smoke("Silent", "CHARACTER.SILENT")

    def test_defect_a10_ready(self):
        self._verify_character_a10_smoke("Defect", "CHARACTER.DEFECT", expected_extra_field="orb_slots")

    def test_regent_a10_ready(self):
        self._verify_character_a10_smoke("Regent", "CHARACTER.REGENT", expected_extra_field="stars")

    def test_necrobinder_a10_ready(self):
        self._verify_character_a10_smoke("Necrobinder", "CHARACTER.NECROBINDER", expected_extra_field="osty")

    def test_fool_a10_ready(self):
        self._verify_character_a10_smoke("Fool", "CHARACTER.FOOL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
