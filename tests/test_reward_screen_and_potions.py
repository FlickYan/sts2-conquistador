#!/usr/bin/env python3
"""Unit tests for complete reward_screen action space, potion valuation, and joint card+potion turn planning."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.baseline_agent import HeuristicNoSlAgent
from sts2_ai.metadata import GameMetadata
from sts2_ai.potions import profile_potion, should_drink_out_of_combat


class TestRewardScreenAndPotions(unittest.TestCase):
    def setUp(self):
        self.meta = GameMetadata()
        self.agent = HeuristicNoSlAgent(self.meta)

    def test_potion_swap_when_slots_full_on_a10(self):
        # Pick a Rare high-value potion vs a Common low-value potion from live metadata
        rare_pots = [p for p in self.meta.potions.values() if p.get("rarity") == "Rare"]
        common_pots = [p for p in self.meta.potions.values() if p.get("rarity") == "Common" and p.get("usage") == "CombatOnly"]
        self.assertTrue(rare_pots and common_pots)

        best_rare = max(rare_pots, key=lambda p: profile_potion(p["id"], self.meta).tier_value)
        weak_common = min(common_pots, key=lambda p: profile_potion(p["id"], self.meta).tier_value)
        self.assertGreater(
            profile_potion(best_rare["id"], self.meta).tier_value,
            profile_potion(weak_common["id"], self.meta).tier_value + 1.0,
        )

        # Simulate A10 reward_screen with 2 full potion slots holding weak common potions
        state = {
            "decision": "reward_screen",
            "has_open_potion_slots": False,
            "rewards": [
                {
                    "index": 0,
                    "reward_type": "potion",
                    "id": best_rare["id"],
                    "rarity": best_rare["rarity"],
                    "usage": best_rare["usage"],
                    "can_claim": False,
                },
                {
                    "index": 1,
                    "reward_type": "card",
                    "can_claim": True,
                },
            ],
            "player": {
                "hp": 60,
                "max_hp": 80,
                "max_potions": 2,
                "potions": [
                    {"index": 0, "id": weak_common["id"], "usage": "CombatOnly"},
                    {"index": 1, "id": weak_common["id"], "usage": "CombatOnly"},
                ],
                "deck": [],
                "relics": [],
            },
        }
        act, args = self.agent.act(state)
        self.assertEqual(act, "discard_potion")
        self.assertEqual(args, {"potion_index": 0})

    def test_anytime_max_hp_potion_drunk_out_of_combat(self):
        max_hp_pots = [
            p for p in self.meta.potions.values()
            if p.get("usage") == "AnyTime" and "max hp" in (p.get("desc_en") or "").lower()
        ]
        if max_hp_pots:
            prof = profile_potion(max_hp_pots[0]["id"], self.meta)
            self.assertTrue(should_drink_out_of_combat(prof, hp=80, max_hp=80, slots_full=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
