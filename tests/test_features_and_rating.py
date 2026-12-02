#!/usr/bin/env python3
"""Unit tests for version-adaptive feature encoding and dynamic rating slang formatting."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.features import CARD_FEAT_DIM, GLOBAL_FEAT_DIM, encode_card, encode_macro_observation
from sts2_ai.metadata import GameMetadata
from sts2_ai.rating import DynamicDeckEvaluator, SlangFormatter


class TestFeaturesAndRating(unittest.TestCase):
    def setUp(self):
        self.meta = GameMetadata()
        self.fmt = SlangFormatter()
        self.ev = DynamicDeckEvaluator(self.meta, self.fmt)

    def test_metadata_and_feature_dimensions(self):
        self.assertGreater(len(self.meta.cards), 500)
        v = encode_card({"id": "CARD.STRIKE_IRONCLAD", "upgraded": False, "cost": 1}, self.meta)
        self.assertEqual(len(v), CARD_FEAT_DIM)

        dummy_state = {
            "ascension": 10,
            "game_mode": "standard",
            "context": {"act": 1, "floor": 3},
            "player": {
                "hp": 64,
                "max_hp": 80,
                "block": 0,
                "gold": 99,
                "max_potions": 2,
                "relics": [{"id": "RELIC.BURNING_BLOOD"}],
                "potions": [],
                "deck": [{"id": "CARD.STRIKE_IRONCLAD", "upgraded": False}],
            },
            "players": [{}],
        }
        obs = encode_macro_observation(dummy_state, self.meta)
        self.assertEqual(len(obs), GLOBAL_FEAT_DIM + CARD_FEAT_DIM * 2)

    def test_slang_rating_tiers(self):
        self.assertEqual(self.fmt.classify(0.06)["slang"], "神中神")
        self.assertEqual(self.fmt.classify(0.03)["grade"], "S")
        self.assertEqual(self.fmt.classify(0.01)["grade"], "A")
        self.assertEqual(self.fmt.classify(0.0)["grade"], "B")
        self.assertEqual(self.fmt.classify(-0.015)["slang"], "路边")
        self.assertEqual(self.fmt.classify(-0.04)["slang"], "基米")

    def test_curse_has_negative_delta_wr(self):
        base_deck = [{"id": "CARD.STRIKE_IRONCLAD", "upgraded": False}] * 5 + [
            {"id": "CARD.DEFEND_IRONCLAD", "upgraded": False}
        ] * 4
        base = self.ev.evaluate(base_deck, [], [], 64, 80, 99, 1, 3, 10)
        with_curse = self.ev.evaluate(
            base_deck + [{"id": "CARD.ASCENDERS_BANE", "upgraded": False}],
            [], [], 64, 80, 99, 1, 3, 10,
        )
        self.assertLess(with_curse.expected_wr, base.expected_wr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
