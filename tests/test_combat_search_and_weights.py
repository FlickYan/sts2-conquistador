#!/usr/bin/env python3
"""Unit tests for NeuralGuidedCombatSearch (strict No-SL ISMC + relics/buffs) & .sts2w binary export."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_weights_for_mod import write_sts2w
from sts2_ai.combat_search import NeuralGuidedCombatSearch, choose_combat_card_select
from sts2_ai.metadata import GameMetadata


class TestCombatSearchAndWeights(unittest.TestCase):
    def setUp(self) -> None:
        self.meta = GameMetadata()
        self.search = NeuralGuidedCombatSearch(self.meta, combat_model=None, beam_width=16, max_depth=5)

    def test_orichalcum_avoids_wasteful_5_block_defend(self) -> None:
        """With Orichalcum (+6 block if ending at 0 block) and incoming 6 dmg, Strike beats Defend(5)."""
        state = {
            "decision": "combat_play",
            "energy": 1,
            "context": {"act": 1, "floor": 3, "room_type": "Monster"},
            "player": {
                "hp": 50,
                "max_hp": 80,
                "block": 0,
                "relics": [{"id": "RELIC.ORICHALCUM", "counter": None}],
                "potions": [],
            },
            "player_powers": [],
            "hand": [
                {
                    "index": 0,
                    "id": "CARD.DEFEND_IRONCLAD",
                    "type": "Skill",
                    "target_type": "Self",
                    "cost": 1,
                    "can_play": True,
                    "stats": {"block": 5},
                },
                {
                    "index": 1,
                    "id": "CARD.STRIKE_IRONCLAD",
                    "type": "Attack",
                    "target_type": "AnyEnemy",
                    "cost": 1,
                    "can_play": True,
                    "stats": {"damage": 6},
                    "damage_by_target": [{"target_index": 0, "total_damage": 6}],
                },
            ],
            "enemies": [
                {
                    "index": 0,
                    "id": "MONSTER.JAW_WORM",
                    "hp": 20,
                    "max_hp": 40,
                    "block": 0,
                    "intents": [{"type": "Attack", "damage": 6, "hits": 1}],
                    "powers": [],
                }
            ],
            "draw_pile": [],
            "discard_pile": [],
        }
        act, args = self.search.choose_action(state)
        self.assertEqual(act, "play_card")
        self.assertEqual(args["card_index"], 1)  # Strike, letting Orichalcum block all 6!

    def test_pen_nib_doubles_heavy_attack_for_lethal(self) -> None:
        """With Pen Nib counter=9, playing 12-dmg attack first deals 24 lethal damage."""
        state = {
            "decision": "combat_play",
            "energy": 2,
            "context": {"act": 1, "floor": 6, "room_type": "Elite"},
            "player": {
                "hp": 30,
                "max_hp": 80,
                "block": 0,
                "relics": [{"id": "RELIC.PEN_NIB", "counter": 9}],
                "potions": [],
            },
            "player_powers": [],
            "hand": [
                {
                    "index": 0,
                    "id": "CARD.STRIKE_IRONCLAD",
                    "type": "Attack",
                    "target_type": "AnyEnemy",
                    "cost": 1,
                    "can_play": True,
                    "stats": {"damage": 6},
                    "damage_by_target": [{"target_index": 0, "total_damage": 6}],
                },
                {
                    "index": 1,
                    "id": "CARD.CARNAGE",
                    "type": "Attack",
                    "target_type": "AnyEnemy",
                    "cost": 2,
                    "can_play": True,
                    "stats": {"damage": 14},
                    "damage_by_target": [{"target_index": 0, "total_damage": 14}],
                },
            ],
            "enemies": [
                {
                    "index": 0,
                    "id": "MONSTER.NOB",
                    "hp": 26,
                    "max_hp": 80,
                    "block": 0,
                    "intents": [{"type": "Attack", "damage": 24, "hits": 1}],
                    "powers": [],
                }
            ],
            "draw_pile": [],
            "discard_pile": [],
        }
        act, args = self.search.choose_action(state)
        self.assertEqual(act, "play_card")
        self.assertEqual(args["card_index"], 1)  # Carnage (14*2=28 >= 26 lethal!)

    def test_combat_card_select_exhausts_curse_first(self) -> None:
        st = {
            "prompt": "Choose a card to Exhaust",
            "min_select": 1,
            "cards": [
                {"index": 0, "id": "CARD.DEMON_FORM"},
                {"index": 1, "id": "CARD.ASCENDERS_BANE"},
                {"index": 2, "id": "CARD.STRIKE_IRONCLAD"},
            ],
        }
        act, args = choose_combat_card_select(st, self.meta)
        self.assertEqual(act, "select_cards")
        self.assertEqual(args["indices"], "1")

    def test_sts2w_binary_header_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "test.sts2w"
            raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            write_sts2w(out, 28, 42, 128, 4, 2, {"w": ((2, 2), raw)})
            blob = out.read_bytes()
            self.assertEqual(blob[:4], b"S2VN")
            ver, cdim, gdim, dmod, nh, nl, nt = struct.unpack("<7i", blob[4:32])
            self.assertEqual((ver, cdim, gdim, dmod, nh, nl, nt), (1, 28, 42, 128, 4, 2, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
