#!/usr/bin/env python3
"""Exhaustive local verification for v4 Unified End-to-End Entity Transformer Observation & Action Pipeline."""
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
from sts2_ai.entity_obs import (
    ACTION_NUM_DIM,
    CARD_NUM_DIM,
    ENEMY_NUM_DIM,
    GLOBAL_NUM_DIM,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_ENEMIES,
    MAX_PLAYER_POWERS,
    MAX_POTIONS,
    MAX_RELICS,
    POTION_NUM_DIM,
    RELIC_NUM_DIM,
    encode_v4_obs,
    match_expert_candidate,
    maybe_auto_step_trivial_reward,
)
from sts2_ai.entity_vocab import UNK_ID, EntityVocab


class TestV4UnifiedPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.meta = GameMetadata()
        self.vocab = EntityVocab.from_metadata(self.meta)

    def test_zero_entity_blindness_on_ironclad_and_monsters(self) -> None:
        ic_pack = json.loads((REPO_ROOT / "data/characters/ironclad.json").read_text(encoding="utf-8"))
        ids = [self.vocab.card_id(c["id"]) for c in ic_pack["character_cards"]]
        self.assertEqual(len(ids), len(set(ids)), "All Ironclad cards must have distinct vocab IDs!")
        self.assertNotIn(UNK_ID, ids)

        # Previously colliding pairs are now 100% distinct
        self.assertNotEqual(self.vocab.card_id("CARD.DARK_EMBRACE"), self.vocab.card_id("CARD.HELLRAISER"))
        self.assertNotEqual(self.vocab.card_id("CARD.FEEL_NO_PAIN"), self.vocab.card_id("CARD.JUGGLING"))
        self.assertNotEqual(self.vocab.card_id("CARD.HEADBUTT"), self.vocab.card_id("CARD.POMMEL_STRIKE"))
        self.assertNotEqual(self.vocab.card_id("CARD.INFLAME"), self.vocab.card_id("CARD.RUPTURE"))

        # Unknown future patch card gracefully maps to UNK_ID (1)
        self.assertEqual(self.vocab.card_id("CARD.FUTURE_V0120_NEW_CARD"), UNK_ID)

        # Monsters, relics, powers, potions all have rich distinct vocabularies
        self.assertGreater(len(self.vocab.monsters), 90)
        self.assertGreater(len(self.vocab.relics), 280)
        self.assertGreater(len(self.vocab.powers), 280)
        self.assertGreater(len(self.vocab.potions), 60)

    def test_live_full_run_all_decision_types_zero_errors(self) -> None:
        """Play 3 full Ironclad A0 strict No-SL runs strictly through v4 candidate actions."""
        expert = HeuristicNoSlAgent(self.meta)
        seen_decisions: set[str] = set()
        total_steps = 0
        total_errors = 0

        with Sts2HeadlessEnv(quiet=True, lang="en") as env:
            for i in range(3):
                state = env.start_run("Ironclad", 0, f"v4_verify_a0_{i + 1:03d}")
                steps = 0
                while state.get("decision") != "game_over" and steps < 1200:
                    if state.get("type") == "error":
                        total_errors += 1
                        state = env.step("proceed")
                        steps += 1
                        continue

                    auto = maybe_auto_step_trivial_reward(state, self.meta)
                    if auto is not None:
                        state = env.step(*auto)
                        steps += 1
                        continue

                    obs = encode_v4_obs(state, self.meta, self.vocab)
                    seen_decisions.add(obs["decision"])

                    # Strict shape invariants
                    self.assertEqual(len(obs["g_num"]), GLOBAL_NUM_DIM)
                    self.assertEqual(len(obs["card_ids"]), MAX_CARDS)
                    self.assertEqual(len(obs["card_feats"][0]), CARD_NUM_DIM)
                    self.assertEqual(len(obs["enemy_ids"]), MAX_ENEMIES)
                    self.assertEqual(len(obs["enemy_feats"][0]), ENEMY_NUM_DIM)
                    self.assertEqual(len(obs["player_pw_ids"]), MAX_PLAYER_POWERS)
                    self.assertEqual(len(obs["relic_ids"]), MAX_RELICS)
                    self.assertEqual(len(obs["relic_feats"][0]), RELIC_NUM_DIM)
                    self.assertEqual(len(obs["potion_ids"]), MAX_POTIONS)
                    self.assertEqual(len(obs["potion_feats"][0]), POTION_NUM_DIM)
                    self.assertEqual(len(obs["act_mask"]), MAX_ACTIONS)
                    self.assertEqual(len(obs["act_feats"][0]), ACTION_NUM_DIM)
                    self.assertTrue(any(obs["act_mask"]), f"No legal actions on {obs['decision']}")

                    # Match expert action to v4 candidate slot & execute strictly via v4 payload!
                    ecmd, eargs = expert.act(state)
                    aid = match_expert_candidate(ecmd, eargs, obs["act_payloads"])
                    self.assertTrue(obs["act_mask"][aid])
                    cmd, args = obs["act_payloads"][aid]
                    state = env.step(cmd, args)
                    steps += 1
                    total_steps += 1

        self.assertEqual(total_errors, 0, "Expected zero protocol errors across all v4 candidate actions!")
        self.assertGreater(total_steps, 100)
        for req in ("combat_play", "card_reward", "map_select"):
            self.assertIn(req, seen_decisions, f"Expected to see {req}, saw {seen_decisions}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
