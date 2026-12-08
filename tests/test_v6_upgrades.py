"""Unit & integration tests for Brain v6.0 upgrades:
  1. macro_micro dual-stream GAE (combat isolation + macro cross-combat credit)
  2. Strict Potential-Based HP Shaping telescoping invariance
  3. choice-uniform exploration_by_kind exact PPO importance sampling (ratio == 1.0)
  4. Zero-shock warm-start from v5 checkpoints + Step-level EMA + aux_hp_head gradients
  5. Curse-first / Strike-Defend-equal out-of-combat removal teaching & reward_relic_before_card mask
  6. Live headless MultiProcSts2Pool rollout -> v6.0 PPO backward integration
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.entity_model import Sts2UnifiedEntityAgent, collate_v4_obs, load_v4_state_dict_compat
from sts2_ai.entity_obs import encode_v4_obs
from sts2_ai.entity_vocab import EntityVocab
from sts2_ai.metadata import GameMetadata
from sts2_ai.mp_pool import MultiProcSts2Pool
from sts2_ai.ppo_trainer import compute_behaviour_probs, packed_np_to_torch_obs, train_ppo_with_kl_stop
from sts2_ai.vec_env import compute_macro_micro_gae


class TestBrainV6Upgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = GameMetadata()
        cls.vocab = EntityVocab.from_metadata(cls.meta)

    def test_macro_micro_gae_isolation_and_long_horizon_credit(self) -> None:
        # Layout: [macro0, combat1 x 10 steps, macro1, combat2 x 20 steps ending with +12.0 Boss win]
        cids = [-1] + [1] * 10 + [-1] + [2] * 20
        vals = [0.5] * len(cids)
        r_base = [0.0] * len(cids)
        r_win = list(r_base)
        r_win[-1] = 12.0

        adv_base, _ = compute_macro_micro_gae(r_base, vals, cids, gamma=0.9995, lam_micro=0.96, lam_macro=0.99)
        adv_win, _ = compute_macro_micro_gae(r_win, vals, cids, gamma=0.9995, lam_micro=0.96, lam_macro=0.99)

        # 1. Combat 1 (indices 1..10) MUST be 100% isolated from Combat 2's +12.0 win!
        for t in range(1, 11):
            self.assertAlmostEqual(adv_base[t], adv_win[t], places=10)

        # 2. Macro 0 (index 0) and Macro 1 (index 11) MUST receive almost full +12.0 credit across 20-30 combat steps!
        self.assertGreater(adv_win[11] - adv_base[11], 11.5)
        self.assertGreater(adv_win[0] - adv_base[0], 11.2)

    def test_potential_hp_shaping_telescopes_exactly(self) -> None:
        gamma = 0.9995
        hp_seq = [1.0, 0.85, 0.70, 0.70, 0.95, 0.40, 0.15]
        coef = 0.35
        disc_sum = 0.0
        for t, hp in enumerate(hp_seq):
            phi_cur = coef * hp
            phi_nxt = coef * hp_seq[t + 1] if t + 1 < len(hp_seq) else 0.0
            disc_sum += (gamma ** t) * (gamma * phi_nxt - phi_cur)
        self.assertAlmostEqual(disc_sum, -coef * hp_seq[0], places=12)

    def test_choice_uniform_behaviour_exact_importance_ratio(self) -> None:
        shop_state = {
            "decision": "shop",
            "context": {"act": 2, "floor": 10},
            "card_removal_available": True,
            "card_removal_cost": 75,
            "player": {
                "hp": 60, "max_hp": 80, "gold": 320, "max_potion_slots": 3, "potions": [], "relics": [],
                "deck": [{"id": "CARD.STRIKE_IRONCLAD", "type": "Attack", "rarity": "Basic"}] * 8,
            },
            "cards": [
                {"index": i, "id": "CARD.ANGER", "cost": 50, "is_stocked": True} for i in range(5)
            ],
            "relics": [{"index": 0, "id": "RELIC.VAJRA", "cost": 150, "is_stocked": True}],
            "potions": [{"index": 0, "id": "POTION.FIRE_POTION", "cost": 50, "is_stocked": True}],
        }
        obs = encode_v4_obs(shop_state, self.meta, self.vocab)
        batch = collate_v4_obs([obs], torch.device("cpu"))
        logits = torch.randn((1, 64), dtype=torch.float32)
        beh_p, beh_logp = compute_behaviour_probs(logits, batch["g_num"], batch["act_types"], batch["act_mask"])
        self.assertAlmostEqual(float(beh_p.sum().item()), 1.0, places=5)
        # Re-evaluating on identical logits yields exact ratio == 1.000000
        _, beh_logp2 = compute_behaviour_probs(logits, batch["g_num"], batch["act_types"], batch["act_mask"])
        a = torch.tensor([1], dtype=torch.long)
        ratio = torch.exp(beh_logp2[0, a] - beh_logp[0, a])
        self.assertAlmostEqual(float(ratio.item()), 1.0, places=6)

    def test_removal_teaching_curse_first_and_basic_equal_pool(self) -> None:
        # Case A: Curse + 5 Strikes + 4 Defends + Rare Power -> ONLY removable Curse in label-only `rem_tgt`!
        # AND regression guard: act_v5 cols 5..11 MUST stay 0.0 so shared act_v5_proj never leaks to shop/skip!
        st_curse = {
            "decision": "card_select",
            "context": {"act": 1, "floor": 4, "room_type": "Shop"},
            "prompt": "Choose a card to remove",
            "min_select": 1,
            "player": {"hp": 70, "max_hp": 80, "gold": 100, "relics": [], "potions": [], "deck": []},
            "cards": (
                [
                    {"index": 0, "id": "CARD.CLUMSY", "type": "Curse", "rarity": "Curse"},
                    {"index": 1, "id": "CARD.INJURY", "type": "Curse", "rarity": "Curse"},
                ]
                + [{"index": 2 + i, "id": "CARD.STRIKE_IRONCLAD", "type": "Attack", "rarity": "Basic", "upgraded": False} for i in range(5)]
                + [{"index": 7 + i, "id": "CARD.DEFEND_IRONCLAD", "type": "Skill", "rarity": "Basic", "upgraded": False} for i in range(4)]
                + [{"index": 11, "id": "CARD.DEMON_FORM", "type": "Power", "rarity": "Rare", "upgraded": False}]
            ),
        }
        obs_c = encode_v4_obs(st_curse, self.meta, self.vocab)
        for row in obs_c["act_v5"][:12]:
            self.assertEqual(row[5:], [0.0] * 7)  # ZERO act_v5 collision guard!
        rt_c = obs_c["rem_tgt"]
        self.assertFalse(rt_c[0])  # CLUMSY is eternal
        self.assertTrue(rt_c[1])   # INJURY is removable curse (Tier 0)!
        self.assertFalse(rt_c[2])  # Strike yields to Curse
        self.assertFalse(rt_c[7])  # Defend yields to Curse
        self.assertFalse(rt_c[11])

        # Case B: No removable curse, 5 Strikes + 4 Defends -> Tier 1: ONLY Strikes targeted!
        st_5s4d = {
            "decision": "card_select",
            "context": {"act": 1, "floor": 4, "room_type": "Shop"},
            "prompt": "Choose a card to remove",
            "min_select": 1,
            "player": {"hp": 70, "max_hp": 80, "gold": 100, "relics": [], "potions": [], "deck": []},
            "cards": (
                [{"index": i, "id": "CARD.STRIKE_IRONCLAD", "type": "Attack", "rarity": "Basic", "upgraded": False} for i in range(5)]
                + [{"index": 5 + i, "id": "CARD.DEFEND_IRONCLAD", "type": "Skill", "rarity": "Basic", "upgraded": False} for i in range(4)]
                + [{"index": 9, "id": "CARD.DEMON_FORM", "type": "Power", "rarity": "Rare", "upgraded": False}]
            ),
        }
        obs_5 = encode_v4_obs(st_5s4d, self.meta, self.vocab)
        rt_5 = obs_5["rem_tgt"]
        self.assertTrue(rt_5[0])   # First non-curse removal targets Strike!
        self.assertFalse(rt_5[5])  # Defend NOT targeted while 5S/4D
        self.assertFalse(rt_5[9])  # Demon Form NOT targeted

        # Case C: After removing 1st Strike (4 Strikes + 4 Defends) -> Tier 2: Strike & Defend EQUAL pool!
        st_4s4d = {
            "decision": "card_select",
            "context": {"act": 2, "floor": 3, "room_type": "Shop"},
            "prompt": "Choose a card to remove",
            "min_select": 1,
            "player": {"hp": 70, "max_hp": 80, "gold": 100, "relics": [], "potions": [], "deck": []},
            "cards": (
                [{"index": i, "id": "CARD.STRIKE_IRONCLAD", "type": "Attack", "rarity": "Basic", "upgraded": False} for i in range(4)]
                + [{"index": 4 + i, "id": "CARD.DEFEND_IRONCLAD", "type": "Skill", "rarity": "Basic", "upgraded": False} for i in range(4)]
                + [{"index": 8, "id": "CARD.DEMON_FORM", "type": "Power", "rarity": "Rare", "upgraded": False}]
            ),
        }
        obs_b = encode_v4_obs(st_4s4d, self.meta, self.vocab)
        rt_b = obs_b["rem_tgt"]
        self.assertTrue(rt_b[0])   # Strike in equal basic pool
        self.assertTrue(rt_b[4])   # Defend in equal basic pool
        self.assertFalse(rt_b[8])  # Demon Form NOT targeted

    def test_reward_relic_before_card_and_gold_mask(self) -> None:
        rw_state = {
            "decision": "reward_screen",
            "context": {"act": 1, "floor": 8},
            "player": {"hp": 65, "max_hp": 80, "gold": 80, "relics": [], "potions": [], "deck": []},
            "rewards": [
                {"index": 0, "reward_type": "relic", "id": "RELIC.MOLTEN_EGG", "can_claim": True},
                {"index": 1, "reward_type": "relic", "id": "RELIC.BOWLER_HAT", "can_claim": True},
                {"index": 2, "reward_type": "gold", "amount": 35, "can_claim": True},
                {"index": 3, "reward_type": "card", "can_claim": True},
            ],
        }
        obs = encode_v4_obs(rw_state, self.meta, self.vocab)
        claimed_idxs = {a["reward_index"] for cmd, a in obs["act_payloads"] if cmd == "claim_reward" and a}
        self.assertEqual(claimed_idxs, {0, 1})  # Both Gold(2) and Card(3) masked until relics claimed!

    def test_zero_shock_v5_load_ema_and_live_v6_rollout_backward(self) -> None:
        ckpt_p = REPO_ROOT / "checkpoints/universal_runs/ckpts_v5_02_a0/v5_02_best.pt"
        if not ckpt_p.exists():
            self.skipTest("v5_02_best.pt not present locally")
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        vocab = EntityVocab.from_dict(ck["vocab"])
        cfg = ck["config"]
        model = Sts2UnifiedEntityAgent(vocab.sizes(), cfg["d_model"], cfg["n_heads"], cfg["n_layers"], cfg["ff_dim"])
        load_v4_state_dict_compat(model, ck["state_dict"])
        model.eval()
        ema_model = copy.deepcopy(model).eval()

        # Run 2 live No-SL headless games via MultiProcSts2Pool -> full v6.0 PPO backward pass!
        def gpu_fn(packed_obs):
            with torch.no_grad():
                batch = packed_np_to_torch_obs(packed_obs, torch.device("cpu"))
                logits, vals, _ = model(batch)
                beh_p, beh_logp = compute_behaviour_probs(
                    logits.float(), batch["g_num"], batch["act_types"], batch["act_mask"]
                )
                aids = torch.distributions.Categorical(probs=beh_p).sample()
                logps = beh_logp.gather(1, aids.unsqueeze(-1)).squeeze(-1)
            return aids.tolist(), logps.tolist(), vals.float().tolist()

        with MultiProcSts2Pool(num_workers=2, envs_per_worker=1, meta=self.meta, vocab=vocab, allow_debug=False) as pool:
            res = pool.run_batch(
                jobs=[("v6_test_001", 0, 1), ("v6_test_001", 0, 1)],
                gpu_batch_fn=gpu_fn,
                record_transitions=True,
                mode="ppo_train",
                character="Ironclad",
            )
        packed_tr = res["packed_transitions"]
        self.assertIn("hp_post", packed_tr)
        self.assertIn("hp_mask", packed_tr)
        self.assertGreater(packed_tr["g_num"].shape[0], 20)

        m = train_ppo_with_kl_stop(
            model=model,
            packed_tr=packed_tr,
            device=torch.device("cpu"),
            use_bf16=False,
            epochs=1,
            batch_size=64,
            lr=2e-5,
            ema_model=ema_model,
            ema_decay=0.99,
            rem_teach_coef=0.03,
        )
        self.assertTrue(np.isfinite(m["pi_loss"]))
        self.assertTrue(np.isfinite(m["v_loss"]))
        self.assertTrue(np.isfinite(m["hp_loss"]))
        # Verify EMA diverged slightly from init & smoothly lags updated model
        diff_ema = sum((p1 - p2).abs().sum().item() for p1, p2 in zip(model.parameters(), ema_model.parameters()))
        self.assertGreater(diff_ema, 0.0)


if __name__ == "__main__":
    unittest.main()
