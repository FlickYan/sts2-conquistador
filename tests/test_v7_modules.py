"""Comprehensive standalone verification suite for Brain v7 independent modules:
  1. Sts2UnifiedEntityAgentV7 (~8.5M params, d=256, 6L, shapes, drop-in compat, edge cases)
  2. Mathematical Proof of Physical Gradient Isolation (combat <-> macro ZERO cross-leakage)
  3. Decoupled Macro/Combat GAE & Combat-Terminal Bootstrap + Stage-1 Combat Arena GAE
  4. Zero-Shock v6 -> v7 Policy + Dual-Value Distillation Convergence + Checkpoint Roundtrip
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from sts2_ai.entity_model import Sts2UnifiedEntityAgent
from sts2_ai.entity_model_v7 import (
    Sts2UnifiedEntityAgentV7,
    V7ForwardOut,
    load_v7_checkpoint,
    save_v7_checkpoint,
)
from sts2_ai.entity_obs import (
    ACT_V5_DIM,
    ACTION_NUM_DIM,
    CARD_NUM_DIM,
    ENEMY_NUM_DIM,
    G_V5_DIM,
    GLOBAL_NUM_DIM,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_ENEMIES,
    MAX_ENEMY_POWERS,
    MAX_PLAYER_POWERS,
    MAX_POTIONS,
    MAX_RELICS,
    POTION_NUM_DIM,
    RELIC_NUM_DIM,
)
from sts2_ai.entity_vocab import ACTION_TYPES, ENTITY_KINDS, EntityVocab
from sts2_ai.metadata import GameMetadata
from sts2_ai.v7_combat_arena import CombatSnapshotBank, classify_combat_bucket
from sts2_ai.v7_combat_search import run_v7_combat_beam_search
from sts2_ai.v7_distill import compute_v6_to_v7_distill_loss, masked_kl_divergence
from sts2_ai.v7_gae import compute_combat_arena_gae, compute_decoupled_gae


def _mock_vocab_sizes() -> dict[str, int]:
    return {
        "cards": 600,
        "monsters": 160,
        "relics": 320,
        "powers": 300,
        "potions": 90,
        "events": 120,
    }


def _mock_vocab() -> EntityVocab:
    vs = _mock_vocab_sizes()
    return EntityVocab({
        k: {f"{k}_{i}": i for i in range(n)}
        for k, n in vs.items()
    })


def _make_synthetic_batch(
    bsz: int,
    combat_flags: list[bool],
    seed: int = 42,
    single_action_rows: set[int] | None = None,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    vs = _mock_vocab_sizes()
    g_num = torch.randn((bsz, GLOBAL_NUM_DIM), generator=g) * 0.3
    for i, c in enumerate(combat_flags):
        g_num[i, 22] = 1.0 if c else 0.0

    act_mask = torch.zeros((bsz, MAX_ACTIONS), dtype=torch.bool)
    for i in range(bsz):
        k = 1 if (single_action_rows and i in single_action_rows) else (4 + (i % 5))
        act_mask[i, :k] = True

    card_zones = torch.zeros((bsz, MAX_CARDS), dtype=torch.long)
    card_zones[:, :12] = torch.randint(1, 5, (bsz, 12), generator=g)

    enemy_feats = torch.zeros((bsz, MAX_ENEMIES, ENEMY_NUM_DIM))
    enemy_feats[:, :2, 0] = 1.0
    enemy_feats[:, :2, 1:] = torch.randn((bsz, 2, ENEMY_NUM_DIM - 1), generator=g) * 0.2

    relic_feats = torch.zeros((bsz, MAX_RELICS, RELIC_NUM_DIM))
    relic_feats[:, :4, 0] = 1.0

    pot_feats = torch.zeros((bsz, MAX_POTIONS, POTION_NUM_DIM))
    pot_feats[:, :2, 0] = 1.0

    return {
        "g_num": g_num,
        "g_v5": torch.randn((bsz, G_V5_DIM), generator=g) * 0.2,
        "char_id": torch.ones((bsz,), dtype=torch.long),
        "card_ids": torch.randint(0, vs["cards"], (bsz, MAX_CARDS), generator=g),
        "card_zones": card_zones,
        "card_feats": torch.randn((bsz, MAX_CARDS, CARD_NUM_DIM), generator=g) * 0.2,
        "enemy_ids": torch.randint(0, vs["monsters"], (bsz, MAX_ENEMIES), generator=g),
        "enemy_feats": enemy_feats,
        "enemy_pw_ids": torch.randint(0, vs["powers"], (bsz, MAX_ENEMIES, MAX_ENEMY_POWERS), generator=g),
        "enemy_pw_amts": torch.randn((bsz, MAX_ENEMIES, MAX_ENEMY_POWERS), generator=g) * 0.2,
        "player_pw_ids": torch.randint(0, vs["powers"], (bsz, MAX_PLAYER_POWERS), generator=g),
        "player_pw_amts": torch.randn((bsz, MAX_PLAYER_POWERS), generator=g) * 0.2,
        "relic_ids": torch.randint(0, vs["relics"], (bsz, MAX_RELICS), generator=g),
        "relic_feats": relic_feats,
        "potion_ids": torch.randint(0, vs["potions"], (bsz, MAX_POTIONS), generator=g),
        "potion_feats": pot_feats,
        "act_types": torch.randint(1, len(ACTION_TYPES), (bsz, MAX_ACTIONS), generator=g),
        "act_ent_kinds": torch.randint(0, len(ENTITY_KINDS), (bsz, MAX_ACTIONS), generator=g),
        "act_ent_ids": torch.randint(0, 80, (bsz, MAX_ACTIONS), generator=g),
        "act_tgt_ids": torch.randint(0, 80, (bsz, MAX_ACTIONS), generator=g),
        "act_feats": torch.randn((bsz, MAX_ACTIONS, ACTION_NUM_DIM), generator=g) * 0.2,
        "act_v5": torch.randn((bsz, MAX_ACTIONS, ACT_V5_DIM), generator=g) * 0.2,
        "act_mask": act_mask,
    }


def test_v7_architecture_shapes_and_scale() -> None:
    torch.manual_seed(0)
    model = Sts2UnifiedEntityAgentV7(_mock_vocab_sizes())
    model.eval()
    n_params = model.param_count()
    # Default d=256, 6 layers + decoupled combat/macro heads should be ~7.5M-10.5M params
    assert 6_500_000 <= n_params <= 11_500_000, f"Unexpected v7 param count: {n_params:,}"

    flags = [True, False, True, False, True, False]
    batch = _make_synthetic_batch(6, flags, single_action_rows={1, 4})

    out: V7ForwardOut = model(batch, return_v7=True)
    logits_compat, val_compat, aux_compat = model(batch)

    assert out.logits.shape == (6, MAX_ACTIONS)
    assert out.v_macro.shape == (6,)
    assert out.w_combat.shape == (6,)
    assert out.value.shape == (6,)
    assert out.aux_logits.shape == (6, 5)
    assert out.hp_logit.shape == (6,)

    assert torch.allclose(out.logits, logits_compat)
    assert torch.allclose(out.value, val_compat)
    assert torch.allclose(out.aux_logits, aux_compat)

    # Verify masked entries are strictly -1e9 and valid entries are finite
    assert torch.isfinite(out.logits[batch["act_mask"]]).all()
    assert (out.logits[~batch["act_mask"]] <= -1e8).all()
    assert torch.isfinite(out.value).all()
    print(f"[PASS] test_v7_architecture_shapes_and_scale | params={n_params:,}")


def test_v7_strict_gradient_isolation() -> None:
    """Prove combat losses NEVER touch macro heads and macro losses NEVER touch combat heads."""
    torch.manual_seed(1)
    model = Sts2UnifiedEntityAgentV7(_mock_vocab_sizes(), d_model=128, n_heads=4, n_layers=2, ff_dim=256)
    model.train()

    flags = [True, False, True, False]
    batch = _make_synthetic_batch(4, flags)

    # 1. Macro-only loss backward -> combat_actor & combat_critic MUST have ZERO gradients
    model.zero_grad(set_to_none=True)
    out = model(batch, return_v7=True)
    is_macro = ~out.in_combat
    macro_loss = (
        out.logits[is_macro][batch["act_mask"][is_macro]].pow(2).mean()
        + out.v_macro[is_macro].pow(2).mean()
        + out.aux_logits[is_macro].pow(2).mean()
    )
    macro_loss.backward()

    for name, p in model.combat_actor.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Leak into combat_actor.{name}!"
    for name, p in model.combat_critic.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Leak into combat_critic.{name}!"
    macro_grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.macro_actor.parameters() if p.grad is not None)
    assert macro_grad_norm > 0.0, "macro_actor received zero gradient!"

    # 2. Combat-only loss backward -> macro_actor & macro_critic MUST have ZERO gradients
    model.zero_grad(set_to_none=True)
    out = model(batch, return_v7=True)
    in_c = out.in_combat
    combat_loss = (
        out.logits[in_c][batch["act_mask"][in_c]].pow(2).mean()
        + out.w_combat[in_c].pow(2).mean()
        + out.hp_logit[in_c].pow(2).mean()
    )
    combat_loss.backward()

    for name, p in model.macro_actor.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Leak into macro_actor.{name}!"
    for name, p in model.macro_critic.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Leak into macro_critic.{name}!"
    combat_grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.combat_actor.parameters() if p.grad is not None)
    assert combat_grad_norm > 0.0, "combat_actor received zero gradient!"
    print("[PASS] test_v7_strict_gradient_isolation | ZERO cross-head leakage verified")


def test_decoupled_gae_math_and_credit_assignment() -> None:
    """Verify Combat-Terminal V_macro bootstrapping, Macro-Only GAE SNR, and Combat Arena GAE."""
    # Trajectory: Macro(0) -> Combat1(1,2,3) -> Macro(4) -> Combat2(5,6 -> Victory!)
    in_combat =     [False, True,  True,  True,  False, True,  True]
    macro_rewards = [0.0,   0.0,   0.0,   0.5,   0.0,   0.0,   10.0]
    combat_rewards = [0.0,  0.0,   0.0,   0.0,   0.0,   0.0,   10.0]
    dones =         [False, False, False, False, False, False, True]
    v_macro =       [2.0,   0.0,   0.0,   0.0,   4.0,   0.0,   0.0]
    w_combat =      [0.0,   1.0,   1.5,   2.0,   0.0,   5.0,   7.0]

    res = compute_decoupled_gae(
        in_combat=in_combat,
        macro_rewards=macro_rewards,
        combat_rewards=combat_rewards,
        dones=dones,
        v_macro=v_macro,
        w_combat=w_combat,
        gamma_macro=0.995,
        lam_macro=0.97,
        gamma_combat=0.99,
        lam_combat=0.95,
    )
    assert res.macro_indices == [0, 4]
    assert res.combat_segments == [(1, 3), (5, 6)]

    # Combat 1 exit (step 3) MUST bootstrap directly from V_macro(step 4) = 4.0!
    expected_adv_3 = 0.0 + 0.99 * 4.0 - 2.0
    assert abs(res.advantages[3] - expected_adv_3) < 1e-6, f"Got {res.advantages[3]} vs {expected_adv_3}"
    assert abs(res.returns[3] - (0.99 * 4.0)) < 1e-6

    # Combat 2 exit (step 6, done=True victory) MUST bootstrap to 0.0 and receive full terminal reward 10.0
    expected_adv_6 = 10.0 - 7.0
    assert abs(res.advantages[6] - expected_adv_6) < 1e-6

    # Macro step 4 aggregates macro_rewards[4..6] = 10.0 -> adv = 10.0 - 4.0 = 6.0
    assert abs(res.advantages[4] - 6.0) < 1e-6
    # Macro step 0 aggregates macro_rewards[0..3] = 0.5 -> only 1 macro step away from step 4 (NOT 4 steps!)
    expected_delta_0 = 0.5 + 0.995 * 4.0 - 2.0
    expected_adv_0 = expected_delta_0 + 0.995 * 0.97 * 6.0
    assert abs(res.advantages[0] - expected_adv_0) < 1e-6

    # Defeat inside Combat Arena: bootstrap MUST be 0.0 on loss, post_combat_v_macro on win
    adv_win, ret_win = compute_combat_arena_gae([0.0, 0.0], [1.0, 2.0], won_combat=True, post_combat_v_macro=6.0)
    adv_loss, ret_loss = compute_combat_arena_gae([0.0, -1.0], [1.0, 2.0], won_combat=False, post_combat_v_macro=6.0)
    assert abs(ret_win[1] - 0.99 * 6.0) < 1e-6
    assert abs(ret_loss[1] - (-1.0)) < 1e-6
    assert adv_win[0] > adv_loss[0]
    print("[PASS] test_decoupled_gae_math_and_credit_assignment | bootstrap & macro SNR verified")


def test_v6_to_v7_distillation_and_checkpoint_roundtrip() -> None:
    """Verify v6 (d=192,4L) -> v7 (d=256,6L) distillation converges cleanly & saves/loads identically."""
    torch.manual_seed(7)
    vs = _mock_vocab_sizes()
    teacher = Sts2UnifiedEntityAgent(vs, d_model=192, n_heads=6, n_layers=4, ff_dim=512)
    teacher.eval()
    student = Sts2UnifiedEntityAgentV7(vs, d_model=128, n_heads=4, n_layers=2, ff_dim=256, dropout=0.0)
    student.train()

    flags = [True, True, True, True, False, False, False, False]
    batch = _make_synthetic_batch(8, flags, seed=99, single_action_rows={2, 6})

    # Verify masked_kl_divergence produces finite 0.0 on identical logits even with 1-action rows
    with torch.no_grad():
        t_log, _, _ = teacher(batch)
        self_kl = masked_kl_divergence(t_log, t_log, batch["act_mask"])
        assert torch.isfinite(self_kl).all() and float(self_kl.max().item()) < 1e-5

    opt = torch.optim.AdamW(student.parameters(), lr=3e-3, weight_decay=1e-4)
    init_m = None
    final_m = None
    for step in range(40):
        opt.zero_grad()
        loss, m = compute_v6_to_v7_distill_loss(student, teacher, batch, temperature=1.0)
        if step == 0:
            init_m = m
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        final_m = m

    assert init_m is not None and final_m is not None
    assert final_m.kl_combat < init_m.kl_combat * 0.2, f"Combat KL failed to drop: {init_m.kl_combat} -> {final_m.kl_combat}"
    assert final_m.kl_macro < init_m.kl_macro * 0.2, f"Macro KL failed to drop: {init_m.kl_macro} -> {final_m.kl_macro}"
    assert final_m.top1_acc_combat >= 0.99 and final_m.top1_acc_macro >= 0.99

    # Checkpoint save & reload roundtrip parity
    student.eval()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v7_test.pt"
        save_v7_checkpoint(p, student, _mock_vocab(), extra={"stage": "distill_test"})
        reloaded, vocab_loaded, ckpt = load_v7_checkpoint(p, torch.device("cpu"))
        reloaded.eval()
        assert ckpt["config"]["arch"] == Sts2UnifiedEntityAgentV7.ARCH_TAG
        assert len(vocab_loaded.cards) == vs["cards"]
        with torch.no_grad():
            o1 = student(batch, return_v7=True)
            o2 = reloaded(batch, return_v7=True)
            assert torch.allclose(o1.logits, o2.logits, atol=1e-6)
            assert torch.allclose(o1.v_macro, o2.v_macro, atol=1e-6)
            assert torch.allclose(o1.w_combat, o2.w_combat, atol=1e-6)

    print(
        f"[PASS] test_v6_to_v7_distillation_and_checkpoint_roundtrip | "
        f"kl_c: {init_m.kl_combat:.3f}->{final_m.kl_combat:.4f}, "
        f"kl_m: {init_m.kl_macro:.3f}->{final_m.kl_macro:.4f}, "
        f"top1: c={final_m.top1_acc_combat:.0%}/m={final_m.top1_acc_macro:.0%}"
    )


def test_combat_snapshot_bank_stratification_and_archive() -> None:
    """Verify Stage-1 Combat Arena stratified bucketing, dedup, character filtering, and .tar.gz roundtrip."""
    import random

    assert classify_combat_bucket(act=3, room_type="Boss", ascension=0) == "act3_boss"
    assert classify_combat_bucket(act=3, room_type="Elite", ascension=0) == "act3_combat"
    assert classify_combat_bucket(act=2, room_type="Elite", ascension=10) == "a10_high_pressure"
    assert classify_combat_bucket(act=1, room_type="Elite", ascension=0) == "act1_elite_boss"

    bank = CombatSnapshotBank(max_per_bucket=4)
    assert bank.add('{"seed":"A1","act":1}', "IRONCLAD", 0, 1, 7, "Elite", "NOB")
    assert not bank.add('{"seed":"A1","act":1}', "IRONCLAD", 0, 1, 7, "Elite", "NOB")  # dedup
    assert bank.add('{"seed":"A3B","act":3}', "IRONCLAD", 0, 3, 49, "Boss", "QUEEN_BOSS", 0.72, 3.5)
    assert bank.add('{"seed":"A10","act":2}', "IRONCLAD", 10, 2, 24, "Elite", "BOOK", 0.65, 2.1)
    assert bank.add('{"seed":"SIL","act":3}', "SILENT", 0, 3, 49, "Boss", "TEST_SUBJECT_BOSS", 0.80, 4.0)

    assert bank.total_count() == 4
    rng = random.Random(123)
    picked_silent = bank.sample(rng, character="SILENT")
    assert picked_silent is not None and picked_silent[0].character == "SILENT"

    with tempfile.TemporaryDirectory() as td:
        arc = Path(td) / "arena_bank.tar.gz"
        saved_n = bank.save_archive(arc)
        assert saved_n == 4
        reloaded = CombatSnapshotBank.load_archive(arc)
        assert reloaded.total_count() == 4
        assert reloaded.bucket_counts() == bank.bucket_counts()
    print(f"[PASS] test_combat_snapshot_bank_stratification_and_archive | buckets={bank.bucket_counts()}")


def test_v7_combat_beam_search_lethal_and_nosl_invariance() -> None:
    """Verify exact Bash->Strike lethal discovery AND 100% invariance to draw_pile ordering (Strict No-SL)."""
    repo = Path(__file__).resolve().parents[1]
    meta = GameMetadata(repo / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)

    def _make_state(draw_pile: list[dict]) -> dict:
        return {
            "decision": "combat_play",
            "energy": 3,
            "context": {"act": 1, "floor": 5, "room_type": "Monster"},
            "player": {"hp": 50, "max_hp": 80, "block": 0, "gold": 99, "relics": [], "potions": [], "deck": []},
            "player_powers": [],
            "enemies": [
                {
                    "index": 0,
                    "id": "MONSTER.JAW_WORM",
                    "hp": 17,
                    "max_hp": 42,
                    "block": 0,
                    "intents": [{"type": "Attack", "damage": 12, "hits": 1, "total_damage": 12}],
                    "powers": [],
                }
            ],
            "hand": [
                {
                    "index": 0,
                    "id": "CARD.STRIKE_IRONCLAD",
                    "cost": 1,
                    "type": "Attack",
                    "rarity": "Basic",
                    "can_play": True,
                    "target_type": "AnyEnemy",
                    "stats": {"damage": 6},
                },
                {
                    "index": 1,
                    "id": "CARD.BASH",
                    "cost": 2,
                    "type": "Attack",
                    "rarity": "Basic",
                    "can_play": True,
                    "target_type": "AnyEnemy",
                    "stats": {"damage": 8, "vulnerable": 2},
                },
                {
                    "index": 2,
                    "id": "CARD.SHRUG_IT_OFF",
                    "cost": 1,
                    "type": "Skill",
                    "rarity": "Common",
                    "can_play": True,
                    "target_type": "Self",
                    "stats": {"block": 8, "cards": 1},
                },
            ],
            "draw_pile": draw_pile,
            "discard_pile": [],
            "exhaust_pile": [],
        }

    pile_a = [
        {"id": "CARD.STRIKE_IRONCLAD", "upgraded": False, "cost": 1, "type": "Attack"},
        {"id": "CARD.DEFEND_IRONCLAD", "upgraded": False, "cost": 1, "type": "Skill"},
        {"id": "CARD.BLUDGEON", "upgraded": True, "cost": 3, "type": "Attack"},
    ]
    pile_b = list(reversed(pile_a))

    res_a = run_v7_combat_beam_search(_make_state(pile_a), meta, vocab, seed=7)
    res_b = run_v7_combat_beam_search(_make_state(pile_b), meta, vocab, seed=7)

    # Bash(8 dmg + Vuln) -> Strike(floor(6*1.5)=9 dmg) = 17 exact lethal! Strike->Bash only deals 14!
    assert res_a.found_lethal is True, f"Missed Bash->Strike exact lethal: {res_a}"
    assert res_a.best_cmd == "play_card" and res_a.best_args is not None and res_a.best_args["card_index"] == 1
    # Strict No-SL invariance: reversed draw_pile order MUST produce identical score & distribution!
    assert res_a.best_action_idx == res_b.best_action_idx
    assert abs(res_a.best_score - res_b.best_score) < 1e-9
    assert all(abs(x - y) < 1e-9 for x, y in zip(res_a.improved_probs, res_b.improved_probs))
    assert abs(sum(res_a.improved_probs) - 1.0) < 1e-6
    print(
        f"[PASS] test_v7_combat_beam_search_lethal_and_nosl_invariance | "
        f"lethal=True first=BASH nodes={res_a.nodes_expanded} draw_order_invariant=True"
    )


if __name__ == "__main__":
    test_v7_architecture_shapes_and_scale()
    test_v7_strict_gradient_isolation()
    test_decoupled_gae_math_and_credit_assignment()
    test_v6_to_v7_distillation_and_checkpoint_roundtrip()
    test_combat_snapshot_bank_stratification_and_archive()
    test_v7_combat_beam_search_lethal_and_nosl_invariance()
    print("ALL BRAIN V7 UNIT TESTS PASSED!")
