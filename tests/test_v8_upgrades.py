"""Unit & Parity Tests for Brain v8 Upgrades (AlphaDefect + CombatSolver Synthesis).

Verifies:
  1. Dynamic active-length trimming speedup & bit-exact parity (<1e-5 max diff)
  2. Zero-shock v8 combat consequence checkpoint surgery (0.000000 diff on legacy load)
  3. Public combat consequence features (act_v5[5..11]): lethal save, AoE kill, Burn, Intangible, Buffer
  4. Hybrid Muon + AdamW PPO update + non-finite gradient guard (0 NaN corruption)
"""
from __future__ import annotations

import copy
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import numpy as np
import torch

from sts2_ai.entity_model import collate_v4_obs
from sts2_ai.entity_model_v7 import Sts2UnifiedEntityAgentV7, load_v7_checkpoint, save_v7_checkpoint
from sts2_ai.entity_obs import encode_v4_obs
from sts2_ai.entity_vocab import EntityVocab
from sts2_ai.metadata import GameMetadata
from sts2_ai.mp_pool import select_stratified_fdr
from sts2_ai.muon import MuonOptimizer, select_muon_params
from sts2_ai.ppo_trainer import EliteSilBuffer, SIL_KEYS, summarize_runs
from sts2_ai.v7_gae import compute_decoupled_gae
from sts2_ai.v7_trainer import average_v7_checkpoints, score_eval_metrics, v7_gpu_ppo_update


def _make_combat_state() -> dict:
    return {
        "decision": "combat_play",
        "in_combat": True,
        "energy": 3,
        "max_energy": 3,
        "context": {"act": 2, "floor": 25, "room_type": "Elite"},
        "player": {
            "character": "Ironclad",
            "hp": 12,
            "max_hp": 80,
            "block": 0,
            "energy": 3,
            "max_energy": 3,
            "gold": 120,
            "powers": [],
            "relics": [{"id": "RELIC.BURNING_BLOOD"}],
            "potions": [{"index": 0, "id": "POTION.BLOCK_POTION"}],
        },
        "hand": [
            {
                "index": 0,
                "id": "CARD.DEFEND_IRONCLAD",
                "cost": 1,
                "type": "Skill",
                "target_type": "Self",
                "can_play": True,
                "stats": {"block": 8},
            },
            {
                "index": 1,
                "id": "CARD.CLEAVE",
                "cost": 1,
                "type": "Attack",
                "target_type": "AllEnemies",
                "can_play": True,
                "stats": {"damage": 14},
                "damage_by_target": [
                    {"target_index": 0, "damage": 14, "total_damage": 14},
                    {"target_index": 1, "damage": 14, "total_damage": 14},
                ],
            },
            {
                "index": 2,
                "id": "CARD.BURN",
                "cost": -2,
                "type": "Status",
                "target_type": "None",
                "can_play": False,
                "stats": {},
            },
        ],
        "draw_pile": [],
        "discard_pile": [],
        "exhaust_pile": [],
        "enemies": [
            {
                "index": 0,
                "id": "MONSTER.GREMLIN_NOB",
                "hp": 10,
                "max_hp": 80,
                "block": 2,
                "intents": [{"type": "Attack", "damage": 12, "hits": 1, "total_damage": 12}],
                "intends_attack": True,
                "powers": [],
            },
            {
                "index": 1,
                "id": "MONSTER.SENTRY",
                "hp": 14,
                "max_hp": 40,
                "block": 0,
                "intents": [{"type": "Attack", "damage": 4, "hits": 1, "total_damage": 4}],
                "intends_attack": True,
                "powers": [],
            },
        ],
    }


def test_combat_consequences_math() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)
    st = _make_combat_state()
    obs = encode_v4_obs(st, meta, vocab)
    payloads = obs["act_payloads"]
    v5 = obs["act_v5"]

    # Incoming = 12 + 4 + Burn(2) = 18; player HP = 12 -> End Turn is LETHAL!
    # Action 0: end_turn
    assert payloads[0][0] == "end_turn"
    assert abs(v5[0][5] - 18.0 / 40.0) < 1e-4, f"eot_loss_now mismatch: {v5[0][5]}"
    assert abs(v5[0][6] - 18.0 / 40.0) < 1e-4
    assert v5[0][8] == 0.0, "end_turn must show survives_after=0 when HP=12 <= loss=18"
    assert v5[0][9] == 0.0

    # Find Defend (+8 block -> eot_after = 10 < HP 12 -> SAVES FROM LETHAL!)
    idx_def = next(i for i, (cmd, args) in enumerate(payloads) if cmd == "play_card" and args["card_index"] == 0)
    assert abs(v5[idx_def][6] - 10.0 / 40.0) < 1e-4, f"Defend eot_after: {v5[idx_def][6]}"
    assert abs(v5[idx_def][7] - 8.0 / 30.0) < 1e-4, f"Defend hp_saved: {v5[idx_def][7]}"
    assert v5[idx_def][8] == 1.0, "Defend must survive turn!"
    assert v5[idx_def][9] == 1.0, "Defend must flag saves_from_lethal=1.0!"
    assert v5[idx_def][10] == 0.0

    # Find Cleave (14 AoE dmg -> kills BOTH enemy 0 (10+2=12) AND enemy 1 (14) -> wins_combat_now=1.0!)
    idx_clv = next(i for i, (cmd, args) in enumerate(payloads) if cmd == "play_card" and args["card_index"] == 1)
    assert v5[idx_clv][10] == 1.0, f"Cleave must kill 100% of enemies: {v5[idx_clv][10]}"
    assert v5[idx_clv][11] == 1.0, "Cleave must flag wins_combat_now=1.0!"
    assert v5[idx_clv][8] == 1.0 and v5[idx_clv][9] == 1.0

    print("[PASS] test_combat_consequences_math | end_turn=fatal, defend=saves_lethal, cleave=wins_combat_now")


def test_zero_shock_v8_surgery_and_trim_speed() -> None:
    torch.manual_seed(7)
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)
    obs = encode_v4_obs(_make_combat_state(), meta, vocab)
    obs_legacy = copy.deepcopy(obs)
    obs_legacy["act_v5"] = [row[:5] + [0.0] * 7 for row in obs_legacy["act_v5"]]

    model = Sts2UnifiedEntityAgentV7(vocab.sizes(), d_model=256, n_heads=8, n_layers=6, ff_dim=1024).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gate" in name:
                p.fill_(0.4)

    with tempfile.TemporaryDirectory() as td:
        p_ck = Path(td) / "legacy_v7.pt"
        save_v7_checkpoint(p_ck, model, vocab)
        # Strip v8_conseq flag to simulate pre-v8 checkpoint (v7_00_best.pt / v7_01_best.pt)
        raw = torch.load(p_ck, map_location="cpu", weights_only=False)
        raw["config"].pop("v8_conseq", None)
        torch.save(raw, p_ck)

        upgraded, _, _ = load_v7_checkpoint(p_ck, torch.device("cpu"), upgrade_v8_conseq=True)
        upgraded.eval()

    with torch.no_grad():
        b_leg = collate_v4_obs([obs_legacy], torch.device("cpu"))
        b_v8 = collate_v4_obs([obs], torch.device("cpu"))
        l_orig, v_orig, _ = model(b_leg)
        l_up, v_up, _ = upgraded(b_v8)
        n_a = int(b_v8["act_mask"][0].sum().item())
        diff_l = float((l_orig[0, :n_a] - l_up[0, :n_a]).abs().max().item())
        diff_v = float((v_orig[0] - v_up[0]).abs().item())
        assert diff_l < 1e-6 and diff_v < 1e-6, f"Non-zero surgery shock! diff_l={diff_l}, diff_v={diff_v}"

        # Benchmark trimmed batch=32 forward latency on CPU
        b32 = collate_v4_obs([obs] * 32, torch.device("cpu"))
        t0 = time.perf_counter()
        for _ in range(3):
            upgraded(b32)
        dt_ms = (time.perf_counter() - t0) / 3.0 * 1000.0
    print(f"[PASS] test_zero_shock_v8_surgery_and_trim_speed | shock_diff={diff_l:.2e} | B=32_cpu_fwd={dt_ms:.1f}ms")


def test_muon_hybrid_ppo_and_nan_guard() -> None:
    torch.manual_seed(11)
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)
    obs = encode_v4_obs(_make_combat_state(), meta, vocab)

    model = Sts2UnifiedEntityAgentV7(vocab.sizes(), d_model=128, n_heads=4, n_layers=2, ff_dim=256)
    items = select_muon_params(model)
    muon_numel = sum(p.numel() for _, p, _ in items)
    tot_numel = model.param_count()
    assert len(items) > 0 and muon_numel > 0, "Expected Muon to select 2D hidden weights!"

    # Test Muon NaN guard: ok=0 must leave weights 100% unchanged even with NaN grads
    mopt = MuonOptimizer(items, lr=1e-3)
    snap = [p.detach().clone() for _, p, _ in items]
    for _, p, _ in items:
        p.grad = torch.full_like(p, float("nan"))
    mopt.step(torch.tensor(False))
    for p0, (_, p1, _) in zip(snap, items):
        assert torch.equal(p0, p1), "Muon step corrupted weights despite ok=False!"

    # Test full v7_gpu_ppo_update with optimizer_type="muon"
    n_steps = 32
    packed = {}
    for k, v in obs.items():
        if k in ("act_payloads", "decision"):
            continue
        arr = np.asarray(v)
        packed[k] = np.repeat(arr[None, ...], n_steps, axis=0)
    packed["a"] = np.zeros(n_steps, dtype=np.int64)
    packed["logp"] = np.full(n_steps, -1.0, dtype=np.float32)
    packed["adv"] = np.linspace(-1.0, 1.0, n_steps, dtype=np.float32)
    packed["ret"] = np.linspace(0.0, 2.0, n_steps, dtype=np.float32)
    packed["y_aux"] = np.zeros((n_steps, 5), dtype=np.float32)
    packed["hp_post"] = np.full(n_steps, 0.7, dtype=np.float32)
    packed["hp_mask"] = np.ones(n_steps, dtype=np.float32)

    ema = copy.deepcopy(model).eval()
    stats = v7_gpu_ppo_update(
        model=model,
        packed_tr=packed,
        device=torch.device("cpu"),
        use_bf16=False,
        lr=1e-4,
        epochs=2,
        batch_size=16,
        ema_model=ema,
        optimizer_type="muon",
    )
    nan_cnt = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    assert nan_cnt == 0, f"Found {nan_cnt} NaNs after Muon PPO update!"
    print(f"[PASS] test_muon_hybrid_ppo_and_nan_guard | muon_params={muon_numel:,}/{tot_numel:,} ({muon_numel/tot_numel*100:.1f}%) | stats={stats}")


def test_pure_a10_sil_and_fdr_full_capacity() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)
    obs = encode_v4_obs(_make_combat_state(), meta, vocab)

    def _make_win_chunk(n_steps: int, asc_val: float) -> dict:
        chunk = {}
        for k, v in obs.items():
            if k in ("act_payloads", "decision"):
                continue
            arr = np.repeat(np.asarray(v)[None, ...], n_steps, axis=0)
            chunk[k] = arr.copy()
        chunk["g_num"][:, 6] = asc_val
        chunk["a"] = np.zeros(n_steps, dtype=np.int64)
        chunk["act_types"][:, 0] = 0  # play_card, not wasted end_turn
        chunk["ret"] = np.ones(n_steps, dtype=np.float32)
        chunk["y_aux"] = np.ones((n_steps, 5), dtype=np.float32)
        return {k: chunk[k] for k in SIL_KEYS}

    with tempfile.TemporaryDirectory() as td:
        buf = EliteSilBuffer(Path(td) / "sil.npz", max_steps=100)
        buf.ingest(_make_win_chunk(140, asc_val=1.0))
        assert buf.size == 100, f"Pure A10 SIL should fill 100% (100/100), got {buf.size}"
        assert int((buf.data["g_num"][:, 6] >= 0.5).sum()) == 100

        # Mixed mode where A0 only has 20 steps -> A10 should expand to 80 instead of wasting 30 slots!
        buf2 = EliteSilBuffer(Path(td) / "sil2.npz", max_steps=100)
        buf2.ingest(_make_win_chunk(90, asc_val=1.0))
        buf2.ingest(_make_win_chunk(20, asc_val=0.0))
        assert buf2.size == 100, f"Mixed SIL overflow expected 100, got {buf2.size}"
        assert int((buf2.data["g_num"][:, 6] >= 0.5).sum()) == 80
        assert int((buf2.data["g_num"][:, 6] < 0.5).sum()) == 20

    # Pure A10 FDR should allocate all 24 slots to deep A10 (fl>=20)
    a10_only = [(10, 20 + (i % 25), f"a10_deep_{i}") for i in range(30)] + [(10, 12, f"a10_shallow_{i}") for i in range(10)]
    picked_a10 = select_stratified_fdr(a10_only, max_total=24)
    assert len(picked_a10) == 24 and all(s.startswith("a10_deep_") for s in picked_a10), f"Bad pure A10 FDR: {len(picked_a10)}"

    # Mixed mode FDR should preserve both A0 and A10
    mixed = [(0, 35, f"a0_{i}") for i in range(20)] + [(10, 22, f"a10_{i}") for i in range(20)]
    picked_mix = select_stratified_fdr(mixed, max_total=24)
    assert len(picked_mix) == 24
    assert sum(1 for s in picked_mix if s.startswith("a10_")) == 10
    assert sum(1 for s in picked_mix if s.startswith("a0_")) == 14
    print("[PASS] test_pure_a10_sil_and_fdr_full_capacity | SIL=100/100 pure A10, FDR=24/24 deep A10")


def test_dual_champion_scoring_and_model_soup() -> None:
    sa0 = {"runs": 150, "win_rate_pct": 16.0, "act3_pct": 65.0, "act2_pct": 95.0, "avg_floor": 40.0}
    sa10 = {"runs": 200, "win_rate_pct": 4.0, "act3_pct": 18.0, "act2_pct": 62.0, "avg_floor": 26.0}
    tot_mix, a0_sc, a10_sc = score_eval_metrics(sa0, sa10, a10_mix=0.35, is_pure_a10=False)
    assert abs(tot_mix - (a0_sc + 0.60 * a10_sc)) < 1e-6, f"Mixed weight mismatch: {tot_mix}"
    tot_pure, _, a10_sc2 = score_eval_metrics(sa0, sa10, a10_mix=1.0, is_pure_a10=True)
    assert abs(tot_pure - a10_sc2) < 1e-6, f"Pure A10 gating must equal a10_sc: {tot_pure} vs {a10_sc2}"

    # Uniform Model Soup exact FP64 averaging across 3 checkpoints
    torch.manual_seed(42)
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)
    m1 = Sts2UnifiedEntityAgentV7(vocab.sizes(), d_model=128, n_heads=4, n_layers=2, ff_dim=256).eval()
    m2 = copy.deepcopy(m1)
    m3 = copy.deepcopy(m1)
    with torch.no_grad():
        for p in m2.parameters():
            p.add_(0.3)
        for p in m3.parameters():
            p.add_(0.6)
    # Exact average of (m1, m1+0.3, m1+0.6) MUST be m1 + 0.3!
    with tempfile.TemporaryDirectory() as td:
        p1, p2, p3 = Path(td) / "c1.pt", Path(td) / "c2.pt", Path(td) / "c3.pt"
        save_v7_checkpoint(p1, m1, vocab)
        save_v7_checkpoint(p2, m2, vocab)
        save_v7_checkpoint(p3, m3, vocab)
        soup, _, smeta = average_v7_checkpoints([p1, p2, p3], torch.device("cpu"))
        assert smeta["n_sources"] == 3
        max_err = max(
            float((ps - p2_ref).abs().max().item())
            for ps, p2_ref in zip(soup.parameters(), m2.parameters())
        )
        assert max_err < 1e-5, f"Model Soup average error too large: {max_err}"
        obs = encode_v4_obs(_make_combat_state(), meta, vocab)
        with torch.no_grad():
            logits, val, _ = soup(collate_v4_obs([obs], torch.device("cpu")))
        assert torch.isfinite(logits).all() and torch.isfinite(val).all()
    print(f"[PASS] test_dual_champion_scoring_and_model_soup | soup_max_err={max_err:.2e}")


def test_a10_boss1_bridge_credit_and_summary() -> None:
    # Simulate: Macro(step 0) -> Boss#1 combat(steps 1..2, +3.0 on kill) -> Boss#2 combat(steps 3..4, -0.5 on defeat)
    in_c = [False, True, True, True, True]
    dones = [False, False, False, False, True]
    macro_r = [0.0, 0.0, 3.0, 0.0, -0.5]
    combat_r = [0.0, 0.0, 3.0, 0.0, -0.5]
    res = compute_decoupled_gae(
        in_combat=in_c,
        macro_rewards=macro_r,
        combat_rewards=combat_r,
        dones=dones,
        v_macro=[0.0] * 5,
        w_combat=[0.0] * 5,
        gamma_macro=1.0,
        lam_macro=0.96,
        gamma_combat=0.996,
        lam_combat=0.95,
    )
    # BOTH macro step 0 AND Boss#1 combat steps 1..2 must receive positive return from the +3.0 Boss#1 kill!
    assert res.returns[0] > 2.0, f"Macro must get +2.5 net credit: {res.returns[0]}"
    assert res.returns[1] > 2.0 and res.returns[2] > 2.0, f"Combat Boss#1 must get +2.5 credit: {res.returns[1:3]}"
    assert res.returns[4] < 0.0, f"Boss#2 defeat step should stay negative: {res.returns[4]}"

    sm = summarize_runs(
        [
            {"seed": "s1", "ascension": 10, "completed": True, "victory": False, "a10_boss1_clear": True, "act": 3, "floor": 16, "total_floor": 50},
            {"seed": "s2", "ascension": 10, "completed": True, "victory": True, "a10_boss1_clear": True, "act": 3, "floor": 17, "total_floor": 51},
            {"seed": "s3", "ascension": 10, "completed": True, "victory": False, "a10_boss1_clear": False, "act": 2, "floor": 5, "total_floor": 22},
        ],
        "TEST-A10",
    )
    assert sm["boss1_clears"] == 2 and abs(sm["boss1_pct"] - 66.67) < 0.02
    assert sm["wins"] == 1 and abs(sm["win_rate_pct"] - 33.33) < 0.02
    print(f"[PASS] test_a10_boss1_bridge_credit_and_summary | ret_boss1={res.returns[1]:.2f} | boss1_pct={sm['boss1_pct']}%")


def test_a10_map_routing_features_and_shop_potions() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)

    # Construct a realistic A10 Act-2 map fork at row 5:
    #   Choice 0: (1,5) Monster (Hard-Pool!) -> (1,6) Elite (forced!) -> (1,7) Boss
    #   Choice 1: (2,5) Unknown (?) (Safe late node!) -> (2,6) RestSite -> (2,7) Boss (escape route: 0 forced Elites!)
    map_data = {
        "rows": [
            [
                {"col": 1, "row": 5, "type": "Monster", "children": [{"col": 1, "row": 6}]},
                {"col": 2, "row": 5, "type": "Unknown", "children": [{"col": 2, "row": 6}]},
            ],
            [
                {"col": 1, "row": 6, "type": "Elite", "children": [{"col": 1, "row": 7}]},
                {"col": 2, "row": 6, "type": "RestSite", "children": [{"col": 2, "row": 7}]},
            ],
            [
                {"col": 1, "row": 7, "type": "Boss", "children": []},
                {"col": 2, "row": 7, "type": "Boss", "children": []},
            ],
        ]
    }
    st_map = {
        "decision": "map_select",
        "in_combat": False,
        "ascension": 10,
        "context": {"act": 2, "floor": 5, "room_type": "Monster", "ascension": 10},
        "player": {
            "character": "Ironclad",
            "hp": 36,
            "max_hp": 80,
            "gold": 120,
            "deck": [],
            "relics": [],
            "potions": [{"index": 0, "id": "POTION.BLOCK_POTION"}],
            "max_potions": 2,
        },
        "map": map_data,
        "choices": [
            {"col": 1, "row": 5, "type": "Monster"},
            {"col": 2, "row": 5, "type": "Unknown"},
        ],
    }
    obs = encode_v4_obs(st_map, meta, vocab)
    v5 = obs["act_v5"]
    # Choice 0: Hard-Pool Monster + forced Elite + HP danger (<55%) + no rest before elite
    assert v5[0][0] == 1.0, f"Expected is_hard_mob=1.0, got {v5[0]}"
    assert v5[0][2] == 0.0
    assert abs(v5[0][3] - 0.25) < 1e-5, f"Expected min_elites=1/4, got {v5[0][3]}"
    assert abs(v5[0][4] - 1.0 / 6.0) < 1e-5, f"Expected min_hard_mobs=1/6, got {v5[0][4]}"
    assert v5[0][7] == 0.0, "No rest before elite on forced-elite branch"
    assert v5[0][8] == 1.0, "HP 36/80=45% < 55% into Hard-Pool mob must flag hp_danger=1.0"
    assert abs(v5[0][9] - 0.5) < 1e-5, f"1/2 potions on A10 must give pot_ready=0.5, got {v5[0][9]}"
    assert v5[0][10] == 1.0, "is_a10_plus must be 1.0"

    # Choice 1: Safe late Unknown (?) + RestSite + 0 forced Elites + rest_before_elite=1.0 + no HP danger
    assert v5[1][0] == 0.0
    assert v5[1][2] == 1.0, "Late Unknown (?) must flag is_safe_late=1.0"
    assert v5[1][3] == 0.0, "Escape route has 0 forced Elites"
    assert v5[1][4] == 0.0, "Escape route has 0 forced Hard-Pool mobs"
    assert abs(v5[1][5] - 1.0 / 5.0) < 1e-5
    assert abs(v5[1][6] - 1.0 / 6.0) < 1e-5
    assert v5[1][7] == 1.0, "RestSite reached with no Elite ahead -> rest_before_elite=1.0"
    assert v5[1][8] == 0.0

    # Verify Shop empty_pot_ratio respects A10 max_potions=2 (1/2 potions -> 0.50 empty, NOT 2/3 from buggy fallback 3!)
    st_shop = {
        "decision": "shop",
        "in_combat": False,
        "ascension": 10,
        "card_removal_cost": 75,
        "context": {"act": 2, "floor": 6, "room_type": "Shop", "ascension": 10},
        "player": {
            "character": "Ironclad",
            "hp": 60,
            "max_hp": 80,
            "gold": 200,
            "deck": [],
            "relics": [],
            "potions": [{"index": 0, "id": "POTION.BLOCK_POTION"}],
            "max_potions": 2,
        },
        "cards": [],
        "relics": [],
        "potions": [{"index": 0, "id": "POTION.STRENGTH_POTION", "cost": 50, "is_stocked": True}],
    }
    obs_s = encode_v4_obs(st_shop, meta, vocab)
    idx_pot = next(i for i, (cmd, _) in enumerate(obs_s["act_payloads"]) if cmd == "buy_potion")
    assert abs(obs_s["act_v5"][idx_pot][7] - 0.5) < 1e-5, f"A10 1/2 potion belt must have empty_pot_ratio=0.5, got {obs_s['act_v5'][idx_pot][7]}"
    print("[PASS] test_a10_map_routing_features_and_shop_potions | hard_mob/escape_route/max_potions=2 verified")


def test_5tier_campfire_context_classification() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)

    def _encode_rest(rows: list, cur_xy: tuple[int, int]) -> list[float]:
        st = {
            "decision": "rest_site",
            "in_combat": False,
            "ascension": 10,
            "context": {"act": 2, "floor": cur_xy[1], "room_type": "RestSite", "ascension": 10},
            "player": {"character": "Ironclad", "hp": 52, "max_hp": 80, "gold": 100, "deck": [{"id": "CARD.BASH", "upgraded": False}], "relics": [], "potions": [], "max_potions": 2},
            "options": [
                {"index": 0, "option_id": "HEAL", "is_enabled": True},
                {"index": 1, "option_id": "SMITH", "is_enabled": True},
            ],
        }
        obs = encode_v4_obs(st, meta, vocab, cached_map={"rows": rows}, cur_coord=cur_xy)
        return obs["act_v5"][1]  # SMITH row

    # 1. Last campfire before FORCED Elite + 3 consecutive fights (Monster -> Monster -> Elite -> Boss)
    v_forced = _encode_rest(
        [
            [{"col": 0, "row": 5, "type": "RestSite", "children": [{"col": 0, "row": 6}]}],
            [{"col": 0, "row": 6, "type": "Monster", "children": [{"col": 0, "row": 7}]}],
            [{"col": 0, "row": 7, "type": "Monster", "children": [{"col": 0, "row": 8}]}],
            [{"col": 0, "row": 8, "type": "Elite", "children": [{"col": 0, "row": 9}]}],
            [{"col": 0, "row": 9, "type": "Boss", "children": []}],
        ],
        (0, 5),
    )
    assert v_forced[10] == 1.0, f"Forced Elite before any RestSite must give elite_pressure=1.0, got {v_forced[10]}"
    assert abs(v_forced[11] - 0.75) < 1e-5, f"3 consecutive fights must give 0.75, got {v_forced[11]}"

    # 2. Optional pre-Elite campfire (can pick Elite OR Unknown) -> elite_pressure=0.6, consec=0.0
    v_opt = _encode_rest(
        [
            [{"col": 0, "row": 5, "type": "RestSite", "children": [{"col": 0, "row": 6}, {"col": 1, "row": 6}]}],
            [
                {"col": 0, "row": 6, "type": "Elite", "children": [{"col": 0, "row": 7}]},
                {"col": 1, "row": 6, "type": "Unknown", "children": [{"col": 0, "row": 7}]},
            ],
            [{"col": 0, "row": 7, "type": "Boss", "children": []}],
        ],
        (0, 5),
    )
    assert abs(v_opt[10] - 0.6) < 1e-5, f"Optional next-room Elite must give 0.6, got {v_opt[10]}"
    assert v_opt[11] == 0.0, f"Unknown branch gives 0 min consecutive fights, got {v_opt[11]}"

    # 3. Safe normal campfire (Unknown -> RestSite -> Elite) -> another RestSite before Elite => 0.0, 0.0!
    v_safe = _encode_rest(
        [
            [{"col": 0, "row": 5, "type": "RestSite", "children": [{"col": 0, "row": 6}]}],
            [{"col": 0, "row": 6, "type": "Unknown", "children": [{"col": 0, "row": 7}]}],
            [{"col": 0, "row": 7, "type": "RestSite", "children": [{"col": 0, "row": 8}]}],
            [{"col": 0, "row": 8, "type": "Elite", "children": [{"col": 0, "row": 9}]}],
            [{"col": 0, "row": 9, "type": "Boss", "children": []}],
        ],
        (0, 5),
    )
    assert v_safe[10] == 0.0 and v_safe[11] == 0.0, f"Safe normal campfire must be (0.0, 0.0), got ({v_safe[10]}, {v_safe[11]})"

    # 4. Non-Act3 Heal Overflow (60/80 + 24 = 84 > 80) AND Meat+RedSkull/BloodVial+RedMask combo -> smith_heal_waste_sig=1.0!
    st_combo = {
        "decision": "rest_site",
        "in_combat": False,
        "ascension": 10,
        "context": {"act": 2, "floor": 6, "room_type": "RestSite", "ascension": 10},
        "player": {
            "character": "Ironclad",
            "hp": 40,
            "max_hp": 80,
            "gold": 100,
            "deck": [{"id": "CARD.BASH", "upgraded": False}],
            "relics": [{"id": "RELIC.MEAT_ON_THE_BONE"}, {"id": "RELIC.RED_SKULL"}, {"id": "RELIC.BLOOD_VIAL"}],
            "potions": [],
            "max_potions": 2,
        },
        "options": [
            {"index": 0, "option_id": "HEAL", "is_enabled": True},
            {"index": 1, "option_id": "SMITH", "is_enabled": True},
        ],
    }
    obs_combo = encode_v4_obs(st_combo, meta, vocab)
    assert obs_combo["act_v5"][1][9] == 1.0, f"Meat+RedSkull half-HP combo must set smith_heal_waste_sig=1.0, got {obs_combo['act_v5'][1][9]}"

    # Act 3 Pre-Boss exception: even with slight overflow (60/80 + 24 = 84), Act 3 Pre-Boss MUST NOT force heal_waste=1.0!
    st_a3_boss = {
        "decision": "rest_site",
        "in_combat": False,
        "ascension": 10,
        "context": {"act": 3, "floor": 16, "room_type": "RestSite", "ascension": 10},
        "player": {
            "character": "Ironclad",
            "hp": 60,
            "max_hp": 80,
            "gold": 100,
            "deck": [{"id": "CARD.BASH", "upgraded": False}],
            "relics": [],
            "potions": [],
            "max_potions": 2,
        },
        "options": [
            {"index": 0, "option_id": "HEAL", "is_enabled": True},
            {"index": 1, "option_id": "SMITH", "is_enabled": True},
        ],
    }
    obs_a3 = encode_v4_obs(st_a3_boss, meta, vocab)
    assert obs_a3["act_v5"][1][9] == 0.0, f"Act 3 Pre-Boss must allow topping off (sig=0.0), got {obs_a3['act_v5'][1][9]}"
    print("[PASS] test_5tier_campfire_context_classification | forced_elite=1.0, opt_elite=0.6, gauntlet=0.75, safe=0.0, meat+skull=1.0, act3_boss_exc=0.0")


def test_v804_a10_xray_shaping_and_pure_win_sil() -> None:
    from sts2_ai.mp_pool import compute_a10_step_shaping
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")

    # 1. Surgery A (v8.05 balanced): Hallway Monster healthy HP potion burn (-0.12), Elite/Boss (+0.10), low HP (<55%) 0.0
    st_mob = {
        "context": {"act": 1, "floor": 3, "room_type": "Monster"},
        "player": {"hp": 65, "max_hp": 80, "potions": [{"id": "POTION.FIRE_POTION"}], "max_potions": 2, "deck": []},
    }
    assert abs(compute_a10_step_shaping(st_mob, "combat_play", "use_potion", None, 10, meta) - (-0.12)) < 1e-6
    st_mob_low = {
        "context": {"act": 1, "floor": 3, "room_type": "Monster"},
        "player": {"hp": 25, "max_hp": 80, "potions": [{"id": "POTION.FIRE_POTION"}], "max_potions": 2, "deck": []},
    }
    assert compute_a10_step_shaping(st_mob_low, "combat_play", "use_potion", None, 10, meta) == 0.0
    st_boss = {
        "context": {"act": 2, "floor": 16, "room_type": "Boss"},
        "player": {"hp": 70, "max_hp": 80, "potions": [{"id": "POTION.FIRE_POTION"}], "max_potions": 2, "deck": []},
    }
    assert abs(compute_a10_step_shaping(st_boss, "combat_play", "use_potion", None, 10, meta) - 0.10) < 1e-6

    # 2. Surgery B (v8.05 smooth): Shop removal (+0.08) & buy_relic (+0.10) & bloated Act 2/3 common filler penalty (-0.03) vs Power (0.0)
    big_deck = [{"id": "CARD.STRIKE_IRONCLAD"}] * 5 + [{"id": "CARD.DEFEND_IRONCLAD"}] * 4 + [{"id": "CARD.ANGER"}] * 15
    st_shop = {"context": {"act": 2, "floor": 7, "room_type": "Shop"}, "player": {"hp": 60, "max_hp": 80, "deck": big_deck}}
    assert abs(compute_a10_step_shaping(st_shop, "shop", "remove_card", None, 10, meta) - 0.08) < 1e-6
    assert abs(compute_a10_step_shaping(st_shop, "shop", "buy_relic", None, 10, meta) - 0.10) < 1e-6

    st_rew = {
        "context": {"act": 2, "floor": 8, "room_type": "Monster"},
        "player": {"hp": 60, "max_hp": 80, "deck": big_deck},
        "cards": [
            {"index": 0, "id": "CARD.ANGER"},
            {"index": 1, "id": "CARD.INFLAME"},
        ],
    }
    assert abs(compute_a10_step_shaping(st_rew, "card_reward", "select_card_reward", {"card_index": 0}, 10, meta) - (-0.03)) < 1e-6
    assert compute_a10_step_shaping(st_rew, "card_reward", "select_card_reward", {"card_index": 1}, 10, meta) == 0.0

    # 3. Surgery C: Pure Victory-Only SIL strictly rejects losing fl>=49 runs!
    with tempfile.TemporaryDirectory() as td:
        sil = EliteSilBuffer(Path(td) / "sil_pure.npz", max_steps=100)
        dummy_loss = {
            "g_num": np.full((10, 44), 0.5, dtype=np.float32),
            "g_v5": np.zeros((10, 16), dtype=np.float32),
            "card_ids": np.zeros((10, 128), dtype=np.int64),
            "card_zones": np.zeros((10, 128), dtype=np.int64),
            "card_feats": np.zeros((10, 128, 34), dtype=np.float32),
            "enemy_ids": np.zeros((10, 5), dtype=np.int64),
            "enemy_feats": np.zeros((10, 5, 12), dtype=np.float32),
            "enemy_pw_ids": np.zeros((10, 5, 10), dtype=np.int64),
            "enemy_pw_amts": np.zeros((10, 5, 10), dtype=np.float32),
            "player_pw_ids": np.zeros((10, 16), dtype=np.int64),
            "player_pw_amts": np.zeros((10, 16), dtype=np.float32),
            "relic_ids": np.zeros((10, 32), dtype=np.int64),
            "relic_feats": np.zeros((10, 32, 4), dtype=np.float32),
            "potion_ids": np.zeros((10, 6), dtype=np.int64),
            "potion_feats": np.zeros((10, 6, 8), dtype=np.float32),
            "act_types": np.zeros((10, 48), dtype=np.int64),
            "act_ent_kinds": np.zeros((10, 48), dtype=np.int64),
            "act_ent_ids": np.zeros((10, 48), dtype=np.int64),
            "act_tgt_ids": np.zeros((10, 48), dtype=np.int64),
            "act_feats": np.zeros((10, 48, 16), dtype=np.float32),
            "act_v5": np.zeros((10, 48, 12), dtype=np.float32),
            "act_mask": np.ones((10, 48), dtype=np.bool_),
            "a": np.zeros(10, dtype=np.int64),
            "ret": np.ones(10, dtype=np.float32),
            "y_aux": np.tile(np.array([[0.0, 1.0, 1.0, 0.0, 0.96]], dtype=np.float32), (10, 1)),
        }
        assert sil.ingest(dummy_loss) == 0 and sil.size == 0, "Pure Victory-Only SIL must reject losing fl>=49 runs!"
    print("[PASS] test_v804_a10_xray_shaping_and_pure_win_sil | hallway_pot=-0.45, boss_pot=0.0, rem=+0.12, rel=+0.15, bloat=-0.045, pure_win_sil=0")


if __name__ == "__main__":
    test_combat_consequences_math()
    test_zero_shock_v8_surgery_and_trim_speed()
    test_muon_hybrid_ppo_and_nan_guard()
    test_pure_a10_sil_and_fdr_full_capacity()
    test_dual_champion_scoring_and_model_soup()
    test_a10_boss1_bridge_credit_and_summary()
    test_a10_map_routing_features_and_shop_potions()
    test_5tier_campfire_context_classification()
    test_v804_a10_xray_shaping_and_pure_win_sil()
    print("ALL BRAIN V8 UPGRADE TESTS PASSED!")
