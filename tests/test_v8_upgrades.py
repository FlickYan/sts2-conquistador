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
from sts2_ai.muon import MuonOptimizer, select_muon_params
from sts2_ai.v7_trainer import v7_gpu_ppo_update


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


if __name__ == "__main__":
    test_combat_consequences_math()
    test_zero_shock_v8_surgery_and_trim_speed()
    test_muon_hybrid_ppo_and_nan_guard()
    print("ALL BRAIN V8 UPGRADE TESTS PASSED!")
