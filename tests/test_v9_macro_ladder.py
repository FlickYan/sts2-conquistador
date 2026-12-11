"""End-to-End Real-Engine Test for Brain v9.06 Stage B Macro Ascension Ladder (A7/A8/A9/A10)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.entity_model_v7 import load_v7_checkpoint
from sts2_ai.metadata import GameMetadata
from sts2_ai.mp_pool import MultiProcSts2Pool
from sts2_ai.ppo_trainer import packed_np_to_torch_obs
from sts2_ai.v9_macro_ladder import (
    WinningMacroReplayBuffer,
    apply_calibrated_vmacro_shaping,
    compute_stage_b_behaviour,
    macro_ladder_gpu_ppo_update,
    parse_ladder_mix,
    sil_macro_wins_update,
    soften_macro_actor_head,
)


def test_stage_b_macro_ladder_end_to_end() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    dll = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    ck = REPO_ROOT / "checkpoints/universal_runs/ckpts_v9_05_arena_a10/v9_05_arena_best.pt"
    if not ck.exists():
        ck = REPO_ROOT / "checkpoints/universal_runs/ckpts_v9_00_exit_a10/v9_00_r2_champion.pt"
    dev = torch.device("cpu")
    model, vocab, _ = load_v7_checkpoint(ck, dev)
    model.eval()
    ema = copy.deepcopy(model).eval()

    mix = parse_ladder_mix("7:0.25,8:0.25,9:0.30,10:0.20")
    assert len(mix) == 4 and abs(sum(w for _, w in mix) - 1.0) < 1e-6

    # Run 4 twin-seed full games across A7 & A9 on real .NET 9 engine!
    def _roll_fn(packed_obs):
        with torch.inference_mode():
            b = packed_np_to_torch_obs(packed_obs, dev)
            logits, vals, _ = model(b)
            aids, lp = compute_stage_b_behaviour(logits.float(), b["g_num"], b["act_mask"])
            return aids.cpu().tolist(), lp.cpu().tolist(), vals.float().cpu().tolist()

    # Run Best-of-4 same-seed group WITH Floor-1 CARD.BARRICADE injection (Trick 1 + Trick 2!) on real .NET 9 engine!
    jobs = [
        ("test_sb_a7_bar", 7, 1, "CARD.BARRICADE"),
        ("test_sb_a7_bar", 7, 1, "CARD.BARRICADE"),
        ("test_sb_a7_bar", 7, 1, "CARD.BARRICADE"),
        ("test_sb_a9_nat", 9, 2, ""),
        ("test_sb_a9_nat", 9, 2, ""),
    ]
    with MultiProcSts2Pool(2, 2, meta, vocab, dll_path=dll, allow_debug=True) as pool:
        roll = pool.run_batch(jobs, _roll_fn, record_transitions=True, mode="v9_macro_ladder", character="Ironclad", seed_rng=1234)

    tr = roll["packed_transitions"]
    assert tr and len(tr["g_num"]) > 20, f"Expected macro transitions, got {len(tr.get('g_num', []))}"
    assert np.all(tr["g_num"][:, 22] < 0.5), "v9_macro_ladder must contain ONLY macro steps!"
    assert "ep_id" in tr and "ep_win" in tr and "ep_asc" in tr and "is_card_or_shop" in tr
    assert bool(tr["ep_diverse"].any()), "Floor-1 CARD.BARRICADE injection did not show up in ep_diverse!"

    # Verify soften_macro_actor_head preserves argmax 100% identically!
    b_check = packed_np_to_torch_obs({k: tr[k][:16] for k in tr if k in ("g_num", "g_v5", "char_id", "card_ids", "card_zones", "card_feats", "enemy_ids", "enemy_feats", "enemy_pw_ids", "enemy_pw_amts", "player_pw_ids", "player_pw_amts", "relic_ids", "relic_feats", "potion_ids", "potion_feats", "act_types", "act_ent_kinds", "act_ent_ids", "act_tgt_ids", "act_feats", "act_v5", "act_mask")}, dev)
    with torch.inference_mode():
        arg_before = model(b_check)[0].argmax(dim=-1)
    soften_macro_actor_head(model, scale=0.60)
    with torch.inference_mode():
        arg_after = model(b_check)[0].argmax(dim=-1)
    assert torch.equal(arg_before, arg_after), "Logit softening altered argmax!"

    # Verify ΔV_macro shaping runs cleanly
    oracle = copy.deepcopy(model).eval()
    dv_stats = apply_calibrated_vmacro_shaping(tr, oracle, dev, eta=0.25, use_bf16=False)
    assert dv_stats["dv_n"] >= 0

    # Snapshot frozen combat + trunk params before PPO + SIL
    ca_before = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("combat_actor.") or k.startswith("combat_critic.")}
    tr_before = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("state_encoder.")}
    ma_before = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("macro_actor.")}

    ppo_stats = macro_ladder_gpu_ppo_update(model, tr, dev, ref_model=oracle, use_bf16=False, epochs=1, batch_size=32, ema_model=ema)
    # Test WinningMacroReplayBuffer + SIL (force-mark first episode win to exercise SIL path)
    tr_win = dict(tr)
    tr_win["ep_win"] = np.ones_like(tr["ep_win"], dtype=np.bool_)
    buf = WinningMacroReplayBuffer(max_steps=500)
    n_add = buf.add_from_packed(tr_win)
    assert n_add > 0 and len(buf) == n_add
    sil_stats = sil_macro_wins_update(model, buf, dev, ref_model=oracle, use_bf16=False, max_samples=128, batch_size=32, ema_model=ema)

    nan_cnt = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    assert nan_cnt == 0, f"Found {nan_cnt} NaNs!"
    ca_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in ca_before.items())
    tr_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in tr_before.items())
    ma_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in ma_before.items())
    assert ca_drift == 0.0, f"combat drifted: {ca_drift}"
    assert tr_drift == 0.0, f"trunk drifted: {tr_drift}"
    assert ma_drift > 0.0, "macro_actor did not update!"
    print(
        f"[PASS] test_v9_macro_ladder | macro_steps={len(tr['g_num'])} | dv={dv_stats} | "
        f"ppo={ppo_stats} | sil={sil_stats} | combat_drift={ca_drift:.1e} | trunk_drift={tr_drift:.1e} | macro_drift={ma_drift:.2e}"
    )


if __name__ == "__main__":
    test_stage_b_macro_ladder_end_to_end()
    print("ALL BRAIN V9.06 STAGE-B MACRO LADDER TESTS PASSED!")
