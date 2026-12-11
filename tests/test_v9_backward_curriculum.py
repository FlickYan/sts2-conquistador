"""End-to-End Real-Engine Test for Brain v9.05 Backward Curriculum (Archetype Synth + V_macro Calibration)."""
from __future__ import annotations

import copy
import random
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import torch

from sts2_ai.entity_model_v7 import load_v7_checkpoint
from sts2_ai.entity_obs import encode_v4_obs
from sts2_ai.env import Sts2HeadlessEnv
from sts2_ai.metadata import GameMetadata
from sts2_ai.mp_pool import OBS_TENSOR_KEYS
from sts2_ai.v8_combat_arena import _pack_macro_cal, _pack_rft_wins, calibrate_vmacro_preboss, rft_boss_wins_update
from sts2_ai.v9_archetype_synth import ARCHETYPE_DECKS, compute_boss_explorer_bias, synthesize_archetype_boss_save


def test_all_5_archetypes_load_cleanly_and_calibrate_vmacro() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    dll = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    ck = REPO_ROOT / "checkpoints/universal_runs/ckpts_v9_00_exit_a10/v9_00_r2_champion.pt"
    dev = torch.device("cpu")
    model, vocab, _ = load_v7_checkpoint(ck, dev)
    model.eval()
    ema = copy.deepcopy(model).eval()

    macro_actor_before = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("macro_actor.")}
    trunk_before = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("state_encoder.")}
    mc_before = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("macro_critic.")}

    p_tmp = Path(tempfile.gettempdir()) / "sts2_test_v905_arch.json"
    rng = random.Random(42)
    cal_rows = []

    with Sts2HeadlessEnv(dll_path=dll, quiet=True, lang="en", allow_debug=True, compact=False) as env:
        env.start_run("Ironclad", 10, "arch_verify_base")
        env.send({"cmd": "write_continue_save", "path": str(p_tmp)})
        base_sv = p_tmp.read_text(encoding="utf-8")

        for arch in ARCHETYPE_DECKS:
            for tier in ("full", "mid"):
                mut_sv, tag = synthesize_archetype_boss_save(base_sv, rng, tier=tier, archetype=arch)
                p_tmp.write_text(mut_sv, encoding="utf-8")
                st = env.send({"cmd": "load_save", "path": str(p_tmp), "lang": "en"})
                assert st.get("type") != "error", f"load_save failed for {tag}: {st.get('message')}"
                pl = st.get("player") or {}
                assert len(pl.get("deck") or []) >= 14, f"Deck too small for {tag}"
                assert len(pl.get("potions") or []) >= 1, f"Missing counter potions for {tag}"
                assert len(pl.get("relics") or []) >= 4, f"Missing relics for {tag}"
                obs = encode_v4_obs(st, meta, vocab)
                row = {k: obs[k] for k in OBS_TENSOR_KEYS}
                row["y_win"] = 1.0 if tier == "full" else 0.25
                row["ret_m"] = 12.0 if tier == "full" else 3.0
                cal_rows.append(row)

    packed = _pack_macro_cal(cal_rows)
    stats = calibrate_vmacro_preboss(model, packed, dev, use_bf16=False, epochs=2, batch_size=5, ema_model=ema)
    nan_cnt = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    assert nan_cnt == 0, f"Found {nan_cnt} NaNs!"
    ma_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in macro_actor_before.items())
    tr_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in trunk_before.items())
    mc_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in mc_before.items())
    assert ma_drift == 0.0, f"macro_actor drifted: {ma_drift}"
    assert tr_drift == 0.0, f"shared trunk drifted: {tr_drift}"
    assert mc_drift > 0.0, "macro_critic did not update!"
    print(f"[PASS] test_v9_backward_curriculum | 10/10 archetype tiers loaded | stats={stats} | ma_drift={ma_drift:.1e} | tr_drift={tr_drift:.1e} | mc_drift={mc_drift:.2e}")

    # Test Power-Engine Explorer bias & Winning-Boss RFT (strictly combat_actor only!)
    fake_state = {
        "decision": "combat_play",
        "turn": 1,
        "player": {"hp": 80, "max_hp": 90, "block": 10, "powers": [], "potions": [{"id": "POTION.BLOOD_POTION"}]},
        "enemies": [{"hp": 400, "intent_damage": 20, "intent_hits": 1}],
        "hand": [{"id": "CARD.BARRICADE"}, {"id": "CARD.DEFEND_IRONCLAD"}],
    }
    fake_payloads = [("play_card", {"card_index": 0}), ("play_card", {"card_index": 1}), ("use_potion", {"potion_index": 0}), ("end_turn", None)]
    bias = compute_boss_explorer_bias(fake_state, fake_payloads, boss1_cleared=False, pots_used_b1=0)
    assert bias[0] >= 5.0 and bias[2] < 0.0, f"Unexpected explorer bias: {bias[:4]}"

    ca_before = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("combat_actor.")}
    mc_before2 = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("macro_critic.")}
    ref_m = copy.deepcopy(model).eval()
    rft_rows = []
    for row in cal_rows:
        rr = {k: copy.deepcopy(row[k]) for k in OBS_TENSOR_KEYS}
        rr["g_num"][22] = 1.0  # combat step routed through combat_actor
        rr["a"] = 0
        rr["w"] = 3.5
        rft_rows.append(rr)
    rft_stats = rft_boss_wins_update(model, _pack_rft_wins(rft_rows), dev, ref_model=ref_m, use_bf16=False, epochs=2, batch_size=5, ema_model=ema)
    nan_cnt2 = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    assert nan_cnt2 == 0, f"RFT produced {nan_cnt2} NaNs!"
    ma_d2 = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in macro_actor_before.items())
    tr_d2 = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in trunk_before.items())
    mc_d2 = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in mc_before2.items())
    ca_d2 = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in ca_before.items())
    assert ma_d2 == 0.0 and tr_d2 == 0.0 and mc_d2 == 0.0, f"RFT leaked outside combat_actor: ma={ma_d2} tr={tr_d2} mc={mc_d2}"
    assert ca_d2 > 0.0, "combat_actor did not update during RFT!"
    print(f"[PASS] test_v905b_explorer_and_rft | rft_stats={rft_stats} | ca_drift={ca_d2:.2e} | ma/tr/mc_drift=0.0e+00")


if __name__ == "__main__":
    test_all_5_archetypes_load_cleanly_and_calibrate_vmacro()
    print("ALL BRAIN V9.05 BACKWARD CURRICULUM TESTS PASSED!")
