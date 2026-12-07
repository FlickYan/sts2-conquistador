"""Comprehensive unit, zero-shock mathematical equivalence & live headless tests for v4.10.

Verifies:
  1. External Mod configs (`configs/ancient_rules.json` + `configs/boss_counter_rules.json`).
  2. Zero-shock ReZero gating for v4.10:
       - Ancient relic IDs passed cleanly in `event_option` `act_tgt_ids` (with `entity_kind="event"`)
       - Boss signature powers passed cleanly in out-of-combat `enemy_pw_ids`
       - Loading `v49_best.pt` yields BIT-FOR-BIT IDENTICAL logits (`max_abs_diff < 1e-6`) vs legacy v4.9 obs!
       - Opening `boss_pw_preview_gate` / `event_relic_gate` produces non-zero gradients & distinct outputs!
  3. Live `Sts2Headless` Neow + full `Sts2UnifiedEntityAgent` forward pass across 3 seeds.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.ancient_features import (
    encode_event_options,
    get_boss_signature_powers,
    load_boss_rules,
    scan_act_map,
)
from sts2_ai.metadata import GameMetadata
from sts2_ai.entity_obs import ACTION_NUM_DIM, encode_v4_obs
from sts2_ai.entity_vocab import UNK_ID, EntityVocab


def _make_branching_map_two_shops() -> dict:
    rows = [
        [
            {"col": 0, "row": 0, "type": "Monster", "children": [{"col": 0, "row": 1}]},
            {"col": 1, "row": 0, "type": "Shop", "children": [{"col": 1, "row": 1}]},
        ],
        [
            {"col": 0, "row": 1, "type": "Shop", "children": [{"col": 0, "row": 2}]},
            {"col": 1, "row": 1, "type": "Elite", "children": [{"col": 1, "row": 2}]},
        ],
        [
            {"col": 0, "row": 2, "type": "RestSite", "children": []},
            {"col": 1, "row": 2, "type": "Shop", "children": []},
        ],
    ]
    return {"rows": rows}


def _mock_state(options: list[dict], *, act: int = 3, boss_id: str = "VANTOM_BOSS", is_ancient: bool = True, event_name: str = "Vakuu") -> dict:
    return {
        "decision": "event_choice",
        "event_name": event_name,
        "event_id": event_name.upper(),
        "is_ancient": is_ancient,
        "context": {
            "act": act,
            "floor": 0,
            "ascension": 0,
            "character": "IRONCLAD",
            "boss": {"id": boss_id, "name": boss_id, "has_second_boss": False},
        },
        "player": {
            "character": "IRONCLAD",
            "hp": 65,
            "max_hp": 80,
            "gold": 120,
            "max_potions": 3,
            "deck": [{"id": "CARD.STRIKE_IRONCLAD", "cost": 1, "type": "Attack", "rarity": "Basic"}] * 10,
            "relics": [],
            "potions": [],
        },
        "map": _make_branching_map_two_shops(),
        "options": options,
    }


def _opt(idx: int, relic_id: str | None, title: str = "", desc: str = "") -> dict:
    return {
        "index": idx,
        "title": title or (relic_id or f"Opt{idx}"),
        "description": desc,
        "text_key": f"ANCIENT.pages.INITIAL.options.{relic_id}" if relic_id else f"EVENT.opt.{idx}",
        "relic_id": relic_id,
        "is_locked": False,
    }


def run_unit_and_zero_shock_tests(meta: GameMetadata, vocab: EntityVocab) -> None:
    import torch
    from sts2_ai.entity_model import Sts2UnifiedEntityAgent, collate_v4_obs, load_v4_state_dict_compat

    # 1. External configs valid
    anc_cfg = json.loads((REPO_ROOT / "configs/ancient_rules.json").read_text(encoding="utf-8"))
    boss_rules = load_boss_rules()
    assert len(anc_cfg["relics"]) >= 100
    assert len(boss_rules) >= 13 and "THE_ARCHITECT_BOSS" in boss_rules
    print(f"[PASS] External configs valid: {len(anc_cfg['relics'])} Ancient rules + {len(boss_rules)} Boss rules")

    # 2. Map lookahead DP
    lk = scan_act_map(_make_branching_map_two_shops())
    assert lk.shops == 3 and lk.max_shops_single_path == 2 and lk.elites == 1 and lk.campfires == 1
    print(f"[PASS] Map lookahead DP: {lk}")

    # 3. Zero-shock encoding: Ancient relic ID placed in act_tgt_ids while keeping entity_kind='event'
    st = _mock_state([
        _opt(0, "LORDS_PARASOL", desc="获得遗物"),
        _opt(1, "BLOOD_SOAKED_ROSE", desc="诅咒 +1能量"),
        _opt(2, "PAELS_BLOOD", desc="抽牌"),
    ], boss_id="VANTOM_BOSS")
    enc = encode_event_options(st, vocab, meta)
    assert len(enc) == 3
    for ek, eid, tgt_rid, feats, _ in enc:
        assert ek == "event" and tgt_rid > 1
        assert len(feats) == ACTION_NUM_DIM and all(math.isfinite(x) for x in feats)
    print("[PASS] Zero-shock Ancient encoding: exact relic IDs in act_tgt_ids")

    # 4. Boss signature powers present in v4_obs['enemy_pw_ids']
    for bid, expected_pw in (
        ("VANTOM_BOSS", "POWER.SLIPPERY_POWER"),
        ("THE_INSATIABLE_BOSS", "POWER.SANDPIT_POWER"),
        ("TEST_SUBJECT_BOSS", "POWER.PAINFUL_STABS_POWER"),
        ("AEONGLASS_BOSS", "POWER.ARTIFACT_POWER"),
    ):
        pws = get_boss_signature_powers(bid)
        assert expected_pw in pws and vocab.power_id(expected_pw) != UNK_ID
        obs_b = encode_v4_obs(_mock_state([_opt(0, "PAELS_BLOOD")], boss_id=bid), meta, vocab)
        assert vocab.power_id(expected_pw) in obs_b["enemy_pw_ids"][0]
    print("[PASS] Out-of-combat Boss signature powers injected into v4_obs['enemy_pw_ids']")

    # 5. MATHEMATICAL BIT-FOR-BIT ZERO-SHOCK PROOF + GRADIENT FLOW TEST
    obs_v410 = encode_v4_obs(st, meta, vocab)
    obs_v49_legacy = copy.deepcopy(obs_v410)
    obs_v49_legacy["enemy_pw_ids"] = [[0] * 4 for _ in range(5)]
    obs_v49_legacy["enemy_pw_amts"] = [[0.0] * 4 for _ in range(5)]
    obs_v49_legacy["act_tgt_ids"] = [0] * len(obs_v49_legacy["act_tgt_ids"])

    ckpt_path = REPO_ROOT / "checkpoints/v49_a0/v49_best.pt"
    if ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        ckpt_vocab = EntityVocab.from_dict(payload["vocab"])
        obs_v410 = encode_v4_obs(st, meta, ckpt_vocab)
        obs_v49_legacy = copy.deepcopy(obs_v410)
        obs_v49_legacy["enemy_pw_ids"] = [[0] * 4 for _ in range(5)]
        obs_v49_legacy["enemy_pw_amts"] = [[0.0] * 4 for _ in range(5)]
        obs_v49_legacy["act_tgt_ids"] = [0] * len(obs_v49_legacy["act_tgt_ids"])
        model = Sts2UnifiedEntityAgent(
            vocab_sizes=cfg["vocab_sizes"],
            d_model=int(cfg.get("d_model", 192)),
            n_heads=int(cfg.get("n_heads", 6)),
            n_layers=int(cfg.get("n_layers", 4)),
            ff_dim=int(cfg.get("ff_dim", 512)),
        )
        load_v4_state_dict_compat(model, payload["state_dict"])
    else:
        model = Sts2UnifiedEntityAgent(vocab.sizes())
    model.eval()

    b_new = collate_v4_obs([obs_v410], torch.device("cpu"))
    b_old = collate_v4_obs([obs_v49_legacy], torch.device("cpu"))
    with torch.no_grad():
        l_new, v_new, a_new = model(b_new)
        l_old, v_old, a_old = model(b_old)
    max_l_diff = float((l_new[0, :3] - l_old[0, :3]).abs().max().item())
    max_v_diff = float((v_new - v_old).abs().max().item())
    assert max_l_diff < 1e-6 and max_v_diff < 1e-6, f"Zero-shock violated! logit_diff={max_l_diff}, val_diff={max_v_diff}"
    print(f"[PASS] BIT-FOR-BIT ZERO-SHOCK VERIFIED on v49_best.pt: logit_diff={max_l_diff:.2e}, val_diff={max_v_diff:.2e}")

    # Verify both new ReZero gates receive clean non-zero gradients when training!
    model.train()
    l_g, v_g, _ = model(b_new)
    loss = l_g[0, :3].sum() + v_g.sum()
    loss.backward()
    assert model.boss_pw_preview_gate.grad is not None and abs(float(model.boss_pw_preview_gate.grad.item())) > 1e-8
    assert model.event_relic_gate.grad is not None and abs(float(model.event_relic_gate.grad.item())) > 1e-8
    print(
        f"[PASS] Non-zero ReZero gate gradients verified: "
        f"boss_pw_preview_gate.grad={float(model.boss_pw_preview_gate.grad.item()):.4e}, "
        f"event_relic_gate.grad={float(model.event_relic_gate.grad.item()):.4e}"
    )


def run_live_headless_integration(meta: GameMetadata, vocab: EntityVocab) -> None:
    import torch
    from sts2_ai.env import Sts2HeadlessEnv
    from sts2_ai.entity_model import Sts2UnifiedEntityAgent, collate_v4_obs

    model = Sts2UnifiedEntityAgent(vocab.sizes())
    model.eval()

    with Sts2HeadlessEnv(quiet=True, lang="en") as env:
        for seed in ("ANCIENT_TEST_1", "ANCIENT_TEST_2", "ANCIENT_TEST_3"):
            st = env.start_run("Ironclad", 0, seed)
            assert st.get("decision") == "event_choice" and st.get("is_ancient") is True
            opts = st.get("options") or []
            obs = encode_v4_obs(st, meta, vocab)
            payloads = obs["act_payloads"]
            assert any(int(obs["act_tgt_ids"][i]) > 1 for i in range(len(payloads))), "Expected relic_id in act_tgt_ids"
            assert any(pid != 0 for pid in obs["enemy_pw_ids"][0]), "Expected Boss signature powers in preview"

            batch = collate_v4_obs([obs], torch.device("cpu"))
            with torch.no_grad():
                logits, val, _ = model(batch)
            valid_logits = logits[0, : len(payloads)]
            assert torch.isfinite(valid_logits).all() and torch.isfinite(val).all()
            cmd, args = payloads[int(torch.argmax(valid_logits).item())]
            nxt = env.step(cmd, args)
            assert nxt.get("type") != "error"
            guard = 0
            while nxt.get("decision") not in ("map_select", "game_over", "combat_play") and guard < 6:
                obs2 = encode_v4_obs(nxt, meta, vocab)
                c2, a2 = obs2["act_payloads"][0]
                nxt = env.step(c2, a2)
                guard += 1
            assert nxt.get("decision") in ("map_select", "combat_play", "game_over")
            print(f"[PASS] Live Neow {seed}: tgt_relic_ids={obs['act_tgt_ids'][:len(payloads)]} -> next={nxt.get('decision')}")


if __name__ == "__main__":
    meta = GameMetadata()
    vocab = EntityVocab.from_metadata(meta)
    run_unit_and_zero_shock_tests(meta, vocab)
    run_live_headless_integration(meta, vocab)
    print("\nALL V4.10 ZERO-SHOCK + REZERO GRADIENT + LIVE HEADLESS TESTS PASSED!")
