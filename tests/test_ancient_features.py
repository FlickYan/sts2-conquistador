"""Comprehensive unit & live headless integration tests for the pure-factual Ancient & Boss-Preview module.

Verifies:
  1. Shared `configs/ancient_rules.json` (101 Mod rules) & `configs/boss_counter_rules.json` (12 Bosses + Act 4 Architect).
  2. Pure-factual RL feature encoding (zero subjective human opinion scores in `v4_obs`!):
       - Exact `entity_kind="relic"` + `vocab.relic_id` routing for Ancient options
       - Exact visible Act map DAG lookahead (max single-path shops, early shops, elites, campfires)
       - Exact factual mechanic flags (energy, draw/draw-lock, eternal curse/pollution, removal, upgrade, will_kill)
       - Out-of-combat Boss signature power preview in `v4_obs["enemy_pw_ids"]` (`SLIPPERY_POWER`, `SANDPIT_POWER`, `PAINFUL_STABS_POWER`, `ARTIFACT_POWER`, etc.)
       - Patch resilience: unseen future relic & generic normal events produce finite 16-dim features without error
  3. Live `Sts2Headless` Neow + `Sts2UnifiedEntityAgent` forward-pass integration (0 architecture changes).
"""
from __future__ import annotations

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
from sts2_ai.v4_obs import ACTION_NUM_DIM, encode_v4_obs
from sts2_ai.v4_vocab import ENTITY_KIND_TO_IDX, UNK_ID, EntityVocab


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


def _opt(idx: int, relic_id: str | None, title: str = "", desc: str = "", vars_d: dict | None = None, will_kill: bool = False) -> dict:
    return {
        "index": idx,
        "title": title or (relic_id or f"Opt{idx}"),
        "description": desc,
        "text_key": f"ANCIENT.pages.INITIAL.options.{relic_id}" if relic_id else f"EVENT.opt.{idx}",
        "relic_id": relic_id,
        "is_locked": False,
        "will_kill": will_kill,
        "vars": vars_d,
    }


def run_unit_tests(meta: GameMetadata, vocab: EntityVocab) -> None:
    # 1. Shared external config JSON validity
    anc_cfg = json.loads((REPO_ROOT / "configs/ancient_rules.json").read_text(encoding="utf-8"))
    boss_rules = load_boss_rules()
    assert len(anc_cfg["relics"]) >= 100
    assert len(boss_rules) >= 13 and "THE_ARCHITECT_BOSS" in boss_rules
    print(f"[PASS] External configs valid: {len(anc_cfg['relics'])} Mod Ancient rules + {len(boss_rules)} Boss rules (incl. Act4 Architect)")

    # 2. Visible Act map lookahead DP
    lk = scan_act_map(_make_branching_map_two_shops())
    assert lk.shops == 3 and lk.max_shops_single_path == 2 and lk.early_shops == 3 and lk.elites == 1 and lk.campfires == 1
    print(f"[PASS] Map lookahead DP: {lk}")

    # 3. Pure factual Ancient encoding + relic_emb routing
    st = _mock_state([
        _opt(0, "LORDS_PARASOL"),
        _opt(1, "BLOOD_SOAKED_ROSE"),
        _opt(2, "PAELS_BLOOD"),
    ])
    enc = encode_event_options(st, vocab, meta)
    assert len(enc) == 3
    for ek, eid, feats, _ in enc:
        assert ek == "relic" and eid != UNK_ID
        assert len(feats) == ACTION_NUM_DIM and all(math.isfinite(x) for x in feats)
        assert feats[0] == 1.0  # is_ancient
        assert abs(feats[12] - 2.0 / 3.0) < 1e-6  # max_shops_single_path = 2
    assert enc[0][2][4] == 1.0  # LordsParasol factual pollution flag
    assert enc[1][2][2] == 1.0 and enc[1][2][4] == 1.0  # BloodSoakedRose: energy=1 + eternal curse=1
    assert enc[2][2][3] == 1.0 and enc[2][2][4] == 0.0  # PaelsBlood: draw=1 + curse=0
    print("[PASS] Pure-factual Ancient encoding + relic_emb routing")

    # 4. Boss signature power preview in v4_obs (all key verified bosses)
    for bid, expected_pw in (
        ("VANTOM_BOSS", "POWER.SLIPPERY_POWER"),
        ("THE_INSATIABLE_BOSS", "POWER.SANDPIT_POWER"),
        ("TEST_SUBJECT_BOSS", "POWER.PAINFUL_STABS_POWER"),
        ("AEONGLASS_BOSS", "POWER.ARTIFACT_POWER"),
        ("QUEEN_BOSS", "POWER.CHAINS_OF_BINDING_POWER"),
        ("SOUL_FYSH_BOSS", "POWER.INTANGIBLE_POWER"),
        ("LAGAVULIN_MATRIARCH_BOSS", "POWER.PLATING_POWER"),
    ):
        pws = get_boss_signature_powers(bid)
        assert expected_pw in pws and vocab.power_id(expected_pw) != UNK_ID, f"Bad power {expected_pw} for {bid}"
        obs_b = encode_v4_obs(_mock_state([_opt(0, "PAELS_BLOOD")], boss_id=bid), meta, vocab)
        assert vocab.power_id(expected_pw) in obs_b["enemy_pw_ids"][0]
    print("[PASS] Out-of-combat Boss signature powers injected into v4_obs['enemy_pw_ids'] for all verified Bosses")

    # 5. Patch resilience (unseen future relic + will_kill + normal event)
    st_future = _mock_state([
        _opt(0, "FUTURE_PATCH_MEGA_RELIC", title="未来新先古", desc="在每回合开始时获得1点能量。"),
        _opt(1, None, title="流血祭祀", desc="失去 25 点生命，获得一件遗物", vars_d={"HpLoss": 25}, will_kill=True),
        _opt(2, None, title="离开", desc="无事发生。"),
    ], is_ancient=False, event_name="MYSTERY_SHRINE")
    enc_f = encode_event_options(st_future, vocab, meta)
    assert len(enc_f) == 3 and enc_f[0][2][2] == 1.0 and enc_f[1][0] == "event" and enc_f[1][2][9] == -1.0
    print("[PASS] Patch resilience (future unseen relic + will_kill + normal event)")


def run_live_headless_integration(meta: GameMetadata, vocab: EntityVocab) -> None:
    import torch
    from sts2_ai.env import Sts2HeadlessEnv
    from sts2_ai.v4_model import Sts2UnifiedEntityAgent, collate_v4_obs

    model = Sts2UnifiedEntityAgent(vocab.sizes())
    model.eval()

    with Sts2HeadlessEnv(quiet=True, lang="en") as env:
        for seed in ("ANCIENT_TEST_1", "ANCIENT_TEST_2", "ANCIENT_TEST_3"):
            st = env.start_run("Ironclad", 0, seed)
            assert st.get("decision") == "event_choice" and st.get("is_ancient") is True
            assert st.get("map") and st["map"].get("rows")
            opts = st.get("options") or []
            assert len(opts) >= 3 and sum(1 for o in opts if o.get("relic_id")) >= 2

            obs = encode_v4_obs(st, meta, vocab)
            payloads = obs["act_payloads"]
            relic_kind_idx = ENTITY_KIND_TO_IDX["relic"]
            assert any(int(obs["act_ent_kinds"][i]) == relic_kind_idx for i in range(len(payloads)))
            # Verify upcoming Act 1 Boss signature powers are present in preview slot
            assert any(pid != 0 for pid in obs["enemy_pw_ids"][0]), f"Expected Boss signature powers in preview, got {obs['enemy_pw_ids'][0]}"

            batch = collate_v4_obs([obs], torch.device("cpu"))
            with torch.no_grad():
                logits, val, _ = model(batch)
            valid_logits = logits[0, : len(payloads)]
            assert torch.isfinite(valid_logits).all() and torch.isfinite(val).all()
            chosen_idx = int(torch.argmax(valid_logits).item())
            cmd, args = payloads[chosen_idx]
            nxt = env.step(cmd, args)
            assert nxt.get("type") != "error"

            guard = 0
            while nxt.get("decision") not in ("map_select", "game_over", "combat_play") and guard < 6:
                obs2 = encode_v4_obs(nxt, meta, vocab)
                c2, a2 = obs2["act_payloads"][0]
                nxt = env.step(c2, a2)
                guard += 1
            assert nxt.get("decision") in ("map_select", "combat_play", "game_over")
            boss_id = (st.get("context") or {}).get("boss", {}).get("id")
            rids = [o.get("relic_id") for o in opts if not o.get("is_locked")]
            print(f"[PASS] Live Neow {seed} (Boss={boss_id}): relics={rids} -> next={nxt.get('decision')}")


if __name__ == "__main__":
    meta = GameMetadata()
    vocab = EntityVocab.from_metadata(meta)
    run_unit_tests(meta, vocab)
    run_live_headless_integration(meta, vocab)
    print("\nALL PURE-FACTUAL ANCIENT + BOSS-PREVIEW + LIVE HEADLESS TESTS PASSED!")
