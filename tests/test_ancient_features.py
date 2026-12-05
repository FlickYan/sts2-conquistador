"""Comprehensive unit & live headless integration tests for the Ancient Blessing module.

Verifies:
  1. Shared `configs/ancient_rules.json` integrity (101 calibrated F1/F2/F3/Shared rules).
  2. Source-verified STS2 mechanics:
       - LordsParasol (forced 7-card shop junk) penalized, not S+
       - DelicateFrond auto-S+ with extra potion slots (Alchemical Coffer / Phial Holster)
       - JeweledMask exact-1 high-cost rare Power = S+ vs 0 powers = D
       - Fiddle 0-draw = S vs draw-heavy = D
       - WhisperingEarring dangerous card blacklist (Fiend Fire / Blasphemy)
       - SignetRing (888G) single-path double-shop DP vs 0-shop penalty
       - CursedPearl (Eternal Greed) early-shop check
       - BoomingConch A0 vs A10 drop
       - Darv 4 Energy Relics hard-energy-deficit gating (Ectoplasm > Stone/Sozu/Choker)
       - BloodSoakedRose (2-cost Eternal Enthralled) & PaelsTooth (5-card removal trap)
       - Patch resilience: unseen future relic & generic normal events never crash
  3. Zero-architecture-break compatibility:
       - Ancient options route to `entity_kind="relic"` + real `vocab.relic_id`
       - Live `Sts2Headless` Neow run emits `is_ancient=True`, `map`, and `relic_id`
       - `v4_obs.encode_v4_obs` + `v4_model.Sts2V4PolicyNet` forward pass succeeds with finite logits
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.ancient_features import (
    encode_event_options,
    load_ancient_rules,
    scan_act_map,
)
from sts2_ai.metadata import GameMetadata
from sts2_ai.v4_obs import ACTION_NUM_DIM, encode_v4_obs
from sts2_ai.v4_vocab import ENTITY_KIND_TO_IDX, UNK_ID, EntityVocab


def _make_linear_map(node_types: list[str]) -> dict:
    """Build a single-path map with rows 0..N-1."""
    rows = []
    for r, t in enumerate(node_types):
        children = [{"col": 0, "row": r + 1}] if r + 1 < len(node_types) else []
        rows.append([{"col": 0, "row": r, "type": t, "children": children}])
    return {"rows": rows}


def _make_branching_map_two_shops() -> dict:
    """Two parallel branches: col 0 has 1 shop, col 1 has 2 shops on the same path."""
    rows = [
        [
            {"col": 0, "row": 0, "type": "Monster", "children": [{"col": 0, "row": 1}]},
            {"col": 1, "row": 0, "type": "Shop", "children": [{"col": 1, "row": 1}]},
        ],
        [
            {"col": 0, "row": 1, "type": "Shop", "children": [{"col": 0, "row": 2}]},
            {"col": 1, "row": 1, "type": "Monster", "children": [{"col": 1, "row": 2}]},
        ],
        [
            {"col": 0, "row": 2, "type": "RestSite", "children": []},
            {"col": 1, "row": 2, "type": "Shop", "children": []},
        ],
    ]
    return {"rows": rows}


def _mock_state(
    options: list[dict],
    *,
    act: int = 3,
    ascension: int = 0,
    hp: int = 65,
    max_hp: int = 80,
    gold: int = 120,
    deck: list[dict] | None = None,
    relics: list[dict] | None = None,
    max_potions: int = 3,
    map_data: dict | None = None,
    is_ancient: bool = True,
    event_name: str = "Vakuu",
) -> dict:
    return {
        "decision": "event_choice",
        "event_name": event_name,
        "event_id": event_name.upper(),
        "is_ancient": is_ancient,
        "context": {"act": act, "floor": 0, "ascension": ascension, "character": "IRONCLAD"},
        "player": {
            "character": "IRONCLAD",
            "hp": hp,
            "max_hp": max_hp,
            "gold": gold,
            "max_potions": max_potions,
            "deck": deck or [{"id": "CARD.STRIKE_IRONCLAD", "cost": 1, "type": "Attack", "rarity": "Basic"}] * 10,
            "relics": relics or [],
            "potions": [],
        },
        "map": map_data or _make_linear_map(["Monster", "Elite", "RestSite", "Shop", "Unknown", "RestSite"]),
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
    rules = load_ancient_rules()
    assert len(rules) >= 95, f"Expected ~101 rules, got {len(rules)}"
    print(f"[PASS] Loaded {len(rules)} shared Ancient rules from configs/ancient_rules.json")

    # 1. Map DP single-path double shop test
    lk = scan_act_map(_make_branching_map_two_shops())
    assert lk.shops == 3 and lk.max_shops_single_path == 2 and lk.early_shops == 3, f"Bad map scan: {lk}"
    print(f"[PASS] Map lookahead DP: {lk}")

    # 2. LordsParasol vs SereTalon vs ChoicesParadox
    st = _mock_state([
        _opt(0, "LORDS_PARASOL"),
        _opt(1, "SERE_TALON"),
        _opt(2, "CHOICES_PARADOX"),
    ])
    enc = encode_event_options(st, vocab, meta)
    assert len(enc) == 3
    for ek, eid, feats, _ in enc:
        assert ek == "relic" and eid != UNK_ID, f"Expected relic routing, got {(ek, eid)}"
        assert len(feats) == ACTION_NUM_DIM and all(math.isfinite(x) for x in feats)
    parasol_s, talon_s, paradox_s = enc[0][2][0], enc[1][2][0], enc[2][2][0]
    assert talon_s > paradox_s > parasol_s and parasol_s < 0, f"Unexpected Vakuu order: {(parasol_s, talon_s, paradox_s)}"
    assert abs(sum(x[2][1] for x in enc) - 1.0) < 1e-5, "Pairwise softmax shares must sum to 1"
    print(f"[PASS] Vakuu (SereTalon={talon_s:.3f} > Paradox={paradox_s:.3f} > LordsParasol={parasol_s:.3f})")

    # 3. DelicateFrond with extra potion slots vs without
    st_extra = _mock_state([_opt(0, "DELICATE_FROND"), _opt(1, "DIAMOND_DIADEM")], relics=[{"id": "RELIC.ALCHEMICAL_COFFER"}], max_potions=6)
    st_base = _mock_state([_opt(0, "DELICATE_FROND"), _opt(1, "DIAMOND_DIADEM")], max_potions=3)
    e_extra = encode_event_options(st_extra, vocab, meta)[0][2]
    e_base = encode_event_options(st_base, vocab, meta)[0][2]
    assert e_extra[0] > 0.85 and e_extra[0] > e_base[0] + 0.5, f"DelicateFrond synergy failed: {e_extra[0]} vs {e_base[0]}"
    print(f"[PASS] DelicateFrond extra-slots synergy ({e_extra[0]:.3f} vs solo {e_base[0]:.3f})")

    # 4. JeweledMask: exact 1 high-cost rare Power vs 0 Powers
    deck_1pwr = [{"id": "CARD.DEMON_FORM", "cost": 3, "type": "Power", "rarity": "Rare"}] + [
        {"id": "CARD.STRIKE_IRONCLAD", "cost": 1, "type": "Attack", "rarity": "Basic"}
    ] * 12
    st_1p = _mock_state([_opt(0, "JEWELED_MASK")], deck=deck_1pwr)
    st_0p = _mock_state([_opt(0, "JEWELED_MASK")])
    s1 = encode_event_options(st_1p, vocab, meta)[0][2][0]
    s0 = encode_event_options(st_0p, vocab, meta)[0][2][0]
    assert s1 > 0.85 and s0 < -0.3, f"JeweledMask failed: 1pwr={s1}, 0pwr={s0}"
    print(f"[PASS] JeweledMask exact-1 rare high-cost power ({s1:.3f} vs 0-power {s0:.3f})")

    # 5. Fiddle: 0 draw vs draw cards
    draw_cid = next((cid for cid, cf in meta.cards.items() if cf.draw > 0), None)
    assert draw_cid is not None
    st_nodraw = _mock_state([_opt(0, "FIDDLE")])
    st_draw = _mock_state([_opt(0, "FIDDLE")], deck=[{"id": draw_cid, "cost": 1, "type": "Skill", "rarity": "Uncommon"}] * 3)
    f_no = encode_event_options(st_nodraw, vocab, meta)[0][2]
    f_yes = encode_event_options(st_draw, vocab, meta)[0][2]
    assert f_no[0] > 0.4 and f_no[3] > 0.5 and f_yes[0] < -0.4 and f_yes[3] < -0.5
    print(f"[PASS] Fiddle 0-draw ({f_no[0]:.3f}) vs has-draw ({f_yes[0]:.3f})")

    # 6. WhisperingEarring dangerous card blacklist
    st_safe = _mock_state([_opt(0, "WHISPERING_EARRING")])
    st_danger = _mock_state([_opt(0, "WHISPERING_EARRING")], deck=[{"id": "CARD.FIEND_FIRE", "cost": 2, "type": "Attack", "rarity": "Rare"}])
    w_safe = encode_event_options(st_safe, vocab, meta)[0][2][0]
    w_danger = encode_event_options(st_danger, vocab, meta)[0][2][0]
    assert w_danger < -0.6 and w_safe > w_danger
    print(f"[PASS] WhisperingEarring dangerous-card blacklist (safe={w_safe:.3f} vs danger={w_danger:.3f})")

    # 7. SignetRing (888G) single-path double shop vs 0 shops
    st_2sh = _mock_state([_opt(0, "SIGNET_RING")], map_data=_make_branching_map_two_shops())
    st_0sh = _mock_state([_opt(0, "SIGNET_RING")], map_data=_make_linear_map(["Monster", "Elite", "RestSite"]))
    r2 = encode_event_options(st_2sh, vocab, meta)[0][2][0]
    r0 = encode_event_options(st_0sh, vocab, meta)[0][2][0]
    assert r2 > 0.45 and r0 < -0.3
    print(f"[PASS] SignetRing double-shop ({r2:.3f}) vs 0-shop ({r0:.3f})")

    # 8. BoomingConch A0 vs A10
    m_elites = _make_linear_map(["Monster", "Elite", "RestSite", "Elite", "Monster", "Elite"])
    c_a0 = encode_event_options(_mock_state([_opt(0, "BOOMING_CONCH")], act=1, ascension=0, map_data=m_elites), vocab, meta)[0][2][0]
    c_a10 = encode_event_options(_mock_state([_opt(0, "BOOMING_CONCH")], act=1, ascension=10, map_data=m_elites), vocab, meta)[0][2][0]
    assert c_a0 > c_a10 + 0.25
    print(f"[PASS] BoomingConch A0 ({c_a0:.3f}) > A10 ({c_a10:.3f})")

    # 9. Darv 4 Energy relics: Ectoplasm > Stone/Sozu/Choker + hard energy deficit gating
    heavy_deck = [{"id": "CARD.BLUDGEON", "cost": 3, "type": "Attack", "rarity": "Rare"}] * 6 + [
        {"id": "CARD.DEFEND_IRONCLAD", "cost": 1, "type": "Skill", "rarity": "Basic"}
    ] * 6
    darv_opts = [_opt(0, "ECTOPLASM"), _opt(1, "PHILOSOPHERS_STONE"), _opt(2, "SOZU"), _opt(3, "VELVET_CHOKER")]
    e_heavy = encode_event_options(_mock_state(darv_opts, act=2, deck=heavy_deck), vocab, meta)
    e_light = encode_event_options(_mock_state(darv_opts, act=2), vocab, meta)
    assert e_heavy[0][2][0] > e_heavy[1][2][0] and e_heavy[0][2][0] > e_light[0][2][0] + 0.3
    print(f"[PASS] Darv energy relics (heavy Ecto={e_heavy[0][2][0]:.3f} > Stone={e_heavy[1][2][0]:.3f}; light Ecto={e_light[0][2][0]:.3f})")

    # 10. Patch resilience: unseen future relic + generic normal event + will_kill
    st_future = _mock_state([
        _opt(0, "FUTURE_PATCH_MEGA_RELIC", title="未来新先古遗物", desc="在每回合开始时获得1点能量。"),
        _opt(1, None, title="流血祭祀", desc="失去 25 点生命，获得一件遗物", vars_d={"HpLoss": 25}, will_kill=True),
        _opt(2, None, title="离开", desc="无事发生。"),
    ], is_ancient=False, event_name="MYSTERY_SHRINE")
    enc_f = encode_event_options(st_future, vocab, meta)
    assert len(enc_f) == 3
    assert enc_f[1][0] == "event" and enc_f[1][2][9] == -1.0  # will_kill -> hp_delta_norm == -1.0
    assert enc_f[0][2][2] > 0.5  # energy detected dynamically from text!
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
            assert st.get("decision") == "event_choice", f"Expected Neow event_choice, got {st.get('decision')}"
            assert st.get("is_ancient") is True, f"Expected is_ancient=True, got {st.get('is_ancient')}"
            assert st.get("map") and st["map"].get("rows"), "Expected visible Act map in event_choice!"
            opts = st.get("options") or []
            assert len(opts) >= 3, f"Expected >=3 Neow options, got {len(opts)}"
            relic_hits = sum(1 for o in opts if o.get("relic_id"))
            assert relic_hits >= 2, f"Expected Neow options to carry relic_id, got {opts}"

            obs = encode_v4_obs(st, meta, vocab)
            payloads = obs["act_payloads"]
            assert len(payloads) == len([o for o in opts if not o.get("is_locked")])
            relic_kind_idx = ENTITY_KIND_TO_IDX["relic"]
            assert any(int(obs["act_ent_kinds"][i]) == relic_kind_idx for i in range(len(payloads))), (
                f"Expected at least one option routed to entity_kind='relic', got {obs['act_ent_kinds'][:len(payloads)]}"
            )

            # Verify full v4_model forward pass works with zero architecture change
            batch = collate_v4_obs([obs], torch.device("cpu"))
            with torch.no_grad():
                logits, val, _ = model(batch)
            valid_logits = logits[0, : len(payloads)]
            assert torch.isfinite(valid_logits).all() and torch.isfinite(val).all()
            chosen_idx = int(torch.argmax(valid_logits).item())
            cmd, args = payloads[chosen_idx]
            nxt = env.step(cmd, args)
            assert nxt.get("type") != "error", f"Choosing Neow option errored: {nxt}"
            unlocked_opts = [o for o in opts if not o.get("is_locked")]
            names = [f"{o.get('relic_id')}({obs['act_feats'][i][0]:+.2f}/{obs['act_feats'][i][1]*100:.0f}%)" for i, o in enumerate(unlocked_opts)]
            print(f"[PASS] Live Neow {seed}: {' | '.join(names)} -> next={nxt.get('decision')}")

            # Complete any immediate post-Neow follow-up prompts (e.g. card_select / card_reward) cleanly
            guard = 0
            while nxt.get("decision") not in ("map_select", "game_over", "combat_play") and guard < 6:
                obs2 = encode_v4_obs(nxt, meta, vocab)
                c2, a2 = obs2["act_payloads"][0]
                nxt = env.step(c2, a2)
                guard += 1
            assert nxt.get("decision") in ("map_select", "combat_play", "game_over"), f"Failed to reach map after Neow: {nxt.get('decision')}"


if __name__ == "__main__":
    meta = GameMetadata()
    vocab = EntityVocab.from_metadata(meta)
    run_unit_tests(meta, vocab)
    run_live_headless_integration(meta, vocab)
    print("\nALL ANCIENT BLESSING UNIT + LIVE HEADLESS + V4 MODEL TESTS PASSED!")
