"""Unified End-to-End Observation & Candidate-Action Encoder for v4 Entity Transformer PPO.

Strictly No-SL:
  - Uses ONLY human-visible state exposed behind Sts2Headless's Information Barrier.
  - Draw pile in combat is canonically unordered; NEVER reads RNG or card order.
  - Encodes EVERY STS2 decision type (combat_play, card_reward, map_select, rest_site,
    shop, event_choice, card_select, reward_screen) into ONE unified fixed-shape tensor
    dict + exact legal candidate action list (1..64).
"""
from __future__ import annotations

from itertools import combinations
from typing import Any

from .features import CARD_FEAT_DIM, encode_card
from .metadata import GameMetadata
from .potions import profile_potion, should_drink_out_of_combat
from .v4_vocab import (
    ACTION_TYPE_TO_IDX,
    CHAR_TO_IDX,
    DECISION_TO_IDX,
    ENTITY_KIND_TO_IDX,
    PAD_ID,
    EntityVocab,
)

MAX_CARDS = 56
MAX_ENEMIES = 5
MAX_ENEMY_POWERS = 4
MAX_PLAYER_POWERS = 12
MAX_RELICS = 24
MAX_POTIONS = 5
MAX_ACTIONS = 64

GLOBAL_NUM_DIM = 44
CARD_NUM_DIM = CARD_FEAT_DIM + 6  # 34 (+can_play, live_cost, live_dmg, live_blk, has_enchant, ench_amt)
ENEMY_NUM_DIM = 12
RELIC_NUM_DIM = 4
POTION_NUM_DIM = 8
ACTION_NUM_DIM = 16

MAP_NODE_TYPES = ("Monster", "Elite", "RestSite", "Shop", "Treasure", "Unknown", "Boss")
MAP_NODE_TO_IDX = {t: i for i, t in enumerate(MAP_NODE_TYPES)}

# Multi-unit Boss Encounter -> Monster IDs (all single-unit bosses auto-map via MONSTER.<KEY>)
BOSS_ENCOUNTER_MONSTERS: dict[str, tuple[str, ...]] = {
    "THE_KIN_BOSS": ("MONSTER.KIN_PRIEST", "MONSTER.KIN_FOLLOWER"),
    "KAISER_CRAB_BOSS": ("MONSTER.CRUSHER", "MONSTER.ROCKET"),
}


def _boss_encounter_monster_ids(boss_entry: str | None) -> list[str]:
    if not boss_entry:
        return []
    key = str(boss_entry).upper().replace("ENCOUNTER.", "")
    if key in BOSS_ENCOUNTER_MONSTERS:
        return list(BOSS_ENCOUNTER_MONSTERS[key])
    mkey = key[:-5] if key.endswith("_BOSS") else key
    return [f"MONSTER.{mkey}"] if mkey else []


def _enemy_intent_vals(enemy: dict[str, Any]) -> tuple[float, float, float]:
    dmg = 0.0
    hits = 0.0
    non_atk = 0.0
    for intent in enemy.get("intents") or []:
        if "total_damage" in intent:
            dmg += float(intent["total_damage"])
            hits += float(intent.get("hits", 1))
        elif "damage" in intent:
            h = float(intent.get("hits", 1))
            dmg += float(intent["damage"]) * h
            hits += h
        else:
            non_atk = 1.0
    return dmg, hits, non_atk


def _power_amt(powers: list[dict[str, Any]] | None, exact_key: str) -> float:
    e1 = f"POWER.{exact_key}_POWER"
    e2 = f"POWER.{exact_key}"
    for pw in powers or []:
        pid = str(pw.get("id") or "").upper()
        if pid == e1 or pid == e2 or pid.endswith(f".{exact_key}_POWER"):
            return float(pw.get("amount", 0))
    return 0.0


def _map_branch_counts(map_data: dict[str, Any], start_coord: tuple[int, int]) -> tuple[float, float, float, float]:
    """Count reachable (elites, rests, shops, treasures) from `start_coord` on the visible Act map."""
    nodes: dict[tuple[int, int], dict[str, Any]] = {}
    for row_nodes in map_data.get("rows") or []:
        if isinstance(row_nodes, list):
            for n in row_nodes:
                nodes[(int(n["col"]), int(n["row"]))] = n
    visited: set[tuple[int, int]] = set()
    stack = [start_coord]
    elites = rests = shops = treas = 0
    while stack:
        c = stack.pop()
        if c in visited:
            continue
        visited.add(c)
        nd = nodes.get(c)
        if not nd:
            continue
        t = str(nd.get("type", ""))
        if t == "Elite":
            elites += 1
        elif t == "RestSite":
            rests += 1
        elif t == "Shop":
            shops += 1
        elif t == "Treasure":
            treas += 1
        for ch in nd.get("children") or []:
            stack.append((int(ch["col"]), int(ch["row"])))
    return min(elites, 6) / 6.0, min(rests, 6) / 6.0, min(shops, 4) / 4.0, min(treas, 2) / 2.0


def _encode_card_slot(c: dict[str, Any], meta: GameMetadata, energy: int, in_hand: bool) -> list[float]:
    base_f = encode_card(c, meta)
    stats = c.get("stats") or {}
    live_cost = float(c.get("cost", c.get("card_cost", 1)))
    live_dmg = float(stats.get("calculateddamage") or stats.get("damage") or 0)
    live_blk = float(stats.get("calculatedblock") or stats.get("block") or 0)
    can_play = 1.0 if (in_hand and c.get("can_play") and int(c.get("cost", 0)) <= energy) else 0.0
    has_ench = 1.0 if c.get("enchantment") else 0.0
    ench_amt = min(float(c.get("enchantment_amount", 0) or 0), 10.0) / 10.0 if has_ench > 0.5 else 0.0
    return base_f + [
        can_play,
        min(max(live_cost, 0.0), 5.0) / 5.0,
        min(live_dmg, 40.0) / 40.0,
        min(live_blk, 40.0) / 40.0,
        has_ench,
        ench_amt,
    ]


def _make_action_row(
    action_type: str,
    ent_kind: str,
    ent_id: int,
    tgt_id: int,
    feats: list[float],
) -> tuple[int, int, int, int, list[float]]:
    f = (feats + [0.0] * ACTION_NUM_DIM)[:ACTION_NUM_DIM]
    return (
        ACTION_TYPE_TO_IDX[action_type],
        ENTITY_KIND_TO_IDX[ent_kind],
        int(ent_id),
        int(tgt_id),
        f,
    )


def build_candidate_actions(
    state: dict[str, Any],
    meta: GameMetadata,
    vocab: EntityVocab,
) -> tuple[list[tuple[int, int, int, int, list[float]]], list[tuple[str, dict[str, Any] | None]]]:
    """Build exact legal candidate action tokens & protocol payloads for ANY STS2 decision."""
    dec = str(state.get("decision") or "other")
    p = state.get("player") or {}
    gold = int(p.get("gold", 0))
    hp = int(p.get("hp", 50))
    max_hp = max(1, int(p.get("max_hp", 80)))
    hp_ratio = hp / max_hp

    rows: list[tuple[int, int, int, int, list[float]]] = []
    payloads: list[tuple[str, dict[str, Any] | None]] = []

    def add(row: tuple[int, int, int, int, list[float]], cmd: str, args: dict[str, Any] | None) -> None:
        if len(rows) < MAX_ACTIONS:
            rows.append(row)
            payloads.append((cmd, args))

    if dec == "combat_play":
        energy = int(state.get("energy", 0))
        hand = state.get("hand") or []
        enemies = [e for e in (state.get("enemies") or []) if int(e.get("hp", 0)) > 0]
        potions = p.get("potions") or []

        # 0: end_turn is always legal (include playable-card & unblocked incoming/lethal awareness in slots 1..3)
        p_blk = float(p.get("block", 0))
        tot_inc = sum(_enemy_intent_vals(e)[0] for e in enemies[:MAX_ENEMIES])
        unblk_inc = max(0.0, tot_inc - p_blk)
        has_playable = 1.0 if any(
            c.get("can_play") and ((bool(meta.get_card(str(c.get("id") or "")).is_x_cost) if meta.get_card(str(c.get("id") or "")) else False) or int(c.get("cost", 0)) <= energy)
            for c in hand
        ) else 0.0
        et_feats = [
            min(energy, 6) / 6.0,
            has_playable,
            min(unblk_inc, 60.0) / 60.0,
            1.0 if unblk_inc >= float(hp) else 0.0,
        ]
        add(_make_action_row("end_turn", "none", PAD_ID, PAD_ID, et_feats), "end_turn", None)

        # Playable hand cards x legal targets
        for c in hand:
            if not c.get("can_play"):
                continue
            cost = int(c.get("cost", 0))
            cid = str(c.get("id") or "")
            cf = meta.get_card(cid)
            is_x = bool(cf.is_x_cost) if cf else False
            if not is_x and cost > energy:
                continue
            cid_idx = vocab.card_id(cid)
            stats = c.get("stats") or {}
            live_blk = float(stats.get("calculatedblock") or stats.get("block") or 0)
            live_dmg_base = float(stats.get("calculateddamage") or stats.get("damage") or 0)
            dbt = {int(r["target_index"]): float(r.get("total_damage", r.get("damage", 0))) for r in (c.get("damage_by_target") or [])}
            ttype = str(c.get("target_type", "Self"))

            if ttype == "AnyEnemy":
                if not enemies:
                    continue
                for e in enemies[:MAX_ENEMIES]:
                    eidx = int(e["index"])
                    ehp = float(e.get("hp", 1))
                    eblk = float(e.get("block", 0))
                    edmg = dbt.get(eidx, live_dmg_base)
                    inc_d, _, _ = _enemy_intent_vals(e)
                    kill = 1.0 if edmg >= (ehp + eblk) else 0.0
                    feats = [
                        min(max(cost, 0), 5) / 5.0,
                        min(edmg, 40.0) / 40.0,
                        kill,
                        min(live_blk, 40.0) / 40.0,
                        (cf.draw / 5.0) if cf else 0.0,
                        (cf.energy_gain / 3.0) if cf else 0.0,
                        1.0 if (cf and cf.card_type == "Power") else 0.0,
                        1.0 if (cf and cf.is_aoe) else 0.0,
                        1.0 if (cf and cf.applies_vulnerable) else 0.0,
                        1.0 if (cf and cf.applies_weak) else 0.0,
                        1.0 if (cf and cf.exhausts) else 0.0,
                        1.0 if c.get("upgraded") else 0.0,
                        ehp / max(1.0, float(e.get("max_hp", ehp))),
                        min(ehp + eblk, 200.0) / 200.0,
                        min(inc_d, 60.0) / 60.0,
                        1.0 if _power_amt(e.get("powers"), "VULNERABLE") > 0 else 0.0,
                    ]
                    add(
                        _make_action_row("play_card", "card", cid_idx, vocab.monster_id(e.get("id")), feats),
                        "play_card",
                        {"card_index": int(c["index"]), "target_index": eidx},
                    )
            else:
                feats = [
                    min(max(cost, 0), 5) / 5.0,
                    min(live_dmg_base, 40.0) / 40.0,
                    0.0,
                    min(live_blk, 40.0) / 40.0,
                    (cf.draw / 5.0) if cf else 0.0,
                    (cf.energy_gain / 3.0) if cf else 0.0,
                    1.0 if (cf and cf.card_type == "Power") else 0.0,
                    1.0 if (cf and cf.is_aoe) else 0.0,
                    1.0 if (cf and cf.applies_vulnerable) else 0.0,
                    1.0 if (cf and cf.applies_weak) else 0.0,
                    1.0 if (cf and cf.exhausts) else 0.0,
                    1.0 if c.get("upgraded") else 0.0,
                ]
                add(
                    _make_action_row("play_card", "card", cid_idx, PAD_ID, feats),
                    "play_card",
                    {"card_index": int(c["index"])},
                )

        # Usable potions
        for pot in potions[:MAX_POTIONS]:
            pid_str = str(pot.get("id") or "")
            prof = profile_potion(pid_str, meta, pot)
            if prof.usage not in ("CombatOnly", "AnyTime") or prof.is_revive:
                continue
            pid_idx = vocab.potion_id(pid_str)
            p_feats_base = [
                min(prof.tier_value, 12.0) / 12.0,
                min(float(prof.damage), 40.0) / 40.0,
                1.0 if prof.is_aoe_damage else 0.0,
                min(float(prof.block), 30.0) / 30.0,
                min(float(prof.strength), 5.0) / 5.0,
                min(float(prof.energy), 3.0) / 3.0,
                min(float(prof.draw), 5.0) / 5.0,
                min(prof.utility_combat_value, 85.0) / 85.0,
            ]
            if prof.target_type == "AnyEnemy":
                if not enemies:
                    continue
                for e in enemies[:MAX_ENEMIES]:
                    ehp = float(e.get("hp", 1))
                    eblk = float(e.get("block", 0))
                    kill = 1.0 if prof.damage >= (ehp + eblk) else 0.0
                    add(
                        _make_action_row(
                            "use_potion", "potion", pid_idx, vocab.monster_id(e.get("id")),
                            p_feats_base + [kill, ehp / max(1.0, float(e.get("max_hp", ehp)))],
                        ),
                        "use_potion",
                        {"potion_index": int(pot["index"]), "target_index": int(e["index"])},
                    )
            else:
                add(
                    _make_action_row("use_potion", "potion", pid_idx, PAD_ID, p_feats_base),
                    "use_potion",
                    {"potion_index": int(pot["index"])},
                )

    elif dec == "card_reward":
        cards = state.get("cards") or []
        for idx, c in enumerate(cards):
            cid = str(c.get("id") or "")
            cf = meta.get_card(cid)
            cv = encode_card(c, meta)
            # Pack key 16 card stats into action feats
            feats = cv[:16]
            add(
                _make_action_row("select_card_reward", "card", vocab.card_id(cid), PAD_ID, feats),
                "select_card_reward",
                {"card_index": int(c.get("index", idx))},
            )
        if state.get("can_skip", True) or not rows:
            add(
                _make_action_row("skip_card_reward", "none", PAD_ID, PAD_ID, [len(p.get("deck") or []) / 40.0]),
                "skip_card_reward",
                None,
            )

    elif dec == "map_select":
        choices = state.get("choices") or []
        map_data = state.get("map") or {}
        for ch in choices:
            col, row_i = int(ch["col"]), int(ch["row"])
            ntype = str(ch.get("type", "Monster"))
            oh = [1.0 if ntype == t else 0.0 for t in MAP_NODE_TYPES]
            el_c, rs_c, sh_c, tr_c = _map_branch_counts(map_data, (col, row_i))
            feats = oh + [row_i / 17.0, col / 7.0, el_c, rs_c, sh_c, tr_c, hp_ratio, min(gold, 500) / 500.0]
            add(
                _make_action_row("select_map_node", "map_node", MAP_NODE_TO_IDX.get(ntype, 0), PAD_ID, feats),
                "select_map_node",
                {"col": col, "row": row_i},
            )
        # Allow drinking beneficial AnyTime potions (e.g. Blood Potion / Fruit Juice) before entering rooms
        for pot in (p.get("potions") or [])[:MAX_POTIONS]:
            pid_str = str(pot.get("id") or "")
            prof = profile_potion(pid_str, meta, pot)
            if prof.usage == "AnyTime" and not prof.is_revive and (prof.is_max_hp or (prof.heal_pct_or_flat > 0 and hp < max_hp)):
                p_feats = [min(prof.tier_value, 12.0) / 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, min(prof.utility_combat_value, 85.0) / 85.0, hp_ratio]
                add(
                    _make_action_row("use_potion", "potion", vocab.potion_id(pid_str), PAD_ID, p_feats),
                    "use_potion",
                    {"potion_index": int(pot["index"])},
                )

    elif dec == "rest_site":
        opts = [o for o in (state.get("options") or []) if o.get("is_enabled", True)]
        for o in opts:
            oid = str(o.get("option_id") or "").upper()
            feats = [
                1.0 if oid == "HEAL" else 0.0,
                1.0 if oid == "SMITH" else 0.0,
                1.0 if oid not in ("HEAL", "SMITH") else 0.0,
                hp_ratio,
                (max_hp - hp) / max_hp,
            ]
            add(
                _make_action_row("rest_option", "rest_opt", int(o["index"]), PAD_ID, feats),
                "choose_option",
                {"option_index": int(o["index"])},
            )
        # Allow drinking Blood Potion / Fruit Juice at campfire before choosing SMITH vs HEAL
        for pot in (p.get("potions") or [])[:MAX_POTIONS]:
            pid_str = str(pot.get("id") or "")
            prof = profile_potion(pid_str, meta, pot)
            if prof.usage == "AnyTime" and not prof.is_revive and (prof.is_max_hp or (prof.heal_pct_or_flat > 0 and hp < max_hp)):
                p_feats = [min(prof.tier_value, 12.0) / 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, min(prof.utility_combat_value, 85.0) / 85.0, hp_ratio]
                add(
                    _make_action_row("use_potion", "potion", vocab.potion_id(pid_str), PAD_ID, p_feats),
                    "use_potion",
                    {"potion_index": int(pot["index"])},
                )
        if not rows:
            add(_make_action_row("leave_room", "none", PAD_ID, PAD_ID, []), "leave_room", None)

    elif dec == "shop":
        # Always allow leaving shop
        add(_make_action_row("leave_room", "none", PAD_ID, PAD_ID, [min(gold, 600) / 600.0]), "leave_room", None)

        # Card removal (explicit STS2 >=175G / >=200G cost flags!)
        rem_cost = state.get("card_removal_cost")
        deck = p.get("deck") or []
        if rem_cost is not None and gold >= int(rem_cost) and len(deck) > 5:
            rc = int(rem_cost)
            n_curses = sum(1 for c in deck if c.get("type") == "Curse" and c.get("id") != "CARD.ASCENDERS_BANE")
            feats = [
                min(rc, 300) / 300.0,
                rc / max(1.0, float(gold)),
                1.0 if rc <= 100 else 0.0,
                1.0 if rc >= 175 else 0.0,
                1.0 if rc >= 200 else 0.0,
                min(n_curses, 4) / 4.0,
                len(deck) / 40.0,
            ]
            add(_make_action_row("remove_card", "none", PAD_ID, PAD_ID, feats), "remove_card", None)

        for c in state.get("cards") or []:
            if not c.get("is_stocked") or int(c.get("cost", 9999)) > gold:
                continue
            cost = int(c["cost"])
            cv = encode_card(c, meta)
            feats = [min(cost, 300) / 300.0, cost / max(1.0, float(gold)), 1.0 if c.get("on_sale") else 0.0] + cv[:13]
            add(
                _make_action_row("buy_card", "card", vocab.card_id(c.get("id")), PAD_ID, feats),
                "buy_card",
                {"card_index": int(c["index"])},
            )

        for r in state.get("relics") or []:
            if not r.get("is_stocked") or int(r.get("cost", 9999)) > gold:
                continue
            cost = int(r["cost"])
            feats = [min(cost, 400) / 400.0, cost / max(1.0, float(gold))]
            add(
                _make_action_row("buy_relic", "relic", vocab.relic_id(r.get("id")), PAD_ID, feats),
                "buy_relic",
                {"relic_index": int(r["index"])},
            )

        max_pots = int(p.get("max_potions", 2))
        if len(p.get("potions") or []) < max_pots:
            for pot in state.get("potions") or []:
                if not pot.get("is_stocked") or int(pot.get("cost", 9999)) > gold:
                    continue
                cost = int(pot["cost"])
                prof = profile_potion(str(pot.get("id") or ""), meta, pot)
                feats = [min(cost, 150) / 150.0, cost / max(1.0, float(gold)), min(prof.tier_value, 12.0) / 12.0]
                add(
                    _make_action_row("buy_potion", "potion", vocab.potion_id(pot.get("id")), PAD_ID, feats),
                    "buy_potion",
                    {"potion_index": int(pot["index"])},
                )

    elif dec == "event_choice":
        ev_id = vocab.event_id(state.get("event_name") or state.get("event_id") or "")
        opts = [o for o in (state.get("options") or []) if not o.get("is_locked")]
        for o in opts:
            desc = (str(o.get("title") or "") + " " + str(o.get("description") or "")).lower()
            feats = [
                int(o["index"]) / 5.0,
                1.0 if ("curse" in desc or "诅咒" in desc) else 0.0,
                1.0 if ("relic" in desc or "遗物" in desc) else 0.0,
                1.0 if ("upgrade" in desc or "升级" in desc) else 0.0,
                1.0 if ("remove" in desc or "移除" in desc) else 0.0,
                1.0 if ("heal" in desc or "回复" in desc) else 0.0,
                1.0 if ("gold" in desc or "金币" in desc) else 0.0,
                1.0 if ("lose" in desc or "damage" in desc or "失去" in desc) else 0.0,
                1.0 if ("card" in desc or "牌" in desc) else 0.0,
                1.0 if ("potion" in desc or "药水" in desc) else 0.0,
                hp_ratio,
                min(gold, 500) / 500.0,
                1.0 if ("max hp" in desc or "最大生命" in desc) else 0.0,
                1.0 if ("transform" in desc or "变化" in desc) else 0.0,
                1.0 if ("enchant" in desc or "附魔" in desc) else 0.0,
                1.0 if ("duplicate" in desc or "copy" in desc or "复制" in desc) else 0.0,
            ]
            add(
                _make_action_row("event_option", "event", ev_id, PAD_ID, feats),
                "choose_option",
                {"option_index": int(o["index"])},
            )
        if not rows:
            add(_make_action_row("leave_room", "none", PAD_ID, PAD_ID, []), "leave_room", None)

    elif dec == "card_select":
        cards = state.get("cards") or []
        raw_min = int(state.get("min_select", 1))
        min_sel = max(1, raw_min)
        ctx_rt = str((state.get("context") or {}).get("room_type") or "")
        prompt = (str(state.get("prompt") or "") + " " + str(state.get("reason") or "")).lower()
        is_up = 1.0 if (ctx_rt == "RestSite" or any(w in prompt for w in ("upgrade", "升级", "smith", "锻造", "enchant", "附魔"))) else 0.0
        is_rem = 1.0 if (ctx_rt == "Shop" or any(w in prompt for w in ("remove", "移除", "transform", "变化"))) else 0.0
        is_exh = 1.0 if any(w in prompt for w in ("exhaust", "消耗")) else 0.0
        is_dis = 1.0 if any(w in prompt for w in ("discard", "弃")) else 0.0

        if min_sel == 1:
            for c in cards[: MAX_ACTIONS - 1]:
                cid = str(c.get("id") or "")
                cf = meta.get_card(cid)
                cv = encode_card(c, meta)
                up_gain = 0.0
                if cf:
                    up_gain = (
                        (cf.upgraded_damage - cf.damage) * cf.hits * 0.05
                        + (cf.upgraded_block - cf.block) * 0.05
                        + max(0.0, cf.cost - cf.upgraded_cost) * 0.4
                    )
                feats = [is_up, is_rem, is_exh, is_dis, min(up_gain, 1.5)] + cv[:11]
                add(
                    _make_action_row("select_card", "card", vocab.card_id(cid), PAD_ID, feats),
                    "select_cards",
                    {"indices": str(c["index"])},
                )
        else:
            # Multi-card selection (min_sel >= 2): generate up to 16 distinct strategic combinations
            def _card_prio(c: dict[str, Any]) -> float:
                cid_c = str(c.get("id") or "")
                cf_c = meta.get_card(cid_c)
                if cf_c is None:
                    return 0.0
                if is_up > 0.5:
                    ug = (
                        (cf_c.upgraded_damage - cf_c.damage) * cf_c.hits * 0.05
                        + (cf_c.upgraded_block - cf_c.block) * 0.05
                        + max(0.0, cf_c.cost - cf_c.upgraded_cost) * 0.5
                    )
                    rar = 0.6 if cf_c.rarity == "Rare" else (0.3 if cf_c.rarity == "Uncommon" else 0.0)
                    pwr = 0.5 if cf_c.card_type == "Power" else 0.0
                    return ug + rar + pwr
                if is_rem > 0.5 or is_exh > 0.5 or is_dis > 0.5:
                    # Prefer removing/discarding Curses, Statuses, then unupgraded Basics
                    if cf_c.card_type in ("Curse", "Status"):
                        return 3.0
                    if cf_c.rarity == "Basic":
                        return 2.0 if not c.get("upgraded") else 1.2
                    return 0.5 - (0.3 if cf_c.card_type == "Power" else 0.0)
                return (1.0 if cf_c.card_type == "Power" else 0.0) + (0.5 if cf_c.rarity == "Rare" else 0.0)

            ranked = sorted(cards, key=_card_prio, reverse=True)
            # Keep up to min_sel copies of identical (id, upgraded, enchantment) so e.g. removing 2 Strikes is offered!
            pool_c: list[dict[str, Any]] = []
            seen_sig: dict[tuple[Any, ...], int] = {}
            for c in ranked:
                sig = (c.get("id"), bool(c.get("upgraded")), bool(c.get("enchantment")))
                if seen_sig.get(sig, 0) < min_sel:
                    pool_c.append(c)
                    seen_sig[sig] = seen_sig.get(sig, 0) + 1
                if len(pool_c) >= max(7, min_sel + 4):
                    break

            seen_combo_sigs: set[tuple[Any, ...]] = set()
            combos: list[tuple[dict[str, Any], ...]] = []
            if len(pool_c) >= min_sel:
                for comb in combinations(pool_c, min_sel):
                    csig = tuple(sorted((str(c.get("id") or ""), bool(c.get("upgraded"))) for c in comb))
                    if csig in seen_combo_sigs:
                        continue
                    seen_combo_sigs.add(csig)
                    combos.append(comb)
                    if len(combos) >= 16:
                        break
            if not combos and len(cards) >= min_sel:
                combos.append(tuple(cards[:min_sel]))

            for comb in combos:
                vecs = [encode_card(c, meta)[:11] for c in comb]
                avg_v = [sum(v[k] for v in vecs) / len(vecs) for k in range(11)]
                avg_ug = 0.0
                for c in comb:
                    cf_c = meta.get_card(str(c.get("id") or ""))
                    if cf_c:
                        avg_ug += (
                            (cf_c.upgraded_damage - cf_c.damage) * cf_c.hits * 0.05
                            + (cf_c.upgraded_block - cf_c.block) * 0.05
                            + max(0.0, cf_c.cost - cf_c.upgraded_cost) * 0.4
                        )
                avg_ug /= max(1, len(comb))
                idxs = [str(c["index"]) for c in comb]
                feats = [is_up, is_rem, is_exh, is_dis, min(avg_ug, 1.5)] + avg_v
                add(
                    _make_action_row("select_card", "card", vocab.card_id(comb[0].get("id")), PAD_ID, feats),
                    "select_cards",
                    {"indices": ",".join(idxs)},
                )

        if state.get("can_skip") or raw_min == 0 or not rows:
            add(_make_action_row("skip_select", "none", PAD_ID, PAD_ID, []), "skip_select", None)

    elif dec == "bundle_select":
        bundles = state.get("bundles") or []
        for idx, b in enumerate(bundles):
            bcards = b.get("cards") or []
            cid = str(bcards[0].get("id") or "") if bcards else ""
            if bcards:
                vecs = [encode_card(c, meta)[:15] for c in bcards]
                avg_v = [sum(v[k] for v in vecs) / len(vecs) for k in range(15)]
            else:
                avg_v = [0.0] * 15
            feats = [min(len(bcards), 5) / 5.0] + avg_v
            b_idx = int(b.get("index", idx))
            add(
                _make_action_row("select_card", "card", vocab.card_id(cid), PAD_ID, feats),
                "select_bundle",
                {"bundle_index": b_idx},
            )

    elif dec == "reward_screen":
        rewards = state.get("rewards") or []
        potions = p.get("potions") or []
        has_open_slot = bool(state.get("has_open_potion_slots", len(potions) < int(p.get("max_potions", 2))))
        for rw in rewards:
            rtype = str(rw.get("reward_type") or rw.get("type") or "").lower()
            ent_kind = "reward"
            ent_id = PAD_ID
            if rtype == "relic" and rw.get("id"):
                ent_kind = "relic"
                ent_id = vocab.relic_id(rw.get("id"))
            elif rtype == "potion" and rw.get("id"):
                if not (rw.get("can_claim", False) or has_open_slot):
                    continue
                ent_kind = "potion"
                ent_id = vocab.potion_id(rw.get("id"))
            feats = [
                1.0 if rtype == "gold" else 0.0,
                1.0 if rtype == "relic" else 0.0,
                1.0 if rtype == "card" else 0.0,
                1.0 if rtype == "potion" else 0.0,
                min(float(rw.get("amount", rw.get("gold", 0))), 150.0) / 150.0,
            ]
            add(
                _make_action_row("claim_reward", ent_kind, ent_id, PAD_ID, feats),
                "claim_reward",
                {"reward_index": int(rw["index"])},
            )
        add(_make_action_row("skip_rewards", "none", PAD_ID, PAD_ID, []), "skip_rewards", None)

    if not rows:
        add(_make_action_row("proceed", "none", PAD_ID, PAD_ID, []), "proceed", None)

    return rows, payloads


def maybe_auto_step_trivial_reward(state: dict[str, Any], meta: GameMetadata) -> tuple[str, dict[str, Any] | None] | None:
    """Grandmaster-order post-combat reward handler (uses exact Sts2Headless `reward_type` & `can_claim` keys!).
    Strict priority order avoids every relic-trigger loss:
      1. Relics FIRST (so Bowler Hat, Dragon Fruit, Lucky Fysh, Fresnel Lens, Potion Belt, Eggs all apply!)
      2. Beneficial AnyTime potions (after relics, e.g. Toy Ornithopter / Potion Belt)
      3. Gold (after relics so Bowler Hat +20% gold & Dragon Fruit +MaxHP trigger on this fight's gold!)
      4. Potions (after relics so Potion Belt slots apply; respects Belt Buckle 0-potion Dexterity!)
      5. Open Card rewards (after relics so Lucky Fysh / Fresnel Lens / Bing Bong trigger; RL chooses card vs skip!)
    """
    if state.get("decision") != "reward_screen":
        return None
    rewards = state.get("rewards") or []
    if not rewards:
        return "skip_rewards", None

    p = state.get("player") or {}
    hp, max_hp = int(p.get("hp", 50)), max(1, int(p.get("max_hp", 80)))
    potions = p.get("potions") or []
    held_relic_ids = {str(r.get("id") or "").upper() for r in (p.get("relics") or [])}
    has_belt_buckle = "RELIC.BELT_BUCKLE" in held_relic_ids
    has_open_slot = bool(state.get("has_open_potion_slots", len(potions) < int(p.get("max_potions", 2))))

    # 1. ALWAYS claim Relics strictly BEFORE Gold / Potions / Cards!
    for rw in rewards:
        if str(rw.get("reward_type") or "").lower() == "relic" and rw.get("can_claim", True):
            return "claim_reward", {"reward_index": int(rw["index"])}

    # 2. Drink strictly beneficial AnyTime potions (e.g. Fruit Juice / Blood Potion) after relics
    for pot in potions:
        prof = profile_potion(str(pot.get("id") or ""), meta, pot)
        if should_drink_out_of_combat(prof, hp, max_hp, slots_full=not has_open_slot):
            return "use_potion", {"potion_index": int(pot["index"])}

    # 3. Claim Gold AFTER Relics (triggers Bowler Hat / Dragon Fruit on this fight's gold!)
    for rw in rewards:
        if str(rw.get("reward_type") or "").lower() == "gold" and rw.get("can_claim", True):
            return "claim_reward", {"reward_index": int(rw["index"])}

    # 4. Claim Potion if slot available (unless Belt Buckle wants empty belt for low-tier potion), or swap strictly better
    for rw in rewards:
        if str(rw.get("reward_type") or "").lower() == "potion":
            new_prof = profile_potion(str(rw.get("id") or ""), meta, rw)
            if has_belt_buckle and not potions and new_prof.tier_value < 8.0:
                continue
            if rw.get("can_claim", False) or has_open_slot:
                return "claim_reward", {"reward_index": int(rw["index"])}
            if potions:
                worst = min(potions, key=lambda pt: profile_potion(str(pt.get("id") or ""), meta, pt).tier_value)
                if new_prof.tier_value >= profile_potion(str(worst.get("id") or ""), meta, worst).tier_value + 1.0:
                    return "discard_potion", {"potion_index": int(worst["index"])}

    # 5. Open Card rewards AFTER Relics (triggers Lucky Fysh / Fresnel Lens / Bing Bong; RL picks card vs skip!)
    for rw in rewards:
        if str(rw.get("reward_type") or "").lower() == "card" and rw.get("can_claim", True):
            return "claim_reward", {"reward_index": int(rw["index"])}

    # 6. Any remaining generic claimable non-potion reward
    for rw in rewards:
        if str(rw.get("reward_type") or "").lower() != "potion" and rw.get("can_claim", True):
            return "claim_reward", {"reward_index": int(rw["index"])}

    return "skip_rewards", None


def encode_v4_obs(
    state: dict[str, Any],
    meta: GameMetadata,
    vocab: EntityVocab,
) -> dict[str, Any]:
    """Encode ANY STS2 strict No-SL state into fixed-shape v4 entity tensors + exact legal action candidates."""
    dec = str(state.get("decision") or "other")
    p = state.get("player") or {}
    ctx = state.get("context") or {}
    in_combat = (dec == "combat_play") or (state.get("hand") is not None)

    hp = float(p.get("hp", 50))
    max_hp = max(1.0, float(p.get("max_hp", 80)))
    block = float(p.get("block", 0))
    gold = float(p.get("gold", 0))
    act = float(ctx.get("act", state.get("act", 1)))
    floor = float(ctx.get("floor", state.get("floor", 0)))
    asc = float(state.get("ascension", 0))
    energy = int(state.get("energy", 0))
    max_energy = float(state.get("max_energy", 3))
    rnd = float(state.get("round", 0))
    room_type = str(ctx.get("room_type", "Monster"))
    char_name = str(p.get("character") or state.get("character") or "IRONCLAD").upper().replace("CHARACTER.", "")
    char_id = CHAR_TO_IDX.get(char_name, 1)

    enemies = [e for e in (state.get("enemies") or []) if int(e.get("hp", 0)) > 0]
    total_inc = 0.0
    total_ehp = 0.0
    for e in enemies:
        total_ehp += float(e.get("hp", 0)) + float(e.get("block", 0))
        d, _, _ = _enemy_intent_vals(e)
        total_inc += d

    rem_cost = state.get("card_removal_cost")
    rc_val = float(rem_cost) if rem_cost is not None else 0.0
    dec_oh = [1.0 if dec == d else 0.0 for d in ("combat_play", "card_reward", "map_select", "rest_site", "shop", "event_choice", "card_select", "reward_screen", "other")]
    room_oh = [1.0 if room_type == rt else 0.0 for rt in ("Monster", "Elite", "Boss", "Shop", "RestSite", "Event")]

    g_num = [
        hp / max_hp,
        min(max_hp, 150.0) / 150.0,
        min(block, 60.0) / 60.0,
        min(gold, 600.0) / 600.0,
        act / 3.0,
        floor / 17.0,
        asc / 10.0,
        min(float(energy), 6.0) / 6.0,
        min(max_energy, 6.0) / 6.0,
        min(rnd, 15.0) / 15.0,
        min(float(len(p.get("deck") or [])), 45.0) / 45.0,
        min(float(len(p.get("relics") or [])), 25.0) / 25.0,
        min(float(len(p.get("potions") or [])), 5.0) / 5.0,
        min(float(p.get("max_potions", 2)), 5.0) / 5.0,
        min(float(state.get("draw_pile_count", 0)), 35.0) / 35.0,
        min(float(state.get("discard_pile_count", 0)), 35.0) / 35.0,
        min(float(state.get("exhaust_pile_count", 0)), 25.0) / 25.0,
        min(total_inc, 80.0) / 80.0,
        min(total_ehp, 400.0) / 400.0,
        1.0 if total_inc > block else 0.0,
        min(max(0.0, total_inc - block), 60.0) / 60.0,
        min(float(len(enemies)), 5.0) / 5.0,
        1.0 if in_combat else 0.0,
        min(rc_val, 300.0) / 300.0,
        1.0 if rc_val >= 175.0 else 0.0,
        1.0 if rc_val >= 200.0 else 0.0,
        float(len(state.get("players") or [p])) / 4.0,
        1.0 if str(state.get("game_mode", "standard")).lower() == "standard" else 0.0,
        min(float(len(state.get("hand") or [])), 10.0) / 10.0,
    ] + dec_oh + room_oh
    assert len(g_num) == GLOBAL_NUM_DIM, f"got {len(g_num)}"

    # Cards: Hand (1) + Draw (2, unordered!) + Discard (3) + Exhaust (4) in combat; Deck (4) outside combat
    card_ids = [PAD_ID] * MAX_CARDS
    card_zones = [0] * MAX_CARDS
    card_feats = [[0.0] * CARD_NUM_DIM for _ in range(MAX_CARDS)]
    slot = 0
    if in_combat:
        for c in (state.get("hand") or [])[:10]:
            card_ids[slot] = vocab.card_id(c.get("id"))
            card_zones[slot] = 1
            card_feats[slot] = _encode_card_slot(c, meta, energy, in_hand=True)
            slot += 1
        for c in (state.get("draw_pile") or [])[:24]:
            if slot >= MAX_CARDS:
                break
            card_ids[slot] = vocab.card_id(c.get("id"))
            card_zones[slot] = 2
            card_feats[slot] = _encode_card_slot(c, meta, energy, in_hand=False)
            slot += 1
        for c in (state.get("discard_pile") or [])[:14]:
            if slot >= MAX_CARDS:
                break
            card_ids[slot] = vocab.card_id(c.get("id"))
            card_zones[slot] = 3
            card_feats[slot] = _encode_card_slot(c, meta, energy, in_hand=False)
            slot += 1
        for c in (state.get("exhaust_pile") or [])[:8]:
            if slot >= MAX_CARDS:
                break
            card_ids[slot] = vocab.card_id(c.get("id"))
            card_zones[slot] = 4
            card_feats[slot] = _encode_card_slot(c, meta, energy, in_hand=False)
            slot += 1
    else:
        for c in (p.get("deck") or [])[:MAX_CARDS]:
            card_ids[slot] = vocab.card_id(c.get("id"))
            card_zones[slot] = 4
            card_feats[slot] = _encode_card_slot(c, meta, 3, in_hand=False)
            slot += 1

    # Enemies with Monster ID + top-4 Power IDs (outside combat: preview upcoming Act Boss ID!)
    enemy_ids = [PAD_ID] * MAX_ENEMIES
    enemy_feats = [[0.0] * ENEMY_NUM_DIM for _ in range(MAX_ENEMIES)]
    enemy_pw_ids = [[PAD_ID] * MAX_ENEMY_POWERS for _ in range(MAX_ENEMIES)]
    enemy_pw_amts = [[0.0] * MAX_ENEMY_POWERS for _ in range(MAX_ENEMIES)]
    if in_combat:
        for ei, e in enumerate(enemies[:MAX_ENEMIES]):
            enemy_ids[ei] = vocab.monster_id(e.get("id"))
            ehp = float(e.get("hp", 0))
            emax = max(1.0, float(e.get("max_hp", ehp or 1)))
            eblk = float(e.get("block", 0))
            dmg, hits, non_atk = _enemy_intent_vals(e)
            epws = e.get("powers") or []
            enemy_feats[ei] = [
                1.0,
                min(ehp, 300.0) / 300.0,
                ehp / emax,
                min(eblk, 60.0) / 60.0,
                min(dmg, 60.0) / 60.0,
                min(hits, 6.0) / 6.0,
                1.0 if e.get("intends_attack") else 0.0,
                non_atk,
                min(_power_amt(epws, "VULNERABLE"), 5.0) / 5.0,
                min(_power_amt(epws, "WEAK"), 5.0) / 5.0,
                max(-1.0, min(_power_amt(epws, "STRENGTH"), 15.0) / 15.0),
                1.0 if len(enemies) == 1 else 0.0,
            ]
            for pi, pw in enumerate(epws[:MAX_ENEMY_POWERS]):
                enemy_pw_ids[ei][pi] = vocab.power_id(pw.get("id"))
                enemy_pw_amts[ei][pi] = max(-2.0, min(float(pw.get("amount", 0)) / 15.0, 2.0))
    else:
        boss_info = ctx.get("boss") or (state.get("map") or {}).get("boss") or {}
        boss_mids = _boss_encounter_monster_ids(boss_info.get("id"))
        for ei, mid_str in enumerate(boss_mids[:MAX_ENEMIES]):
            enemy_ids[ei] = vocab.monster_id(mid_str)
            # present=1.0, full HP preview, non_atk=1.0; g_num[22]=0.0 (in_combat=False) marks this as Act Boss preview
            enemy_feats[ei] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 if len(boss_mids) == 1 else 0.0]

    # Player Powers
    player_pw_ids = [PAD_ID] * MAX_PLAYER_POWERS
    player_pw_amts = [0.0] * MAX_PLAYER_POWERS
    for pi, pw in enumerate((state.get("player_powers") or [])[:MAX_PLAYER_POWERS]):
        player_pw_ids[pi] = vocab.power_id(pw.get("id"))
        player_pw_amts[pi] = max(-2.0, min(float(pw.get("amount", 0)) / 15.0, 2.0))

    # Relics
    relic_ids = [PAD_ID] * MAX_RELICS
    relic_feats = [[0.0] * RELIC_NUM_DIM for _ in range(MAX_RELICS)]
    for ri, r in enumerate((p.get("relics") or [])[:MAX_RELICS]):
        rid = str(r.get("id") or "")
        relic_ids[ri] = vocab.relic_id(rid)
        cnt = r.get("counter")
        cnt_f = float(cnt) if isinstance(cnt, (int, float)) and cnt >= 0 else 0.0
        rm = meta.relics.get(rid) or {}
        rarity = str(rm.get("rarity", ""))
        is_ready = 1.0 if (
            ("PEN_NIB" in rid and cnt == 9)
            or ("NUNCHAKU" in rid and isinstance(cnt, (int, float)) and cnt >= 8)
            or ("HAPPY_FLOWER" in rid and cnt == 2)
            or (("KUNAI" in rid or "SHURIKEN" in rid or "ORNAMENTAL_FAN" in rid) and cnt == 2)
        ) else 0.0
        relic_feats[ri] = [
            1.0,
            min(cnt_f, 15.0) / 15.0,
            is_ready,
            1.0 if rarity in ("Boss", "Rare", "Ancient") else 0.0,
        ]

    # Potions
    potion_ids = [PAD_ID] * MAX_POTIONS
    potion_feats = [[0.0] * POTION_NUM_DIM for _ in range(MAX_POTIONS)]
    for pi, pot in enumerate((p.get("potions") or [])[:MAX_POTIONS]):
        pid = str(pot.get("id") or "")
        potion_ids[pi] = vocab.potion_id(pid)
        prof = profile_potion(pid, meta, pot)
        usable = 1.0 if (prof.usage in ("CombatOnly", "AnyTime") and not prof.is_revive) else 0.0
        potion_feats[pi] = [
            1.0,
            usable,
            min(prof.tier_value, 12.0) / 12.0,
            min(float(prof.damage), 40.0) / 40.0,
            min(float(prof.block), 30.0) / 30.0,
            min(float(prof.strength), 5.0) / 5.0,
            min(float(prof.energy), 3.0) / 3.0,
            min(prof.utility_combat_value, 85.0) / 85.0,
        ]

    # Unified Candidate Actions
    act_rows, act_payloads = build_candidate_actions(state, meta, vocab)
    act_types = [0] * MAX_ACTIONS
    act_ent_kinds = [0] * MAX_ACTIONS
    act_ent_ids = [PAD_ID] * MAX_ACTIONS
    act_tgt_ids = [PAD_ID] * MAX_ACTIONS
    act_feats = [[0.0] * ACTION_NUM_DIM for _ in range(MAX_ACTIONS)]
    act_mask = [False] * MAX_ACTIONS
    for ai, (at, ek, eid, tid, af) in enumerate(act_rows[:MAX_ACTIONS]):
        act_types[ai] = at
        act_ent_kinds[ai] = ek
        act_ent_ids[ai] = eid
        act_tgt_ids[ai] = tid
        act_feats[ai] = af
        act_mask[ai] = True

    return {
        "g_num": g_num,
        "char_id": char_id,
        "card_ids": card_ids,
        "card_zones": card_zones,
        "card_feats": card_feats,
        "enemy_ids": enemy_ids,
        "enemy_feats": enemy_feats,
        "enemy_pw_ids": enemy_pw_ids,
        "enemy_pw_amts": enemy_pw_amts,
        "player_pw_ids": player_pw_ids,
        "player_pw_amts": player_pw_amts,
        "relic_ids": relic_ids,
        "relic_feats": relic_feats,
        "potion_ids": potion_ids,
        "potion_feats": potion_feats,
        "act_types": act_types,
        "act_ent_kinds": act_ent_kinds,
        "act_ent_ids": act_ent_ids,
        "act_tgt_ids": act_tgt_ids,
        "act_feats": act_feats,
        "act_mask": act_mask,
        "act_payloads": act_payloads,
        "decision": dec,
    }


def match_expert_candidate(
    cmd: str,
    args: dict[str, Any] | None,
    act_payloads: list[tuple[str, dict[str, Any] | None]],
) -> int:
    """Match an expert (cmd, args) to its exact candidate index in `act_payloads` (for brief BC bootstrap)."""
    for idx, (pcmd, pargs) in enumerate(act_payloads):
        if pcmd == cmd and (pargs or {}) == (args or {}):
            return idx
    # Fallback: match by command name
    for idx, (pcmd, _) in enumerate(act_payloads):
        if pcmd == cmd:
            return idx
    return 0
