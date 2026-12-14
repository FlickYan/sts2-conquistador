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

from .ancient_features import encode_event_options, get_boss_signature_powers
from .features import CARD_FEAT_DIM, encode_card
from .metadata import GameMetadata
from .potions import profile_potion, should_drink_out_of_combat
from .entity_vocab import (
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
G_V5_DIM = 16
CARD_NUM_DIM = CARD_FEAT_DIM + 6  # 34 (+can_play, live_cost, live_dmg, live_blk, has_enchant, ench_amt)
ENEMY_NUM_DIM = 12
RELIC_NUM_DIM = 4
POTION_NUM_DIM = 8
ACTION_NUM_DIM = 16
ACT_V5_DIM = 12

UNBLOCKABLE_CURSES = {"CARD.BECKON", "CARD.BAD_LUCK", "CARD.REGRET", "BECKON", "BAD_LUCK", "REGRET"}
ETERNAL_CURSES = {
    "CARD.ASCENDERS_BANE", "CARD.CURSE_OF_THE_BELL", "CARD.BAD_LUCK",
    "CARD.CLUMSY", "CARD.ENTHRALLING", "CARD.GREED",
    "ASCENDERS_BANE", "CURSE_OF_THE_BELL", "BAD_LUCK",
}
EOT_DMG_STATUSES = {
    "CARD.BURN", "CARD.DECAY", "CARD.WITHER", "CARD.INFECTION", "CARD.TOXIC",
    "BURN", "DECAY", "WITHER", "INFECTION", "TOXIC",
}
SPECIAL_REST_IDS = ("COOK", "DIG", "LIFT", "KINDLE", "HATCH", "EVOLVE", "RESTORE", "CLONE")

# Verified STS2 relic IDs that MUST be claimed strictly before opening Card / Gold rewards on reward_screen
REWARD_RELIC_BEFORE_CARD = {
    "BOOK_OF_FIVE_RINGS", "LUCKY_FYSH", "MOLTEN_EGG", "TOXIC_EGG", "FROZEN_EGG", "FRESNEL_LENS",
}
REWARD_RELIC_BEFORE_GOLD = {"BOWLER_HAT", "DRAGON_FRUIT"}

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


def _map_path_dp(
    map_data: dict[str, Any] | None,
    start_coord: tuple[int, int],
) -> tuple[int, int, int, int, int, int]:
    """Exact visible-Act DAG DP from `start_coord` (100% strict No-SL).

    Returns `(min_elites, min_hard_mobs, max_rests, max_unknowns, dist_to_rest, dist_to_elite)`
    where Hard-Pool hallway monsters are `Monster` nodes with `row >= 4`.
    """
    if not map_data or not map_data.get("rows"):
        return 0, 0, 0, 0, 99, 99
    nodes: dict[tuple[int, int], dict[str, Any]] = {}
    for row_nodes in map_data.get("rows") or []:
        if isinstance(row_nodes, list):
            for n in row_nodes:
                nodes[(int(n["col"]), int(n["row"]))] = n
    if start_coord not in nodes:
        return 0, 0, 0, 0, 99, 99

    memo: dict[tuple[int, int], tuple[int, int, int, int, int, int]] = {}
    visiting: set[tuple[int, int]] = set()

    def _dfs(c: tuple[int, int]) -> tuple[int, int, int, int, int, int]:
        if c in memo:
            return memo[c]
        if c in visiting:
            return 0, 0, 0, 0, 99, 99
        visiting.add(c)
        nd = nodes[c]
        t = str(nd.get("type", ""))
        row_i = int(nd.get("row", 0))
        is_el = 1 if t == "Elite" else 0
        is_hm = 1 if (t == "Monster" and row_i >= 4) else 0
        is_rs = 1 if t == "RestSite" else 0
        is_uk = 1 if t in ("Unknown", "Event") else 0

        ch_coords = [
            (int(ch["col"]), int(ch["row"]))
            for ch in (nd.get("children") or [])
            if (int(ch["col"]), int(ch["row"])) in nodes
        ]
        if not ch_coords:
            res = (is_el, is_hm, is_rs, is_uk, 0 if is_rs else 99, 0 if is_el else 99)
        else:
            child_res = [_dfs(cc) for cc in ch_coords]
            min_el = is_el + min(r[0] for r in child_res)
            min_hm = is_hm + min(r[1] for r in child_res)
            max_rs = is_rs + max(r[2] for r in child_res)
            max_uk = is_uk + max(r[3] for r in child_res)
            dist_rs = 0 if is_rs else min(99, 1 + min(r[4] for r in child_res))
            dist_el = 0 if is_el else min(99, 1 + min(r[5] for r in child_res))
            res = (min_el, min_hm, max_rs, max_uk, dist_rs, dist_el)
        visiting.discard(c)
        memo[c] = res
        return res

    return _dfs(start_coord)


def _map_lookahead_from_coord(
    map_data: dict[str, Any] | None,
    cur_coord: tuple[int, int] | None,
    floor: float,
) -> tuple[float, float, float, float, float]:
    """Compute objective visible-map lookahead:
    (is_pre_boss, floors_to_boss_norm, rem_elites_norm, rem_rests_norm, rem_shops_norm).
    Uses ONLY the visible Act map (100% strict No-SL).
    """
    floors_to_boss = max(0.0, 16.0 - float(floor)) / 16.0
    if not map_data or not map_data.get("rows"):
        is_pre = 1.0 if floor >= 15.0 else 0.0
        return is_pre, floors_to_boss, 0.0, 0.0, 0.0

    nodes: dict[tuple[int, int], dict[str, Any]] = {}
    max_row = 0
    for row_nodes in map_data.get("rows") or []:
        if isinstance(row_nodes, list):
            for n in row_nodes:
                c_xy = (int(n["col"]), int(n["row"]))
                nodes[c_xy] = n
                if c_xy[1] > max_row:
                    max_row = c_xy[1]

    if cur_coord is None:
        cc = map_data.get("current_coord")
        if isinstance(cc, dict) and "col" in cc and "row" in cc:
            cur_coord = (int(cc["col"]), int(cc["row"]))

    if cur_coord is not None and cur_coord in nodes:
        cur_nd = nodes[cur_coord]
        children = cur_nd.get("children") or []
        is_pre = 1.0 if (
            not children
            or any(str(nodes.get((int(ch["col"]), int(ch["row"])), {}).get("type", "")) == "Boss" for ch in children)
            or cur_coord[1] >= max(13, max_row - 1)
        ) else 0.0
        visited: set[tuple[int, int]] = set()
        stack = [(int(ch["col"]), int(ch["row"])) for ch in children]
        elites = rests = shops = 0
        while stack:
            xy = stack.pop()
            if xy in visited:
                continue
            visited.add(xy)
            nd = nodes.get(xy)
            if not nd:
                continue
            t = str(nd.get("type", ""))
            if t == "Elite":
                elites += 1
            elif t == "RestSite":
                rests += 1
            elif t == "Shop":
                shops += 1
            for ch in nd.get("children") or []:
                stack.append((int(ch["col"]), int(ch["row"])))
        rem_rows = max(0.0, float(max_row - cur_coord[1])) / max(1.0, float(max_row))
        return is_pre, rem_rows, min(elites, 5) / 5.0, min(rests, 4) / 4.0, min(shops, 3) / 3.0

    # Fallback: count remaining nodes strictly above current floor row
    cur_row_est = max(0, int(floor) - 1)
    is_pre = 1.0 if cur_row_est >= max(13, max_row - 1) else 0.0
    elites = rests = shops = 0
    for (_, r_idx), nd in nodes.items():
        if r_idx <= cur_row_est:
            continue
        t = str(nd.get("type", ""))
        if t == "Elite":
            elites += 1
        elif t == "RestSite":
            rests += 1
        elif t == "Shop":
            shops += 1
    return is_pre, floors_to_boss, min(elites, 8) / 8.0, min(rests, 6) / 6.0, min(shops, 4) / 4.0


def _rest_site_map_context(
    map_data: dict[str, Any] | None,
    cur_coord: tuple[int, int] | None,
) -> tuple[float, float]:
    """Classify the exact Campfire tactical context from the visible Act map DAG (100% strict No-SL).

    Returns `(elite_pressure, consec_fights_norm)`:
      - `elite_pressure`:
          `1.0` = last campfire before a FORCED Elite (every branch hits an Elite before any other RestSite!)
          `0.6` = immediate next room offers an Elite (optional pre-Elite campfire)
          `0.0` = no immediate/forced pre-Elite pressure
      - `consec_fights_norm`:
          `min(min_consec_fights, 4) / 4.0`, where `min_consec_fights` is the minimum number of
          consecutive combat rooms (Monster/Elite) unavoidable right after leaving this campfire
          before reaching a non-combat breather (RestSite/Shop/Unknown/Treasure/Boss).
    """
    if not map_data or not map_data.get("rows") or cur_coord is None:
        return 0.0, 0.0
    nodes: dict[tuple[int, int], dict[str, Any]] = {}
    for row_nodes in map_data.get("rows") or []:
        if isinstance(row_nodes, list):
            for n in row_nodes:
                nodes[(int(n["col"]), int(n["row"]))] = n
    cur_nd = nodes.get(cur_coord)
    if not cur_nd:
        return 0.0, 0.0
    children = [
        (int(ch["col"]), int(ch["row"]))
        for ch in (cur_nd.get("children") or [])
        if (int(ch["col"]), int(ch["row"])) in nodes
    ]
    if not children:
        return 0.0, 0.0

    # 1. Forced-Elite-before-any-other-RestSite check (exact DAG DP)
    memo_fe: dict[tuple[int, int], bool] = {}
    vis_fe: set[tuple[int, int]] = set()

    def _must_elite_before_rest(c: tuple[int, int]) -> bool:
        if c in memo_fe:
            return memo_fe[c]
        if c in vis_fe:
            return False
        vis_fe.add(c)
        nd = nodes[c]
        t = str(nd.get("type", ""))
        if t == "RestSite":
            res = False
        elif t == "Elite":
            res = True
        else:
            chs = [
                (int(ch["col"]), int(ch["row"]))
                for ch in (nd.get("children") or [])
                if (int(ch["col"]), int(ch["row"])) in nodes
            ]
            res = bool(chs) and all(_must_elite_before_rest(cc) for cc in chs)
        vis_fe.discard(c)
        memo_fe[c] = res
        return res

    is_last_before_forced_elite = all(_must_elite_before_rest(cc) for cc in children)
    any_next_elite = any(str(nodes[cc].get("type", "")) == "Elite" for cc in children)
    elite_pressure = 1.0 if is_last_before_forced_elite else (0.6 if any_next_elite else 0.0)

    # 2. Minimum consecutive combat rooms immediately after leaving this campfire
    memo_cf: dict[tuple[int, int], int] = {}
    vis_cf: set[tuple[int, int]] = set()

    def _min_consec_fights(c: tuple[int, int]) -> int:
        if c in memo_cf:
            return memo_cf[c]
        if c in vis_cf:
            return 0
        vis_cf.add(c)
        nd = nodes[c]
        t = str(nd.get("type", ""))
        if t in ("Monster", "Elite"):
            chs = [
                (int(ch["col"]), int(ch["row"]))
                for ch in (nd.get("children") or [])
                if (int(ch["col"]), int(ch["row"])) in nodes
            ]
            res = 1 + (min(_min_consec_fights(cc) for cc in chs) if chs else 0)
        else:
            res = 0
        vis_cf.discard(c)
        memo_cf[c] = res
        return res

    min_cf = min(_min_consec_fights(cc) for cc in children)
    return elite_pressure, min(min_cf, 4) / 4.0


def _compute_v5_context(
    state: dict[str, Any],
    meta: GameMetadata,
    cached_map: dict[str, Any] | None = None,
    cur_coord: tuple[int, int] | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Compute v5.1 16-dim zero-shock global macro context `g_v5` + shared dict for `act_v5`."""
    p = state.get("player") or {}
    ctx = state.get("context") or {}
    floor = float(ctx.get("floor", state.get("floor", 0)))
    hp = float(p.get("hp", 50))
    max_hp = max(1.0, float(p.get("max_hp", 80)))
    deck = p.get("deck") or []
    n_deck = max(1, len(deck))

    n_basic = 0
    n_curse_status = 0
    n_upgraded = 0
    n_powers = 0
    n_draw = 0
    n_unup_power_rare = 0
    n_unup_nonbasic = 0
    n_unup_draw = 0
    for c in deck:
        cid = str(c.get("id") or "")
        cf = meta.get_card(cid)
        ctype = str(c.get("type") or (cf.card_type if cf else ""))
        rar = str(c.get("rarity") or (cf.rarity if cf else ""))
        up = bool(c.get("upgraded"))
        is_basic = rar == "Basic"
        if is_basic and not up:
            n_basic += 1
        if ctype in ("Curse", "Status"):
            n_curse_status += 1
        if up:
            n_upgraded += 1
        if ctype == "Power":
            n_powers += 1
        has_draw = bool(cf and cf.draw > 0)
        if has_draw:
            n_draw += 1
        if not up and ctype not in ("Curse", "Status"):
            if not is_basic:
                n_unup_nonbasic += 1
                if ctype == "Power" or rar == "Rare":
                    n_unup_power_rare += 1
                if has_draw:
                    n_unup_draw += 1

    relics = p.get("relics") or []
    relic_ids_upper: set[str] = set()
    has_active_maw_bank = 0.0
    candle_low_charge = 0.0
    for r in relics:
        rid = str(r.get("id") or "").upper()
        relic_ids_upper.add(rid)
        status = str(r.get("status") or "").lower()
        is_used = bool(r.get("is_used_up")) or ("disabled" in status) or ("used" in status)
        if "MAW_BANK" in rid and not is_used:
            has_active_maw_bank = 1.0
        if "PUMPKIN_CANDLE" in rid:
            cnt = r.get("counter")
            if isinstance(cnt, (int, float)) and cnt <= 1:
                candle_low_charge = 1.0

    has_pantograph = 1.0 if any("PANTOGRAPH" in r for r in relic_ids_upper) else 0.0
    has_mini_tent = 1.0 if any("MINIATURE_TENT" in r for r in relic_ids_upper) else 0.0
    has_sozu = 1.0 if any("SOZU" in r for r in relic_ids_upper) else 0.0
    has_ecto = 1.0 if any("ECTOPLASM" in r for r in relic_ids_upper) else 0.0
    has_paels_wing = 1.0 if any("PAELS_WING" in r for r in relic_ids_upper) else 0.0
    has_regal_pillow = 1.0 if any("REGAL_PILLOW" in r for r in relic_ids_upper) else 0.0
    has_shop_discount = 1.0 if any(("MEMBERSHIP_CARD" in r or "THE_COURIER" in r) for r in relic_ids_upper) else 0.0
    sleep_syn = (
        has_regal_pillow
        + (1.0 if any("STONE_HUMIDIFIER" in r for r in relic_ids_upper) else 0.0)
        + (1.0 if any("DREAM_CATCHER" in r for r in relic_ids_upper) else 0.0)
        + (1.0 if (any("TINY_MAILBOX" in r for r in relic_ids_upper) and has_sozu < 0.5) else 0.0)
    )

    map_data = state.get("map") or cached_map
    is_pre_boss, fl_to_boss, rem_el, rem_rs, rem_sh = _map_lookahead_from_coord(map_data, cur_coord, floor)

    basic_ratio = n_basic / float(n_deck)
    curse_ratio = n_curse_status / float(n_deck)
    up_ratio = n_upgraded / float(n_deck)
    deck_bloat = min(max(0.0, len(deck) - 18.0) / 20.0, 1.0)

    g_v5 = [
        min(n_basic, 12) / 12.0,
        basic_ratio,
        curse_ratio,
        up_ratio,
        min(n_powers, 8) / 8.0,
        min(n_draw, 8) / 8.0,
        deck_bloat,
        is_pre_boss,
        fl_to_boss,
        rem_el,
        rem_rs,
        rem_sh,
        has_pantograph,
        has_mini_tent,
        has_active_maw_bank,
        1.0 if (has_sozu > 0.5 or has_ecto > 0.5) else 0.0,
    ]
    assert len(g_v5) == G_V5_DIM

    map_src = state.get("map") or cached_map
    rest_elite_pressure, rest_consec_fights = _rest_site_map_context(map_src, cur_coord)

    info = {
        "act": float(ctx.get("act", state.get("act", 1))),
        "deck_len": len(deck),
        "hp": hp,
        "max_hp": max_hp,
        "hp_ratio": hp / max_hp,
        "gold": float(p.get("gold", 0)),
        "n_basic": n_basic,
        "basic_ratio": basic_ratio,
        "n_curse_status": n_curse_status,
        "deck_bloat": deck_bloat,
        "n_unup_power_rare": n_unup_power_rare,
        "n_unup_nonbasic": n_unup_nonbasic,
        "n_unup_draw": n_unup_draw,
        "n_powers": n_powers,
        "n_draw": n_draw,
        "is_pre_boss": is_pre_boss,
        "rem_elites": rem_el,
        "rem_rests": rem_rs,
        "rest_elite_pressure": rest_elite_pressure,
        "rest_consec_fights": rest_consec_fights,
        "has_pantograph": has_pantograph,
        "has_mini_tent": has_mini_tent,
        "has_active_maw_bank": has_active_maw_bank,
        "has_paels_wing": has_paels_wing,
        "has_regal_pillow": has_regal_pillow,
        "has_shop_discount": has_shop_discount,
        "sleep_syn": sleep_syn,
        "candle_low_charge": candle_low_charge,
    }
    return g_v5, info


def _draft_ownership_feats(card: dict[str, Any], state: dict[str, Any], meta: GameMetadata) -> tuple[float, float, float]:
    """Rarity-agnostic draft context for a candidate card (card_reward / shop buy_card).

    Returns `(copies_in_deck / 3, already_owned, off_class)`:
      - copies_in_deck: copies of the same card id already in the deck (upgrade-agnostic), capped at 3.
      - already_owned: 1.0 when this would be a repeat pick (首抓 vs 次抓 signal).
      - off_class: 1.0 when the card belongs to another character's pool (not own pool / colorless / event).
    """
    cid = str(card.get("id") or "")
    p = state.get("player") or {}
    deck = p.get("deck") or state.get("deck") or []
    copies = 0
    for dc in deck:
        if isinstance(dc, dict) and str(dc.get("id") or "") == cid:
            copies += 1
    char_raw = str(p.get("character") or p.get("character_id") or state.get("character") or "IRONCLAD").upper()
    own_pool = char_raw.replace("CHARACTER.", "") + "_CARD_POOL"
    cf = meta.get_card(cid)
    pool = str(cf.pool).upper() if cf else ""
    off_class = 1.0 if (pool.endswith("_CARD_POOL") and pool not in (own_pool, "COLORLESS_CARD_POOL", "EVENT_CARD_POOL", "QUEST_CARD_POOL", "TOKEN_CARD_POOL", "CURSE_CARD_POOL", "STATUS_CARD_POOL")) else 0.0
    return min(copies, 3) / 3.0, 1.0 if copies > 0 else 0.0, off_class


def _build_act_v5_rows(
    state: dict[str, Any],
    meta: GameMetadata,
    act_payloads: list[tuple[str, dict[str, Any] | None]],
    v5_info: dict[str, Any],
    cached_map: dict[str, Any] | None = None,
) -> list[list[float]]:
    """Build `[MAX_ACTIONS, ACT_V5_DIM]` zero-shock v5.1 action-level semantic context."""
    out = [[0.0] * ACT_V5_DIM for _ in range(MAX_ACTIONS)]
    dec = str(state.get("decision") or "other")
    hp = v5_info["hp"]
    max_hp = v5_info["max_hp"]
    hp_ratio = v5_info["hp_ratio"]
    gold = v5_info["gold"]
    is_pre_boss = v5_info["is_pre_boss"]
    has_panto = v5_info["has_pantograph"]
    has_tent = v5_info["has_mini_tent"]

    if dec == "rest_site":
        opt_by_idx = {int(o["index"]): o for o in (state.get("options") or [])}
        raw_heal = max_hp * 0.30 + (15.0 if v5_info["has_regal_pillow"] > 0.5 else 0.0)
        eff_heal = min(raw_heal, max(0.0, max_hp - hp))
        overflow = max(0.0, raw_heal - eff_heal)
        panto_hp = min(max_hp, hp + 25.0) if (is_pre_boss > 0.5 and has_panto > 0.5) else hp
        panto_hp_ratio = panto_hp / max_hp
        panto_overflow = max(0.0, (hp + 25.0 + raw_heal) - max_hp) / max_hp if (is_pre_boss > 0.5 and has_panto > 0.5) else (overflow / max_hp)

        # Grandmaster Campfire Heal-Waste & Sustain Combo Signal (non-Act3-PreBoss!):
        #   - Any heal overflow (hp + raw_heal > max_hp) outside Act 3 Pre-Boss wastes healing!
        #   - Pantograph covering Boss HP (panto_hp >= 80%) outside Act 3 Pre-Boss wastes healing!
        #   - Half-HP / Sustain combos: Meat on the Bone (+12 HP <=50%) + Red Skull (+3 Str <=50%)
        #     + Blood Vial (+2/fight) / Burning or Black Blood (+6/+12/fight)!
        p_rels = {str(r.get("id") or "").upper() for r in ((state.get("player") or {}).get("relics") or [])}
        has_meat = any("MEAT_ON_THE_BONE" in r for r in p_rels)
        has_red_skull = any("RED_SKULL" in r for r in p_rels)
        has_blood_vial = any("BLOOD_VIAL" in r and "FAKE" not in r for r in p_rels)
        has_burn_or_black = any(("BURNING_BLOOD" in r or "BLACK_BLOOD" in r) for r in p_rels)
        is_act3_pre_boss = (v5_info["act"] >= 3.0) and (is_pre_boss > 0.5)
        heal_overflow_waste = (not is_act3_pre_boss) and (overflow > 1.0 or (is_pre_boss > 0.5 and has_panto > 0.5 and panto_hp_ratio >= 0.80))
        half_hp_combo = (not is_act3_pre_boss) and (
            (has_meat and has_red_skull and 0.35 <= hp_ratio <= 0.62)
            or (has_red_skull and (has_blood_vial or has_burn_or_black) and 0.40 <= hp_ratio <= 0.58)
            or (has_meat and (has_blood_vial or has_burn_or_black) and 0.44 <= hp_ratio <= 0.60)
        )
        smith_heal_waste_sig = (
            1.0 if (heal_overflow_waste or half_hp_combo)
            else (0.5 if (is_pre_boss < 0.5 and v5_info["rem_rests"] > 0.0) else 0.0)
        )

        for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
            if cmd != "choose_option" or not args:
                continue
            o = opt_by_idx.get(int(args.get("option_index", -1)))
            if not o:
                continue
            oid = str(o.get("option_id") or "").upper()
            if oid == "HEAL":
                out[ai] = [
                    eff_heal / max_hp,
                    overflow / max_hp,
                    is_pre_boss,
                    panto_hp_ratio,
                    min(panto_overflow, 1.0),
                    v5_info["rem_rests"],
                    has_tent,
                    v5_info["sleep_syn"] / 4.0,
                    has_panto,
                    1.0 if (heal_overflow_waste or half_hp_combo or panto_hp_ratio >= 0.85) else 0.0,
                    v5_info["rest_elite_pressure"],
                    v5_info["rest_consec_fights"],
                ]
            elif oid == "SMITH":
                out[ai] = [
                    min(v5_info["n_unup_power_rare"], 6) / 6.0,
                    min(v5_info["n_unup_nonbasic"], 12) / 12.0,
                    is_pre_boss,
                    panto_hp_ratio,
                    1.0 if v5_info["n_unup_power_rare"] > 0 else 0.0,
                    v5_info["rem_rests"],
                    has_tent,
                    min(v5_info["n_unup_draw"], 4) / 4.0,
                    has_panto,
                    smith_heal_waste_sig,
                    v5_info["rest_elite_pressure"],
                    v5_info["rest_consec_fights"],
                ]
            else:
                vec = [1.0 if s in oid else 0.0 for s in SPECIAL_REST_IDS]
                out[ai] = vec + [has_tent, v5_info["candle_low_charge"], is_pre_boss, hp_ratio]

    elif dec == "shop":
        rem_cost = float(state.get("card_removal_cost") or 0)
        has_maw = v5_info["has_active_maw_bank"]
        has_disc = v5_info["has_shop_discount"]
        cards_by_idx = {int(c["index"]): c for c in (state.get("cards") or [])}
        rels_by_idx = {int(r["index"]): r for r in (state.get("relics") or [])}
        pots_by_idx = {int(pt["index"]): pt for pt in (state.get("potions") or [])}
        p_st = state.get("player") or {}
        cur_pots = len(p_st.get("potions") or [])
        max_pots = max(1, int(p_st.get("max_potions", p_st.get("max_potion_slots", 2))))
        empty_pot_ratio = max(0.0, float(max_pots - cur_pots)) / float(max_pots)
        has_rem_elites = 1.0 if v5_info["rem_elites"] > 0.0 else 0.0
        deck_lacks_pd = 1.0 if (v5_info["n_powers"] < 2 or v5_info["n_draw"] < 2) else 0.0

        for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
            if cmd == "remove_card":
                out[ai] = [
                    min(v5_info["n_basic"], 10) / 10.0,
                    v5_info["basic_ratio"],
                    1.0 if rem_cost <= 75.0 else 0.0,
                    1.0 if 75.0 < rem_cost <= 100.0 else 0.0,
                    v5_info["deck_bloat"],
                    min(max(0.0, gold - rem_cost), 300.0) / 300.0,
                    has_maw,
                    1.0 if v5_info["n_curse_status"] > 0 else 0.0,
                    1.0 if (rem_cost <= 50.0 or has_disc > 0.5) else 0.0,
                    1.0 if 100.0 < rem_cost <= 150.0 else 0.0,
                    0.0, 0.0,
                ]
            elif cmd == "buy_relic" and args:
                r = rels_by_idx.get(int(args.get("relic_index", -1))) or {}
                rid = str(r.get("id") or "").upper()
                rcost = float(r.get("cost", 150))
                rm = meta.relics.get(str(r.get("id") or "")) or {}
                rrar = str(rm.get("rarity", ""))
                rar_v = 1.0 if rrar in ("Rare", "Shop", "Boss") else (0.55 if rrar == "Uncommon" else 0.25)
                is_fake_trap = 1.0 if ("FAKE_SNECKO_EYE" in rid or "FAKE_MERCHANTS_RUG" in rid) else 0.0
                is_premium_relic = 1.0 if (rar_v >= 0.9 and is_fake_trap < 0.5) else 0.0
                act_v = v5_info["act"]
                out[ai] = [
                    rar_v,
                    min(max(0.0, gold - rcost), 300.0) / 300.0,
                    1.0 if act_v <= 2.0 else 0.5,
                    1.0 if rcost <= 180.0 else 0.0,
                    0.0 if is_fake_trap > 0.5 else 1.0,
                    is_premium_relic,
                    has_maw,
                    has_disc,
                    is_fake_trap,
                    0.0, 0.0, 0.0,
                ]
            elif cmd == "buy_card" and args:
                c = cards_by_idx.get(int(args.get("card_index", -1))) or {}
                cf = meta.get_card(str(c.get("id") or ""))
                ccost = float(c.get("cost", 75))
                c_rar = 1.0 if (cf and cf.rarity == "Rare") else (0.5 if (cf and cf.rarity == "Uncommon") else 0.0)
                is_p_or_d = 1.0 if (cf and (cf.card_type == "Power" or cf.draw > 0)) else 0.0
                is_aoe_mh = 1.0 if (cf and (cf.is_aoe or cf.hits >= 2)) else 0.0
                is_blk = 1.0 if (cf and cf.block >= 8) else 0.0
                cp_n, _, off_c = _draft_ownership_feats(c, state, meta)
                out[ai] = [
                    c_rar,
                    1.0 if c.get("on_sale") else 0.0,
                    1.0 if ccost <= 75.0 else 0.0,
                    min(max(0.0, gold - ccost), 300.0) / 300.0,
                    v5_info["deck_bloat"],
                    1.0 if c.get("upgraded") else 0.0,
                    has_maw,
                    is_aoe_mh,
                    is_blk,
                    is_p_or_d,
                    cp_n,
                    off_c,
                ]
            elif cmd == "buy_potion" and args:
                pt = pots_by_idx.get(int(args.get("potion_index", -1))) or {}
                pcost = float(pt.get("cost", 60))
                prof = profile_potion(str(pt.get("id") or ""), meta, pt)
                is_counter_pot = 1.0 if (
                    prof.tier_value >= 6.5 or prof.is_revive or prof.strength >= 2 or prof.energy >= 2 or prof.draw >= 3
                ) else 0.0
                fills_burst = 1.0 if (prof.damage >= 15 or prof.strength >= 2 or prof.is_aoe_damage) else 0.0
                fills_def = 1.0 if (prof.block >= 12 or prof.heal_pct_or_flat > 0 or prof.is_revive) else 0.0
                fills_de = 1.0 if (prof.draw >= 2 or prof.energy >= 2) else 0.0
                out[ai] = [
                    is_counter_pot,
                    fills_burst,
                    fills_def,
                    fills_de,
                    is_pre_boss,
                    has_rem_elites,
                    has_maw,
                    empty_pot_ratio,
                    1.0 if pcost <= 60.0 else 0.0,
                    deck_lacks_pd,
                    0.0, 0.0,
                ]
            elif cmd == "leave_room":
                out[ai] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, has_maw, 0.0, 0.0, 0.0, 1.0 if has_maw > 0.5 else 0.0, 0.0]

    elif dec == "map_select":
        # v8.01 Strategic A10/A0 Visible-Map Routing Features (100% strict No-SL, mirrored 1:1 in PolicyLiveEncoder.cs):
        # Distinguishes Hard-Pool late hallways (row>=4), Early Elites (row<=7), safe back-half nodes (?/Rest/Shop),
        # forced-Elite traps vs escape routes (min_elites_path), and Campfire-before-Elite insurance!
        map_data = state.get("map") or cached_map or {}
        ch_by_coord = {(int(ch["col"]), int(ch["row"])): str(ch.get("type", "Monster")) for ch in (state.get("choices") or [])}
        p_st = state.get("player") or {}
        cur_pots = len(p_st.get("potions") or [])
        max_pots = max(1, int(p_st.get("max_potions", p_st.get("max_potion_slots", 2))))
        pot_ready = min(float(cur_pots) / float(max_pots), 1.0)
        asc_i = int(state.get("ascension", (state.get("context") or {}).get("ascension", 0)))
        is_a10 = 1.0 if asc_i >= 10 else 0.0
        act_norm = float(v5_info["act"]) / 3.0

        for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
            if cmd != "select_map_node" or not args:
                continue
            col_i, row_i = int(args.get("col", 0)), int(args.get("row", 0))
            ntype = ch_by_coord.get((col_i, row_i), "Monster")
            min_el, min_hm, max_rs, max_uk, dist_rs, dist_el = _map_path_dp(map_data, (col_i, row_i))
            is_hard_mob = 1.0 if (ntype == "Monster" and row_i >= 4) else 0.0
            is_early_el = 1.0 if (ntype == "Elite" and row_i <= 7) else 0.0
            is_safe_late = 1.0 if (row_i >= 4 and ntype in ("Unknown", "Event", "RestSite", "Shop", "Treasure")) else 0.0
            rest_before_el = 1.0 if dist_rs < dist_el else 0.0
            hp_danger = 1.0 if ((ntype == "Elite" or is_hard_mob > 0.5) and hp_ratio < 0.55) else 0.0
            out[ai] = [
                is_hard_mob,
                is_early_el,
                is_safe_late,
                min(min_el, 4) / 4.0,
                min(min_hm, 6) / 6.0,
                min(max_rs, 5) / 5.0,
                min(max_uk, 6) / 6.0,
                rest_before_el,
                hp_danger,
                pot_ready,
                is_a10,
                act_norm,
            ]

    elif dec == "card_reward":
        cards = state.get("cards") or []
        cards_by_idx = {int(c.get("index", i)): c for i, c in enumerate(cards)}
        act_v = v5_info["act"]
        deck_len = v5_info["deck_len"]
        max_rar = 0.0
        any_pd = 0.0
        all_plain_common = 1.0 if cards else 0.0
        for c in cards:
            cf = meta.get_card(str(c.get("id") or ""))
            if cf:
                rv = 1.0 if cf.rarity == "Rare" else (0.5 if cf.rarity == "Uncommon" else 0.2)
                if rv > max_rar:
                    max_rar = rv
                if cf.card_type == "Power" or cf.draw > 0:
                    any_pd = 1.0
                if cf.rarity != "Common" or cf.card_type == "Power" or cf.draw > 0:
                    all_plain_common = 0.0
        for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
            if cmd == "skip_card_reward":
                out[ai] = [
                    v5_info["deck_bloat"],
                    v5_info["basic_ratio"],
                    max_rar,
                    any_pd,
                    v5_info["has_paels_wing"],
                    act_v / 3.0,
                    1.0 if (act_v >= 2.0 and all_plain_common > 0.5) else 0.0,
                    1.0 if (act_v >= 3.0 and deck_len >= 22) else 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ]
            elif cmd == "select_card_reward" and args:
                c = cards_by_idx.get(int(args.get("card_index", -1))) or {}
                cf = meta.get_card(str(c.get("id") or ""))
                if cf:
                    is_plain_com = 1.0 if (cf.rarity == "Common" and cf.card_type != "Power" and cf.draw == 0) else 0.0
                    cp_n, owned, off_c = _draft_ownership_feats(c, state, meta)
                    out[ai] = [
                        1.0 if cf.card_type == "Power" else 0.0,
                        1.0 if cf.draw > 0 else 0.0,
                        1.0 if cf.hits >= 2 else 0.0,
                        1.0 if cf.is_aoe else 0.0,
                        v5_info["deck_bloat"],
                        v5_info["basic_ratio"],
                        is_plain_com,
                        act_v / 3.0,
                        1.0 if c.get("upgraded") else 0.0,
                        cp_n,
                        owned,
                        off_c,
                    ]

    elif dec in ("combat_play", "card_select"):
        src_cards = (state.get("hand") or []) if dec == "combat_play" else (state.get("cards") or [])
        c_by_idx = {int(c.get("index", i)): c for i, c in enumerate(src_cards)}

        # v8 Engine-Computed Public Combat Consequences (AlphaDefect ablation: +8.3% A10 WR; 0% SL leakage!):
        # Precompute exact End-of-Turn incoming HP loss & per-candidate survival / kill / HP-saved previews
        # into act_v5[5..11] (zero-shock isolated on combat_actor.act_v5_proj).
        if dec == "combat_play":
            p_now = state.get("player") or {}
            hp_now = float(p_now.get("hp", 50))
            max_hp_now = max(1.0, float(p_now.get("max_hp", 80)))
            p_pws = state.get("player_powers") or p_now.get("powers") or []
            blk_now = float(state.get("block", p_now.get("block", 0)))
            p_rels = {str(r.get("id") or "").upper() for r in (p_now.get("relics") or [])}
            has_intang = _power_amt(p_pws, "INTANGIBLE") > 0
            buf_cnt = int(_power_amt(p_pws, "BUFFER"))
            eot_blk_base = _power_amt(p_pws, "METALLICIZE") + _power_amt(p_pws, "PLATING")
            has_orich = any("ORICHALCUM" in rid for rid in p_rels)
            enemies_c = [e for e in (state.get("enemies") or []) if float(e.get("hp", 0)) > 0]
            e_by_idx = {int(e.get("index", i)): e for i, e in enumerate(enemies_c)}
            n_alive = len(enemies_c)

            # Collect per-enemy attack hits (exact engine-resolved per-hit damage & hit count)
            enemy_inc_hits: dict[int, list[float]] = {}
            for i_e, e in enumerate(enemies_c):
                eidx = int(e.get("index", i_e))
                hits_e: list[float] = []
                for it_e in (e.get("intents") or []):
                    if "attack" in str(it_e.get("type") or "").lower():
                        h_cnt = max(1, int(it_e.get("hits", 1)))
                        h_dmg = float(it_e.get("damage", 0))
                        if h_cnt > 1 and it_e.get("total_damage") is not None and h_dmg <= 0:
                            h_dmg = float(it_e.get("total_damage", 0)) / h_cnt
                        for _ in range(h_cnt):
                            if h_dmg > 0:
                                hits_e.append(1.0 if has_intang else h_dmg)
                enemy_inc_hits[eidx] = hits_e

            # Hand end-of-turn self-damage cards (Burn / Decay / Regret)
            hand_len = len(src_cards)
            hand_eot_blkable = 0.0
            hand_eot_unblk = 0.0
            for hc in src_cards:
                hcid = str(hc.get("id") or "").upper()
                if "BURN" in hcid:
                    d_b = 4.0 if hc.get("upgraded") else 2.0
                    hand_eot_blkable += 1.0 if has_intang else d_b
                elif "DECAY" in hcid:
                    hand_eot_blkable += 1.0 if has_intang else 2.0
                elif "REGRET" in hcid:
                    hand_eot_unblk += float(hand_len)

            def _sim_eot_loss(extra_blk: float, killed_eidxs: set[int], card_removed_id: str = "") -> float:
                cur_b = blk_now + extra_blk
                eot_b = eot_blk_base + (6.0 if (has_orich and cur_b <= 0.0) else 0.0)
                rem_b = cur_b + eot_b
                rem_buf = buf_cnt
                loss = 0.0
                # Blockable hand self-dmg (subtract removed Burn/Decay if played)
                hb = hand_eot_blkable
                hu = hand_eot_unblk
                if card_removed_id:
                    if "BURN" in card_removed_id:
                        hb = max(0.0, hb - (1.0 if has_intang else 2.0))
                    elif "DECAY" in card_removed_id:
                        hb = max(0.0, hb - (1.0 if has_intang else 2.0))
                    elif "REGRET" in card_removed_id:
                        hu = max(0.0, hu - float(hand_len))
                if hb > 0.0:
                    used = min(rem_b, hb)
                    rem_b -= used
                    unb = hb - used
                    if unb > 0.0:
                        if rem_buf > 0:
                            rem_buf -= 1
                        else:
                            loss += unb
                if hu > 0.0:
                    if rem_buf > 0:
                        rem_buf -= 1
                    else:
                        loss += hu
                for eidx_k, hlist in enemy_inc_hits.items():
                    if eidx_k in killed_eidxs:
                        continue
                    for hd in hlist:
                        used = min(rem_b, hd)
                        rem_b -= used
                        unb = hd - used
                        if unb > 0.0:
                            if rem_buf > 0:
                                rem_buf -= 1
                            else:
                                loss += unb
                return loss

            eot_loss_now = _sim_eot_loss(0.0, set())
            pots_by_idx = {int(pt.get("index", i)): pt for i, pt in enumerate(p_now.get("potions") or [])}

            for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
                c0 = c1 = c2 = c3 = c4 = 0.0
                extra_blk = 0.0
                hp_after = hp_now
                killed: set[int] = set()
                rem_cid = ""
                if cmd == "play_card" and args:
                    c = c_by_idx.get(int(args.get("card_index", -1)))
                    if c:
                        cid = str(c.get("id") or "").upper()
                        rem_cid = cid
                        cf = meta.get_card(str(c.get("id") or ""))
                        c0 = 1.0 if cid in UNBLOCKABLE_CURSES else 0.0
                        c1 = 1.0 if cid in ETERNAL_CURSES else 0.0
                        c2 = 1.0 if cid in EOT_DMG_STATUSES else 0.0
                        c3 = 1.0 if (cf and cf.card_type == "Power") else 0.0
                        c4 = 1.0 if (cf and cf.draw > 0) else 0.0
                        stats = c.get("stats") or {}
                        extra_blk = float(stats.get("calculatedblock") or stats.get("block") or 0)
                        live_dmg_b = float(stats.get("calculateddamage") or stats.get("damage") or 0)
                        dbt = {int(r["target_index"]): float(r.get("total_damage", r.get("damage", 0))) for r in (c.get("damage_by_target") or [])}
                        ttype = str(c.get("target_type", "Self"))
                        if ttype == "AnyEnemy" and "target_index" in args:
                            ti = int(args["target_index"])
                            te = e_by_idx.get(ti)
                            if te is not None:
                                ed = dbt.get(ti, live_dmg_b)
                                if ed > 0 and ed >= (float(te.get("hp", 1)) + float(te.get("block", 0))):
                                    killed.add(ti)
                        elif ttype == "AllEnemies":
                            for ti, te in e_by_idx.items():
                                ed = dbt.get(ti, live_dmg_b)
                                if ed > 0 and ed >= (float(te.get("hp", 1)) + float(te.get("block", 0))):
                                    killed.add(ti)
                elif cmd == "use_potion" and args:
                    pt = pots_by_idx.get(int(args.get("potion_index", -1)))
                    if pt:
                        prof = profile_potion(str(pt.get("id") or ""), meta)
                        extra_blk = float(prof.block)
                        if prof.heal_pct_or_flat > 0:
                            h_amt = prof.heal_pct_or_flat * max_hp_now if prof.heal_pct_or_flat <= 1.0 else prof.heal_pct_or_flat
                            hp_after = min(max_hp_now, hp_now + h_amt)
                        if prof.damage > 0:
                            if prof.is_aoe_damage:
                                for ti, te in e_by_idx.items():
                                    if prof.damage >= (float(te.get("hp", 1)) + float(te.get("block", 0))):
                                        killed.add(ti)
                            elif "target_index" in args:
                                ti = int(args["target_index"])
                                te = e_by_idx.get(ti)
                                if te is not None and prof.damage >= (float(te.get("hp", 1)) + float(te.get("block", 0))):
                                    killed.add(ti)

                eot_after = _sim_eot_loss(extra_blk, killed, rem_cid)
                hp_saved = max(-1.0, min(1.0, (eot_loss_now - eot_after) / 30.0))
                surv_after = 1.0 if hp_after > eot_after else 0.0
                saves_lethal = 1.0 if (hp_now <= eot_loss_now and hp_after > eot_after) else 0.0
                kill_frac = (len(killed) / float(n_alive)) if n_alive > 0 else 0.0
                wins_now = 1.0 if (n_alive > 0 and len(killed) >= n_alive) else 0.0
                out[ai] = [
                    c0, c1, c2, c3, c4,
                    min(eot_loss_now, 40.0) / 40.0,
                    min(eot_after, 40.0) / 40.0,
                    hp_saved,
                    surv_after,
                    saves_lethal,
                    kill_frac,
                    wins_now,
                ]
        else:
            for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
                if not args:
                    continue
                c = None
                if cmd == "select_cards":
                    first_idx = str(args.get("indices", "")).split(",")[0]
                    if first_idx.isdigit():
                        c = c_by_idx.get(int(first_idx))
                if not c:
                    continue
                cid = str(c.get("id") or "").upper()
                cf = meta.get_card(str(c.get("id") or ""))
                out[ai] = [
                    1.0 if cid in UNBLOCKABLE_CURSES else 0.0,
                    1.0 if cid in ETERNAL_CURSES else 0.0,
                    1.0 if cid in EOT_DMG_STATUSES else 0.0,
                    1.0 if (cf and cf.card_type == "Power") else 0.0,
                    1.0 if (cf and cf.draw > 0) else 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ]

    elif dec == "event_choice":
        opts_by_idx = {int(o["index"]): o for o in (state.get("options") or [])}
        for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
            if cmd != "choose_option" or not args:
                continue
            o = opts_by_idx.get(int(args.get("option_index", -1)))
            if not o:
                continue
            desc = (str(o.get("title") or "") + " " + str(o.get("description") or "")).lower()
            has_known_relic = bool(o.get("relic_id") or o.get("relic"))
            mentions_relic = ("relic" in desc) or ("遗物" in desc)
            has_cost = any(k in desc for k in ("lose", "damage", "curse", "hp", "gold", "失去", "伤害", "诅咒", "生命", "金币"))
            is_random_relic_gamble = 1.0 if (mentions_relic and not has_known_relic and has_cost) else 0.0
            is_curse_cost = 1.0 if ("curse" in desc or "诅咒" in desc) else 0.0
            is_hp_cost = 1.0 if (any(k in desc for k in ("lose", "damage", "失去", "伤害")) and ("hp" in desc or "生命" in desc or "damage" in desc or "伤害" in desc)) else 0.0
            is_safe_leave = 1.0 if (not has_cost and any(k in desc for k in ("leave", "continue", "proceed", "ignore", "离开", "继续", "无视"))) else 0.0
            out[ai] = [
                is_random_relic_gamble,
                1.0 if has_known_relic else 0.0,
                is_curse_cost,
                is_hp_cost,
                is_safe_leave,
                hp_ratio,
                is_pre_boss,
                1.0 if (is_random_relic_gamble > 0.5 and hp_ratio < 0.70) else 0.0,
                0.0, 0.0, 0.0, 0.0,
            ]

    return out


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
        for ent_kind, ent_id, tgt_relic_id, feats, opt_idx in encode_event_options(state, vocab, meta):
            add(
                _make_action_row("event_option", ent_kind, ent_id, tgt_relic_id, feats),
                "choose_option",
                {"option_index": opt_idx},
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
        # v6.0 Deterministic Reward-Order Hygiene: mask card/gold rewards while an on-obtain relic is unclaimed
        unclaimed_relics = {
            str(rw.get("id") or "").upper().replace("RELIC.", "")
            for rw in rewards
            if str(rw.get("reward_type") or rw.get("type") or "").lower() == "relic" and rw.get("can_claim", True)
        }
        block_cards = bool(unclaimed_relics & REWARD_RELIC_BEFORE_CARD)
        block_gold = bool(unclaimed_relics & REWARD_RELIC_BEFORE_GOLD)
        for rw in rewards:
            rtype = str(rw.get("reward_type") or rw.get("type") or "").lower()
            if block_cards and rtype in ("card", "specialcard"):
                continue
            if block_gold and rtype == "gold":
                continue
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
    cached_map: dict[str, Any] | None = None,
    cur_coord: tuple[int, int] | None = None,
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
    char_name = str(p.get("character") or p.get("character_id") or state.get("character") or "IRONCLAD").upper().replace("CHARACTER.", "")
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
        boss_sig_pws = get_boss_signature_powers(boss_info.get("id"))
        for ei, mid_str in enumerate(boss_mids[:MAX_ENEMIES]):
            enemy_ids[ei] = vocab.monster_id(mid_str)
            # present=1.0, full HP preview, non_atk=1.0; g_num[22]=0.0 (in_combat=False) marks this as Act Boss preview
            enemy_feats[ei] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 if len(boss_mids) == 1 else 0.0]
            for pi, pw_str in enumerate(boss_sig_pws[:MAX_ENEMY_POWERS]):
                enemy_pw_ids[ei][pi] = vocab.power_id(pw_str)
                enemy_pw_amts[ei][pi] = 1.0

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

    # Unified Candidate Actions + v5.1 Zero-Shock Macro & Action Context
    act_rows, act_payloads = build_candidate_actions(state, meta, vocab)
    g_v5, v5_info = _compute_v5_context(state, meta, cached_map=cached_map, cur_coord=cur_coord)
    act_v5 = _build_act_v5_rows(state, meta, act_payloads, v5_info, cached_map=cached_map)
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
        "g_v5": g_v5,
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
        "act_v5": act_v5,
        "act_mask": act_mask,
        "rem_tgt": _build_ooc_rem_target_mask(state, meta, act_payloads),
        "act_payloads": act_payloads,
        "decision": dec,
    }


def _build_ooc_rem_target_mask(
    state: dict[str, Any],
    meta: GameMetadata,
    act_payloads: list[tuple[str, dict[str, Any] | None]],
) -> list[bool]:
    """Label-only 3-tier out-of-combat single-card removal supervision mask (NEVER fed to model input!):
      Tier 0: Removable Curses (excluding eternal/unremovable curses)
      Tier 1: First non-curse removal is Basic Strike (when unupgraded Strikes >= 5 or > Defends)
      Tier 2: {unupgraded Basic Strike, unupgraded Basic Defend} equal pool
    """
    out = [False] * MAX_ACTIONS
    if str(state.get("decision") or "") != "card_select":
        return out
    if state.get("in_combat") or state.get("hand"):
        return out
    ctx_rt = str((state.get("context") or {}).get("room_type") or "")
    prompt_l = (str(state.get("prompt") or "") + " " + str(state.get("reason") or "")).lower()
    raw_min_s = int(state.get("min_select", 1))
    if raw_min_s != 1:
        return out
    if not (ctx_rt == "Shop" or any(w in prompt_l for w in ("remove", "移除"))):
        return out
    if any(w in prompt_l for w in ("transform", "变化", "upgrade", "升级", "enchant", "附魔", "exhaust", "消耗", "discard", "弃")):
        return out

    src_cards = state.get("cards") or []
    c_by_idx = {int(c.get("index", i)): c for i, c in enumerate(src_cards)}
    n_unup_strike = 0
    n_unup_defend = 0
    for c_all in src_cards:
        cid_a = str(c_all.get("id") or "").upper()
        cf_a = meta.get_card(str(c_all.get("id") or ""))
        crar_a = str(c_all.get("rarity") or (cf_a.rarity if cf_a else ""))
        ctype_a = str(c_all.get("type") or (cf_a.card_type if cf_a else ""))
        if crar_a == "Basic" and not bool(c_all.get("upgraded")):
            if ctype_a == "Attack" and "STRIKE" in cid_a:
                n_unup_strike += 1
            elif ctype_a == "Skill" and "DEFEND" in cid_a:
                n_unup_defend += 1
    prefer_first_strike = n_unup_strike >= 5 or n_unup_strike > n_unup_defend

    curse_idxs: list[int] = []
    first_strike_idxs: list[int] = []
    basic_idxs: list[int] = []
    for ai, (cmd, args) in enumerate(act_payloads[:MAX_ACTIONS]):
        if cmd != "select_cards" or not args:
            continue
        first_idx = str(args.get("indices", "")).split(",")[0]
        if not first_idx.isdigit():
            continue
        c = c_by_idx.get(int(first_idx))
        if not c:
            continue
        cid = str(c.get("id") or "").upper()
        cf = meta.get_card(str(c.get("id") or ""))
        ctype = str(c.get("type") or (cf.card_type if cf else ""))
        crar = str(c.get("rarity") or (cf.rarity if cf else ""))
        if ctype == "Curse" and cid not in ETERNAL_CURSES:
            curse_idxs.append(ai)
        elif crar == "Basic" and not bool(c.get("upgraded")) and ctype in ("Attack", "Skill"):
            basic_idxs.append(ai)
            if prefer_first_strike and ctype == "Attack" and "STRIKE" in cid:
                first_strike_idxs.append(ai)

    chosen = curse_idxs or first_strike_idxs or basic_idxs
    for ai in chosen:
        out[ai] = True
    return out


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
