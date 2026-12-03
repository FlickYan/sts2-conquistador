"""Version-adaptive entity & state feature encoder for Neural Value / Policy training.

Uses continuous numerical & semantic attributes extracted dynamically from
`data/meta/latest.json` rather than fragile hardcoded card-ID one-hot indices,
ensuring balance updates and newly added cards generalize immediately.
"""
from __future__ import annotations

from typing import Any

from .metadata import CardFeatures, GameMetadata

CARD_TYPES = ("Attack", "Skill", "Power", "Status", "Curse")
CARD_RARITIES = ("Basic", "Common", "Uncommon", "Rare", "Special", "Curse", "Status")
GAME_MODES = ("standard", "blitz", "dread")

CARD_FEAT_DIM = 28
GLOBAL_FEAT_DIM = 22
PLAYER_POWER_DIM = 26
MACRO_RELIC_DIM = 20
COMBAT_RELIC_DIM = 28


def encode_player_powers(state: dict[str, Any], meta: GameMetadata) -> list[float]:
    """Encode player's active combat buffs/debuffs into a 26-dim version-adaptive vector."""
    pws = state.get("player_powers") or []
    amt_by_id: dict[str, float] = {}
    buff_cnt = 0.0
    debuff_cnt = 0.0
    for pw in pws:
        pid = str(pw.get("id") or "").upper()
        amt = float(pw.get("amount", 0))
        amt_by_id[pid] = amt
        pmeta = meta.powers.get(str(pw.get("id") or ""))
        if pmeta:
            if pmeta.get("type") == "Debuff":
                debuff_cnt += 1.0
            else:
                buff_cnt += 1.0

    def exact_or_suffix(key: str, scale: float) -> float:
        # Prefer exact STS2 power ID (e.g. POWER.STRENGTH_POWER) to avoid false matches like STRENGTH_DOWN_POWER
        exact1 = f"POWER.{key}_POWER"
        exact2 = f"POWER.{key}"
        if exact1 in amt_by_id:
            return max(-1.0, min(amt_by_id[exact1] / scale, 2.0))
        if exact2 in amt_by_id:
            return max(-1.0, min(amt_by_id[exact2] / scale, 2.0))
        for k, v in amt_by_id.items():
            if k.endswith(f".{key}_POWER") or k.endswith(f".{key}"):
                return max(-1.0, min(v / scale, 2.0))
        return 0.0

    def has_pw(key: str) -> float:
        exact1 = f"POWER.{key}_POWER"
        exact2 = f"POWER.{key}"
        if exact1 in amt_by_id or exact2 in amt_by_id:
            return 1.0
        return 1.0 if any(k.endswith(f".{key}_POWER") or k.endswith(f".{key}") for k in amt_by_id) else 0.0

    vec = [
        exact_or_suffix("STRENGTH", 15.0),
        exact_or_suffix("DEXTERITY", 15.0),
        exact_or_suffix("VULNERABLE", 5.0),
        exact_or_suffix("WEAK", 5.0),
        exact_or_suffix("FRAIL", 5.0),
        exact_or_suffix("ARTIFACT", 5.0),
        exact_or_suffix("PLATING", 20.0),
        exact_or_suffix("THORNS", 15.0),
        exact_or_suffix("REGEN", 15.0),
        exact_or_suffix("RITUAL", 10.0),
        exact_or_suffix("VIGOR", 20.0),
        exact_or_suffix("INTANGIBLE", 3.0),
        has_pw("CONFUSED"),
        has_pw("NO_DRAW"),
        has_pw("BARRICADE"),
        has_pw("CORRUPTION"),
        exact_or_suffix("FEEL_NO_PAIN", 10.0),
        exact_or_suffix("DARK_EMBRACE", 5.0),
        exact_or_suffix("DEMON_FORM", 10.0),
        exact_or_suffix("JUGGERNAUT", 15.0),
        exact_or_suffix("RUPTURE", 10.0),
        exact_or_suffix("FLAME_BARRIER", 15.0),
        exact_or_suffix("RAGE", 15.0),
        exact_or_suffix("STAMPEDE", 3.0),
        min(buff_cnt, 10.0) / 10.0,
        min(debuff_cnt, 6.0) / 6.0,
    ]
    assert len(vec) == PLAYER_POWER_DIM
    return vec


def encode_relic_features(state: dict[str, Any], meta: GameMetadata, for_combat: bool = True) -> list[float]:
    """Encode held relics, rule-changing special-ability relics & live counters into 28-dim (combat) or 20-dim (macro)."""
    p = state.get("player") or {}
    relics = p.get("relics") or []
    ctx = state.get("context") or {}
    room_type = str(ctx.get("room_type", "Monster"))

    n_rel = float(len(relics))
    n_boss = 0.0
    n_rare = 0.0
    has_energy = 0.0
    has_draw = 0.0
    has_str = 0.0
    has_blk = 0.0
    has_exhaust = 0.0
    has_heal = 0.0
    has_vuln_weak = 0.0
    has_burning_blood = 0.0
    # Special rule-changing ability relics (affect both macro drafting & combat sequencing)
    has_pyramid = 0.0
    has_snecko = 0.0
    has_ice_cream = 0.0
    has_mummified = 0.0
    has_orichalcum = 0.0
    has_choker = 0.0
    has_attack_chain = 0.0  # Kunai / Shuriken / Ornamental Fan
    has_paper_phrog_or_brimstone = 0.0
    counter_sum = 0.0

    # Live combat counter triggers & tactical constraints
    pen_nib_ready = 0.0
    nunchaku_near = 0.0
    flower_near = 0.0
    attack_chain_cnt = 0.0
    pocketwatch_or_art_of_war = 0.0
    tungsten_or_clay_or_skull = 0.0
    counter_ready_high = 0.0

    for r in relics:
        rid = str(r.get("id") or "").upper()
        rm = meta.relics.get(str(r.get("id") or "")) or {}
        rarity = str(rm.get("rarity", ""))
        desc = str(rm.get("desc_en") or "").lower()
        cnt = r.get("counter")

        if rarity == "Boss":
            n_boss += 1.0
        elif rarity == "Rare":
            n_rare += 1.0
        if "BURNING_BLOOD" in rid or "BLACK_BLOOD" in rid:
            has_burning_blood = 1.0
        if "start of each turn" in desc and "energy" in desc:
            has_energy = 1.0
        if "draw" in desc:
            has_draw = 1.0
        if "strength" in desc:
            has_str = 1.0
        if "block" in desc:
            has_blk = 1.0
        if "exhaust" in desc or "CHARONS_ASHES" in rid:
            has_exhaust = 1.0
        if "heal" in desc:
            has_heal = 1.0
        if "vulnerable" in desc or "weak" in desc:
            has_vuln_weak = 1.0

        # Rule-changing special ability relics
        if "RUNIC_PYRAMID" in rid:
            has_pyramid = 1.0
        if "SNECKO_EYE" in rid:
            has_snecko = 1.0
        if "ICE_CREAM" in rid:
            has_ice_cream = 1.0
        if "MUMMIFIED_HAND" in rid:
            has_mummified = 1.0
        if "ORICHALCUM" in rid:
            has_orichalcum = 1.0
        if "VELVET_CHOKER" in rid:
            has_choker = 1.0
        if "KUNAI" in rid or "SHURIKEN" in rid or "ORNAMENTAL_FAN" in rid:
            has_attack_chain = 1.0
            if isinstance(cnt, (int, float)) and cnt >= 0:
                attack_chain_cnt = max(attack_chain_cnt, min(float(cnt), 3.0) / 3.0)
        if "PAPER_PHROG" in rid or "BRIMSTONE" in rid:
            has_paper_phrog_or_brimstone = 1.0
        if "POCKETWATCH" in rid or "ART_OF_WAR" in rid:
            pocketwatch_or_art_of_war = 1.0
        if "TUNGSTEN_ROD" in rid or "SELF_FORMING_CLAY" in rid or "RED_SKULL" in rid:
            tungsten_or_clay_or_skull = 1.0

        if isinstance(cnt, (int, float)) and cnt >= 0:
            counter_sum += float(cnt)
            if "PEN_NIB" in rid and cnt == 9:
                pen_nib_ready = 1.0
                counter_ready_high = 1.0
            elif "NUNCHAKU" in rid and cnt >= 8:
                nunchaku_near = 1.0
                counter_ready_high = 1.0
            elif "HAPPY_FLOWER" in rid and cnt == 2:
                flower_near = 1.0
                counter_ready_high = 1.0
            elif ("KUNAI" in rid or "SHURIKEN" in rid or "ORNAMENTAL_FAN" in rid) and cnt == 2:
                counter_ready_high = 1.0

    macro_vec = [
        min(n_rel, 20.0) / 20.0,
        min(n_boss, 4.0) / 4.0,
        min(n_rare, 6.0) / 6.0,
        has_burning_blood,
        has_energy,
        has_draw,
        has_str,
        has_blk,
        has_exhaust,
        has_heal,
        has_vuln_weak,
        has_pyramid,
        has_snecko,
        has_ice_cream,
        has_mummified,
        has_orichalcum,
        has_choker,
        has_attack_chain,
        has_paper_phrog_or_brimstone,
        min(counter_sum, 30.0) / 30.0,
    ]
    assert len(macro_vec) == MACRO_RELIC_DIM
    if not for_combat:
        return macro_vec

    room_code = 1.0 if room_type == "Boss" else (0.5 if room_type == "Elite" else 0.0)
    combat_vec = macro_vec + [
        pen_nib_ready,
        nunchaku_near,
        flower_near,
        attack_chain_cnt,
        pocketwatch_or_art_of_war,
        tungsten_or_clay_or_skull,
        counter_ready_high,
        room_code,
    ]
    assert len(combat_vec) == COMBAT_RELIC_DIM
    return combat_vec


def encode_card(card: dict[str, Any], meta: GameMetadata) -> list[float]:
    """Encode any card dict into a fixed 28-dim version-adaptive float vector."""
    cid = card.get("id", "")
    upgraded = bool(card.get("upgraded", False))
    cf: CardFeatures | None = meta.get_card(cid)
    if cf is None:
        return [0.0] * CARD_FEAT_DIM

    # Shop cards use `card_cost` for energy cost and `cost` for gold price!
    raw_cost = card.get("card_cost") if card.get("card_cost") is not None else card.get("cost")
    cost = float(raw_cost if raw_cost is not None else (cf.upgraded_cost if upgraded else cf.cost))
    dmg = (cf.upgraded_damage if upgraded else cf.damage) * cf.hits
    blk = cf.upgraded_block if upgraded else cf.block

    type_oh = [1.0 if cf.card_type == t else 0.0 for t in CARD_TYPES]
    rarity_oh = [1.0 if cf.rarity == r else 0.0 for r in CARD_RARITIES]

    vec = [
        min(cost, 5.0) / 5.0,
        1.0 if cf.is_x_cost else 0.0,
        1.0 if upgraded else 0.0,
        min(dmg, 40.0) / 40.0,
        min(blk, 40.0) / 40.0,
        min(cf.draw, 5.0) / 5.0,
        min(cf.energy_gain, 3.0) / 3.0,
        min(cf.heal, 15.0) / 15.0,
        min(cf.hits, 5.0) / 5.0,
        1.0 if cf.is_aoe else 0.0,
        1.0 if cf.applies_vulnerable else 0.0,
        1.0 if cf.applies_weak else 0.0,
        1.0 if cf.gains_strength else 0.0,
        1.0 if cf.exhausts else 0.0,
        1.0 if cf.is_scaling else 0.0,
        1.0 if cf.is_curse_or_status else 0.0,
    ] + type_oh + rarity_oh
    assert len(vec) == CARD_FEAT_DIM
    return vec


def encode_deck_pooled(deck: list[dict[str, Any]], meta: GameMetadata) -> list[float]:
    """Mean + Max pooling over all cards in a deck (56 dims, permutation-invariant)."""
    if not deck:
        return [0.0] * (CARD_FEAT_DIM * 2)
    vecs = [encode_card(c, meta) for c in deck]
    n = float(len(vecs))
    mean_v = [sum(v[i] for v in vecs) / n for i in range(CARD_FEAT_DIM)]
    max_v = [max(v[i] for v in vecs) for i in range(CARD_FEAT_DIM)]
    return mean_v + max_v


def encode_global_state(state: dict[str, Any]) -> list[float]:
    """Encode macro & combat global context into a fixed 22-dim float vector."""
    p = state.get("player") or {}
    ctx = state.get("context") or {}
    hp = float(p.get("hp", 0))
    max_hp = max(1.0, float(p.get("max_hp", 80)))
    block = float(p.get("block", 0))
    gold = float(p.get("gold", 0))
    act = float(ctx.get("act", state.get("act", 1)))
    floor = float(ctx.get("floor", state.get("floor", 0)))
    asc = float(state.get("ascension", 10))
    gmode = str(state.get("game_mode", "standard")).lower()
    mode_oh = [1.0 if gmode == m else 0.0 for m in GAME_MODES]
    players = state.get("players") or [p]

    enemies = [e for e in (state.get("enemies") or []) if int(e.get("hp", 0)) > 0]
    incoming = 0.0
    total_enemy_hp = 0.0
    for e in enemies:
        total_enemy_hp += float(e.get("hp", 0)) + float(e.get("block", 0))
        for intent in e.get("intents") or []:
            if "total_damage" in intent:
                incoming += float(intent["total_damage"])
            elif "damage" in intent:
                incoming += float(intent["damage"]) * float(intent.get("hits", 1))

    vec = [
        hp / max_hp,
        min(max_hp, 150.0) / 150.0,
        min(block, 60.0) / 60.0,
        min(gold, 600.0) / 600.0,
        act / 3.0,
        floor / 17.0,
        asc / 10.0,
        min(float(len(players)), 4.0) / 4.0,
        min(float(state.get("energy", 0)), 6.0) / 6.0,
        min(float(state.get("max_energy", 3)), 6.0) / 6.0,
        min(float(state.get("round", 0)), 15.0) / 15.0,
        min(float(len(p.get("deck") or [])), 45.0) / 45.0,
        min(float(len(p.get("relics") or [])), 25.0) / 25.0,
        min(float(len(p.get("potions") or [])), 5.0) / 5.0,
        min(float(p.get("max_potions", 2)), 5.0) / 5.0,
        min(float(state.get("draw_pile_count", 0)), 35.0) / 35.0,
        min(float(state.get("discard_pile_count", 0)), 35.0) / 35.0,
        min(incoming, 60.0) / 60.0,
        min(total_enemy_hp, 400.0) / 400.0,
    ] + mode_oh
    assert len(vec) == GLOBAL_FEAT_DIM
    return vec


def encode_macro_observation(state: dict[str, Any], meta: GameMetadata) -> list[float]:
    """78-dim macro state vector (22 global + 56 deck mean/max pooled) for Value Network V(s)."""
    p = state.get("player") or {}
    return encode_global_state(state) + encode_deck_pooled(list(p.get("deck") or []), meta)
