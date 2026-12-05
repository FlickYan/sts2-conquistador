"""Pure-Factual, Patch-Resilient Ancient Blessing & Boss-Preview Feature Module for RL (v4.10+).

Design Philosophy ("Machine Learning" — Pure RL without subjective human score bias!):
  - In-game human guidance lives in the C# Mod (`AncientBlessingEvaluator.cs`, `ActStrategyPlanner.cs`)
    backed by `configs/ancient_rules.json` and `configs/boss_counter_rules.json`.
  - For RL training (`v4.10+`), this module feeds ONLY **100% objective, factual, human-visible
    observables** into the policy network — NEVER hard-coded subjective human opinion scores!
    Let PPO + SIL discover the true optimal A0 & A10 policies (including all 6 A10 double-boss
    sequences) purely from experience.

What this module removes from the RL blindfold (ZERO architecture change; 100% v4.9 weight-compatible):
  1. Exact Ancient Relic Identity: routes Ancient options to `entity_kind="relic"` + `vocab.relic_id`
     so the policy directly uses its learned `relic_emb` instead of sharing one blank `ev_id`.
  2. Exact Visible Act Map Lookahead: computes reachable Shops, max Shops on a single path,
     Early Shops, Elites, Campfires, and Unknowns from the visible current-Act map (strict No-SL).
  3. Objective Mechanic Signals (16-dim `ACTION_NUM_DIM`): factual energy/draw/curse/removal/
     upgrade/relic/card/HP/MaxHP/Gold/will_kill + factual map counts. Patch-safe: any newly added
     or rebalanced Ancient relic is parsed dynamically from its live `vars` and text.
  4. Boss Signature Power Preview (`get_boss_signature_powers`): feeds each Act Boss's verified
     `sts2.dll` signature powers (e.g. `SLIPPERY_POWER`, `SANDPIT_POWER`, `PAINFUL_STABS_POWER`,
     `ARTIFACT_POWER`) into `v4_obs.py`'s existing `enemy_pw_ids` preview slots outside combat.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metadata import GameMetadata
from .v4_vocab import UNK_ID, EntityVocab

_DEFAULT_BOSS_RULES_PATH = Path(__file__).resolve().parents[2] / "configs" / "boss_counter_rules.json"
_BOSS_RULES_CACHE: dict[str, dict[str, Any]] | None = None

# Objective mechanic sets verified directly from `gamebin/raw/sts2.dll` (NO subjective tier scores!)
_ENERGY_GRANT_RELICS = frozenset({
    "VERY_HOT_COCOA", "RADIANT_PEARL", "ECTOPLASM", "SOZU", "PHILOSOPHERS_STONE",
    "VELVET_CHOKER", "BLOOD_SOAKED_ROSE", "WHISPERING_EARRING", "SPIKED_GAUNTLETS",
    "BLESSED_ANTLER", "PUMPKIN_CANDLE", "SEAL_OF_GOLD", "PAELS_FLESH", "PAELS_TEARS",
    "PRISMATIC_GEM", "BOOMING_CONCH",
})
_DRAW_GAIN_RELICS = frozenset({"PAELS_BLOOD", "SNECKO_EYE", "BEAUTIFUL_BRACELET", "IRON_CLUB", "SERE_TALON"})
_DRAW_PENALTY_RELICS = frozenset({"BIG_MUSHROOM", "BLESSED_ANTLER", "PRESERVED_FOG"})
_ETERNAL_OR_SEVERE_POLLUTION_RELICS = frozenset({
    "LORDS_PARASOL",      # Forces all shop cards into deck
    "DISTINGUISHED_CAPE", # Adds 2 random curses
    "BLOOD_SOAKED_ROSE",  # Adds 2-cost Eternal Enthralled
    "CURSED_PEARL",       # Adds Eternal Unplayable Greed
    "PAELS_TOOTH",        # Temporarily removes 5 cards from deck
})
_MILD_POLLUTION_RELICS = frozenset({
    "BIIIG_HUG", "PRESERVED_FOG", "NEOWS_BONES", "LARGE_CAPSULE", "HEFTY_TABLET", "CALLING_BELL",
})
_REMOVE_TRANSFORM_RELICS = frozenset({
    "PRECISE_SCISSORS", "PRECARIOUS_SHEARS", "EMPTY_CAGE", "MEAT_CLEAVER",
    "ASTROLABE", "NEW_LEAF", "LEAFY_POULTICE", "BIIIG_HUG", "PRESERVED_FOG", "PANDORAS_BOX",
})
_UPGRADE_ENCHANT_RELICS = frozenset({
    "POMANDER", "YUMMY_COOKIE", "SILKEN_TRESS", "SILVER_CRUCIBLE", "JEWELRY_BOX",
    "ELECTRIC_SHRYMP", "TRI_BOOMERANG", "PAELS_GROWTH", "NUTRITIOUS_SOUP",
    "WAR_HAMMER", "GLITTER", "SAND_CASTLE", "NEOWS_TALISMAN", "PAELS_CLAW",
})
_RELIC_OR_POTION_RELICS = frozenset({
    "DELICATE_FROND", "SMALL_CAPSULE", "LARGE_CAPSULE", "TOY_BOX", "CALLING_BELL",
    "NEOWS_BONES", "LAVA_ROCK", "BLACK_STAR", "PAELS_WING", "TOUCH_OF_OROBAS",
    "ALCHEMICAL_COFFER", "PHIAL_HOLSTER", "NEOWS_SACRIFICE", "LOST_COFFER",
})
_CARD_OR_TUTOR_RELICS = frozenset({
    "SERE_TALON", "JEWELRY_BOX", "CHOICES_PARADOX", "LEAD_PAPERWEIGHT",
    "HEFTY_TABLET", "ARCANE_SCROLL", "GLASS_EYE", "DUSTY_TOME", "TANXS_WHISTLE",
    "SCROLL_BOXES", "SEA_GLASS", "KALEIDOSCOPE", "STORYBOOK", "DOWSING_ROD",
})


def load_boss_rules(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load factual Boss metadata (`signature_powers`, etc.) from `configs/boss_counter_rules.json`."""
    global _BOSS_RULES_CACHE
    if path is None and _BOSS_RULES_CACHE is not None:
        return _BOSS_RULES_CACHE
    target = path or _DEFAULT_BOSS_RULES_PATH
    bosses: dict[str, dict[str, Any]] = {}
    try:
        if target.exists():
            data = json.loads(target.read_text(encoding="utf-8"))
            for k, v in (data.get("bosses") or {}).items():
                bosses[str(k).upper()] = dict(v)
    except Exception:
        bosses = {}
    if path is None:
        _BOSS_RULES_CACHE = bosses
    return bosses


def get_boss_signature_powers(boss_id: str | None) -> list[str]:
    """Return `sts2.dll`-verified signature Power IDs for out-of-combat Boss preview in `v4_obs.py`."""
    if not boss_id:
        return []
    key = str(boss_id).upper().replace("ENCOUNTER.", "")
    rule = load_boss_rules().get(key)
    if not rule:
        return []
    return [str(p) for p in (rule.get("signature_powers") or []) if p]


@dataclass(frozen=True)
class ActMapLookahead:
    """Strictly human-visible remaining node counts on the current Act map."""
    shops: int = 0
    max_shops_single_path: int = 0
    early_shops: int = 0
    elites: int = 0
    campfires: int = 0
    unknowns: int = 0
    combats: int = 0


def scan_act_map(map_data: dict[str, Any] | None, current_coord: dict[str, Any] | None = None) -> ActMapLookahead:
    """Scan reachable Act map nodes from current coord (or Act start row 0) via DAG DP."""
    if not map_data or not isinstance(map_data, dict):
        return ActMapLookahead()

    nodes: dict[tuple[int, int], dict[str, Any]] = {}
    for row_nodes in map_data.get("rows") or []:
        if isinstance(row_nodes, list):
            for n in row_nodes:
                if isinstance(n, dict) and "col" in n and "row" in n:
                    nodes[(int(n["col"]), int(n["row"]))] = n
    if not nodes:
        return ActMapLookahead()

    starts: list[tuple[int, int]] = []
    if current_coord and "col" in current_coord and "row" in current_coord:
        cur = nodes.get((int(current_coord["col"]), int(current_coord["row"])))
        if cur:
            for ch in cur.get("children") or []:
                c_xy = (int(ch["col"]), int(ch["row"]))
                if c_xy in nodes:
                    starts.append(c_xy)
    if not starts:
        starts = [xy for xy in nodes if xy[1] == 0]
    if not starts:
        return ActMapLookahead()

    visited: set[tuple[int, int]] = set(starts)
    stack = list(starts)
    reachable: list[tuple[int, int]] = []
    while stack:
        xy = stack.pop()
        reachable.append(xy)
        for ch in nodes[xy].get("children") or []:
            nxt = (int(ch["col"]), int(ch["row"]))
            if nxt in nodes and nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)

    shops = early_shops = elites = campfires = unknowns = combats = 0
    for xy in reachable:
        ntype = str(nodes[xy].get("type") or "")
        if ntype == "Shop":
            shops += 1
            if xy[1] <= 6:
                early_shops += 1
        elif ntype == "Elite":
            elites += 1
        elif ntype == "RestSite":
            campfires += 1
        elif ntype == "Unknown":
            unknowns += 1
        elif ntype == "Monster":
            combats += 1

    max_shops_dp: dict[tuple[int, int], int] = {}
    for xy in sorted(reachable, key=lambda p: p[1], reverse=True):
        best_child = 0
        for ch in nodes[xy].get("children") or []:
            nxt = (int(ch["col"]), int(ch["row"]))
            if nxt in max_shops_dp:
                best_child = max(best_child, max_shops_dp[nxt])
        self_shop = 1 if str(nodes[xy].get("type") or "") == "Shop" else 0
        max_shops_dp[xy] = self_shop + best_child

    max_single_path_shops = max((max_shops_dp.get(s, 0) for s in starts), default=0)
    return ActMapLookahead(
        shops=shops,
        max_shops_single_path=max_single_path_shops,
        early_shops=early_shops,
        elites=elites,
        campfires=campfires,
        unknowns=unknowns,
        combats=combats,
    )


def resolve_option_relic_id(opt: dict[str, Any], vocab: EntityVocab) -> tuple[str | None, int]:
    """Resolve an event option's Relic entry name (e.g. `RUNIC_PYRAMID`) and vocab index."""
    cand = str(opt.get("relic_id") or "").strip().upper().replace("RELIC.", "")
    if not cand:
        tk = str(opt.get("text_key") or "")
        if tk:
            cand = tk.split(".")[-1].strip().upper()
    if not cand:
        return None, UNK_ID

    full_key = f"RELIC.{cand}"
    if full_key in vocab.relics:
        return cand, vocab.relics[full_key]
    if cand in vocab.relics:
        return cand, vocab.relics[cand]
    if opt.get("relic_id"):
        return cand, UNK_ID
    return None, UNK_ID


def _extract_num(text: str, vars_dict: dict[str, Any], var_keys: tuple[str, ...], regexes: tuple[str, ...]) -> float:
    for vk in var_keys:
        if vk in vars_dict:
            try:
                return float(vars_dict[vk])
            except Exception:
                pass
        for k, v in vars_dict.items():
            if k.lower() == vk.lower():
                try:
                    return float(v)
                except Exception:
                    pass
    for rx in regexes:
        m = re.search(rx, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                pass
    return 0.0


def encode_event_options(
    state: dict[str, Any],
    vocab: EntityVocab,
    meta: GameMetadata,
) -> list[tuple[str, int, list[float], int]]:
    """Encode all unlocked `event_choice` options into 100% factual `(entity_kind, entity_id, feats_16, opt_idx)`.

    Zero subjective human priors — every single slot is an objective game mechanic or visible map fact.
    100% compatible with `ACTION_NUM_DIM = 16` and `v4.9` checkpoints!
    """
    ev_id = vocab.event_id(state.get("event_name") or state.get("event_id") or "")
    opts = [o for o in (state.get("options") or []) if not o.get("is_locked")]
    if not opts:
        return []

    ctx = state.get("context") or {}
    p = state.get("player") or {}
    max_hp = max(1.0, float(p.get("max_hp", 80)))
    gold = float(p.get("gold", 0))
    is_ancient = 1.0 if state.get("is_ancient") else 0.0
    m = scan_act_map(state.get("map"), ctx.get("coord"))

    map_shop_feat = min(m.max_shops_single_path, 3) / 3.0
    map_early_shop_feat = min(m.early_shops, 2) / 2.0
    map_elite_feat = min(m.elites, 4) / 4.0
    map_camp_feat = min(m.campfires, 4) / 4.0

    encoded: list[tuple[str, int, list[float], int]] = []
    for o in opts:
        title = str(o.get("title") or "")
        desc_raw = str(o.get("description") or "")
        desc = f"{title} {desc_raw}".lower()
        vars_dict = o.get("vars") or {}
        will_kill = bool(o.get("will_kill", False))

        rid, r_vocab_id = resolve_option_relic_id(o, vocab)
        if r_vocab_id != UNK_ID:
            ent_kind, ent_id = "relic", r_vocab_id
        else:
            ent_kind, ent_id = "event", ev_id

        energy_sig = 1.0 if (
            rid in _ENERGY_GRANT_RELICS or "energy" in desc or "能量" in desc or "energyicons" in desc
        ) else 0.0

        draw_sig = 0.0
        if rid in _DRAW_GAIN_RELICS:
            draw_sig = 1.0
        elif rid == "FIDDLE":
            draw_sig = -0.5  # Factual mixed mechanic: +2 turn-start draw, 0 in-turn draw
        elif rid in _DRAW_PENALTY_RELICS:
            draw_sig = -1.0
        elif "draw" in desc or "抽" in desc:
            draw_sig = -0.8 if ("fewer" in desc or "less" in desc or "少抽" in desc or "不再能抽" in desc) else 0.8

        curse_sig = 0.0
        if rid in _ETERNAL_OR_SEVERE_POLLUTION_RELICS:
            curse_sig = 1.0
        elif rid in _MILD_POLLUTION_RELICS:
            curse_sig = 0.6
        elif any(w in desc for w in ("curse", "诅咒", "贪婪", "执迷", "愚行", "受伤")):
            curse_sig = 0.75

        rem_sig = 1.0 if (
            rid in _REMOVE_TRANSFORM_RELICS
            or any(w in desc for w in ("remove", "移除", "transform", "变化", "烹饪", "cook"))
        ) else 0.0

        up_sig = 1.0 if (
            rid in _UPGRADE_ENCHANT_RELICS
            or any(w in desc for w in ("upgrade", "升级", "enchant", "附魔"))
        ) else 0.0

        rel_pot_sig = 1.0 if (
            rid in _RELIC_OR_POTION_RELICS
            or any(w in desc for w in ("relic", "遗物", "potion", "药水"))
        ) else 0.0

        card_sig = 1.0 if (
            rid in _CARD_OR_TUTOR_RELICS
            or any(w in desc for w in ("rare", "稀有", "colorless", "无色", "card", "牌"))
        ) else 0.0

        hp_heal = _extract_num(desc, vars_dict, ("Heal",), (r"heal\s*(\d+)", r"恢?回复\s*(\d+)"))
        hp_loss = _extract_num(desc, vars_dict, ("HpLoss", "Damage"), (r"lose\s*(\d+)\s*hp", r"失去\s*(\d+)\s*点生命", r"take\s*(\d+)\s*damage"))
        hp_delta_norm = -1.0 if will_kill else max(-1.0, min(1.0, (hp_heal - hp_loss) / max_hp))

        max_hp_val = _extract_num(desc, vars_dict, ("MaxHp",), (r"(\d+)\s*max hp", r"最大生命[^\d]{0,4}(\d+)"))
        if any(w in desc for w in ("lose", "失去", "降低")) and ("max hp" in desc or "最大生命" in desc):
            max_hp_val = -abs(max_hp_val)
        max_hp_norm = max(-1.0, min(1.0, max_hp_val / 35.0))

        gold_val = _extract_num(desc, vars_dict, ("Gold",), (r"(\d+)\s*gold", r"(\d+)\s*金币"))
        if any(w in desc for w in ("lose", "pay", "失去", "花费")) and ("gold" in desc or "金币" in desc):
            gold_val = -abs(gold_val)
        if "失去所有金币" in desc or "lose all gold" in desc:
            gold_val = -gold
        gold_norm = max(-1.0, min(1.0, gold_val / 400.0))

        feats = [
            is_ancient,                     # [0] factual: Ancient blessing vs normal event
            int(o["index"]) / 5.0,          # [1] factual: option slot index
            energy_sig,                     # [2] factual: grants energy
            draw_sig,                       # [3] factual: draw gain (+1) vs draw penalty/lock (-1)
            curse_sig,                      # [4] factual: curse / eternal curse / deck pollution
            rem_sig,                        # [5] factual: card removal / transform / cook
            up_sig,                         # [6] factual: upgrade / enchant
            rel_pot_sig,                    # [7] factual: relic / potion / potion-slot gain
            card_sig,                       # [8] factual: card / rare / colorless / tutor gain
            hp_delta_norm,                  # [9] factual: net HP delta (-1 if will_kill)
            max_hp_norm,                    # [10] factual: net MaxHP delta
            gold_norm,                      # [11] factual: net Gold delta
            map_shop_feat,                  # [12] factual: max single-path shops on visible Act map
            map_early_shop_feat,            # [13] factual: early shops on visible Act map
            map_elite_feat,                 # [14] factual: reachable elites on visible Act map
            map_camp_feat,                  # [15] factual: reachable campfires on visible Act map
        ]
        encoded.append((ent_kind, ent_id, feats, int(o["index"])))

    return encoded
