"""Dedicated, Patch-Resilient Ancient Blessing & Event Feature Module for STS2 RL (v4.10+).

Mirrors `src/Sts2AssistantMod/AncientBlessingEvaluator.cs` and loads the exact same shared
external ruleset `configs/ancient_rules.json`, ensuring the RL policy and the in-game C# Mod
share one source of truth for all F1 (Neow), F2 (Orobas / Pael / Tezcatara), F3 (Nonupeipe /
Tanx / Vakuu), and Shared (Darv) Ancient blessings.

Why this module is isolated & data-driven:
  1. STS2 is in active Early Access: Ancient blessings are frequently added, retired, or rebalanced.
     Removing an old relic ID never breaks encoding; newly patched/unseen Ancient relics gracefully
     fall back to live `vars` + bilingual text extraction + their `relic_emb` (or `<UNK>`).
  2. Eliminates "Ancient blindness" in `v4_obs.py` with ZERO model architecture changes (100%
     warm-start compatible with v4.9 checkpoints!):
       - Routes Ancient relic options to `entity_kind="relic"` + `vocab.relic_id("RELIC.<ID>")`
         so the policy directly uses its learned `relic_emb` instead of sharing one blank `ev_id`.
       - Encodes all 16 action-feature slots with verified mechanics (Energy, Draw/Draw-Lock,
         Eternal/Unplayable Curses, Removal/Transform, Upgrade/Enchant, Map Lookahead for
         single-path double-shops / early shops / elites / campfires / unknowns, Deck Synergy,
         and calibrated pairwise relative advantage across the 3 presented options).
  3. Strict No-SL compliant: uses ONLY human-visible state (current deck, relics, HP, gold,
     Ascension, and the visible current-Act map). NEVER reads RNG or hidden outcomes.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metadata import GameMetadata
from .v4_vocab import UNK_ID, EntityVocab

# Default path to shared ruleset (resolved relative to repo root; gracefully empty if absent)
_DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "configs" / "ancient_rules.json"
_RULES_CACHE: dict[str, dict[str, Any]] | None = None

_ENERGY_RELIC_IDS = frozenset({
    "ECTOPLASM", "SOZU", "PHILOSOPHERS_STONE", "VELVET_CHOKER",
    "BLOOD_SOAKED_ROSE", "SPIKED_GAUNTLETS", "BLESSED_ANTLER",
    "SEAL_OF_GOLD", "PUMPKIN_CANDLE", "WHISPERING_EARRING", "PRISMATIC_GEM",
})
_EXTRA_POTION_RELIC_IDS = frozenset({"ALCHEMICAL_COFFER", "PHIAL_HOLSTER", "POTION_BELT"})
_DANGEROUS_AUTOPLAY_CARDS = (
    "BLASPHEMY", "FIEND_FIRE", "MEDITATE", "CONCLUDE", "VAULT",
    "OFFERING", "BLOODLETTING", "HEMORRHAGE", "BURNING_PACT",
    "SECOND_WIND", "CORRUPTION",
)
_CLONE_CANDIDATE_CARDS = ("PERFECTED_STRIKE", "CRESCENT", "SEARING_BLOW", "CLAW")


def load_ancient_rules(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load shared `configs/ancient_rules.json` (cached; never raises on missing file)."""
    global _RULES_CACHE
    if path is None and _RULES_CACHE is not None:
        return _RULES_CACHE
    target = path or _DEFAULT_RULES_PATH
    rules: dict[str, dict[str, Any]] = {}
    try:
        if target.exists():
            data = json.loads(target.read_text(encoding="utf-8"))
            for k, v in (data.get("relics") or {}).items():
                rules[str(k).upper()] = dict(v)
    except Exception:
        rules = {}
    if path is None:
        _RULES_CACHE = rules
    return rules


@dataclass(frozen=True)
class ActMapLookahead:
    """Visible remaining node counts on the current Act map (strictly human-visible)."""
    shops: int = 0
    max_shops_single_path: int = 0
    early_shops: int = 0
    elites: int = 0
    campfires: int = 0
    unknowns: int = 0
    combats: int = 0


def scan_act_map(map_data: dict[str, Any] | None, current_coord: dict[str, Any] | None = None) -> ActMapLookahead:
    """Scan reachable Act map nodes from current coord (or Act start row 0).

    Used to inform path-coupled Ancient choices:
      - Signet Ring (888G): requires `max_shops_single_path >= 2`
      - Cursed Pearl / Golden Pearl: benefits from `early_shops > 0`
      - Meat Cleaver / Pael's Growth / Pumpkin Candle: scales with `campfires`
      - Booming Conch / Black Star / War Hammer: scales with `elites`
      - Dowsing Rod (4 ? rooms): scales with `unknowns`
    """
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

    # DAG DP (row descending) for max shops along ANY single valid path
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


@dataclass(frozen=True)
class DeckProfile:
    act: int
    ascension: int
    character: str
    hp: int
    max_hp: int
    hp_ratio: float
    gold: int
    deck_count: int
    basics: int
    strikes: int
    defends: int
    curses: int
    powers: int
    high_cost_rare_powers: int
    high_cost_cards: int
    zero_cost_cards: int
    draw_cards: int
    unupgraded: int
    unupgraded_rares: int
    avg_cost: float
    hard_energy_deficit: bool
    max_potion_slots: int
    open_potion_slots: int
    has_extra_potion_slots: bool
    dangerous_autoplay_cards: int
    strong_imbue_skills: int
    strong_double_attacks: int
    strong_clone_candidates: int
    map_info: ActMapLookahead


def _build_deck_profile(state: dict[str, Any], meta: GameMetadata) -> DeckProfile:
    ctx = state.get("context") or {}
    p = state.get("player") or {}
    act = int(ctx.get("act", 1))
    asc = int(ctx.get("ascension", 0))
    char_id = str(p.get("character") or ctx.get("character") or "").upper()
    hp = int(p.get("hp", 60))
    max_hp = max(1, int(p.get("max_hp", 80)))
    hp_ratio = hp / float(max_hp)
    gold = int(p.get("gold", 0))
    deck = p.get("deck") or []
    relics = p.get("relics") or []
    potions = p.get("potions") or []

    basics = strikes = defends = curses = powers = high_rare_powers = 0
    high_cost = zero_cost = draw_cards = unup = unup_rares = 0
    dangerous_auto = strong_imbue = strong_dbl_atk = strong_clone = 0
    cost_sum = 0.0
    playable = 0

    for c in deck:
        cid = str(c.get("id") or "")
        entry = cid.upper().replace("CARD.", "")
        cf = meta.get_card(cid)
        ctype = str(c.get("type") or (cf.card_type if cf else "Attack"))
        rarity = str(c.get("rarity") or (cf.rarity if cf else "Common"))
        if ctype in ("Curse", "Status"):
            curses += 1
            continue

        playable += 1
        cost = int(c.get("cost", cf.cost if cf else 1))
        is_x = bool(cf.is_x_cost) if cf else (cost < 0)
        eff_cost = 2.0 if is_x else max(0.0, float(cost))
        cost_sum += eff_cost

        if rarity == "Basic":
            basics += 1
            if ctype == "Attack":
                strikes += 1
            elif ctype == "Skill":
                defends += 1
        if ctype == "Power":
            powers += 1
            if rarity == "Rare" and (eff_cost >= 2.0 or is_x):
                high_rare_powers += 1
        if eff_cost >= 2.0 or is_x:
            high_cost += 1
        if eff_cost == 0.0 and not is_x:
            zero_cost += 1

        if cf and cf.draw > 0:
            draw_cards += 1

        is_up = bool(c.get("upgraded") or c.get("upgrade_level", 0))
        if not is_up:
            unup += 1
            if rarity == "Rare":
                unup_rares += 1

        if any(tag in entry for tag in _DANGEROUS_AUTOPLAY_CARDS):
            dangerous_auto += 1
        if ctype == "Skill" and (eff_cost >= 2.0 or is_x or rarity == "Rare"):
            strong_imbue += 1
        dmg = (cf.damage * cf.hits) if cf else 0.0
        if ctype == "Attack" and (dmg >= 14.0 or rarity == "Rare"):
            strong_dbl_atk += 1
        if any(tag in entry for tag in _CLONE_CANDIDATE_CARDS) or (rarity == "Rare" and eff_cost <= 1.0):
            strong_clone += 1

    avg_cost = (cost_sum / playable) if playable > 0 else 1.0

    energy_relics = 0
    has_extra_pot_relic = False
    for r in relics:
        rid = str(r.get("id") or "").upper().replace("RELIC.", "")
        if rid in _ENERGY_RELIC_IDS:
            energy_relics += 1
        if rid in _EXTRA_POTION_RELIC_IDS:
            has_extra_pot_relic = True

    hard_energy_deficit = (energy_relics == 0) and (avg_cost >= 1.32 or high_cost >= 5 or (draw_cards >= 3 and high_cost >= 3))
    max_pots = max(2, int(p.get("max_potions", p.get("max_potion_count", 3))))
    cur_pots = len([x for x in potions if x is not None])
    has_extra_pots = has_extra_pot_relic or max_pots >= 4

    map_info = scan_act_map(state.get("map"), ctx.get("coord"))
    return DeckProfile(
        act=act,
        ascension=asc,
        character=char_id,
        hp=hp,
        max_hp=max_hp,
        hp_ratio=hp_ratio,
        gold=gold,
        deck_count=len(deck),
        basics=basics,
        strikes=strikes,
        defends=defends,
        curses=curses,
        powers=powers,
        high_cost_rare_powers=high_rare_powers,
        high_cost_cards=high_cost,
        zero_cost_cards=zero_cost,
        draw_cards=draw_cards,
        unupgraded=unup,
        unupgraded_rares=unup_rares,
        avg_cost=avg_cost,
        hard_energy_deficit=hard_energy_deficit,
        max_potion_slots=max_pots,
        open_potion_slots=max(0, max_pots - cur_pots),
        has_extra_potion_slots=has_extra_pots,
        dangerous_autoplay_cards=dangerous_auto,
        strong_imbue_skills=strong_imbue,
        strong_double_attacks=strong_dbl_atk,
        strong_clone_candidates=strong_clone,
        map_info=map_info,
    )


def resolve_option_relic_id(opt: dict[str, Any], vocab: EntityVocab) -> tuple[str | None, int]:
    """Resolve an event option's Relic entry name (e.g. `RUNIC_PYRAMID`) and vocab index.

    Checks `opt["relic_id"]` first (emitted by updated Sts2Headless), then falls back to
    parsing `opt["text_key"]` (e.g. `NEOW.pages.INITIAL.options.STONE_HUMIDIFIER`).
    Returns `(entry_upper, vocab_relic_idx)` if found in vocab, else `(entry_upper_or_None, UNK_ID)`.
    """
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
    # Even if a newly patched relic is not in vocab yet, return cand if opt explicitly had relic_id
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


def _score_contextual_relic(rid: str, desc: str, vars_dict: dict[str, Any], prof: DeckProfile, rules: dict[str, dict[str, Any]]) -> tuple[float, float]:
    """Return `(contextual_score, deck_synergy_flag in [-1, 1])` calibrated identically to C# Mod (No-SL)."""
    rule = rules.get(rid)
    base = float(rule["base_score"]) if rule else 0.0
    synergy = 0.0
    m = prof.map_info

    # --- High-leverage verified STS2 mechanics (mirrors AncientBlessingEvaluator.cs) ---
    if rid == "DELICATE_FROND":
        if prof.has_extra_potion_slots:
            return 0.056, 1.0
        return base, 0.2
    if rid == "JEWELED_MASK":
        if prof.powers == 1 and prof.high_cost_rare_powers == 1:
            return 0.056, 1.0
        if prof.powers >= 1 and prof.high_cost_rare_powers >= 1:
            return base + 0.018, 0.6
        if prof.powers == 0:
            return -0.028, -1.0
        return base, 0.0
    if rid == "FIDDLE":
        if prof.draw_cards == 0:
            return 0.036, 1.0
        return base - 0.020, -1.0
    if rid == "WHISPERING_EARRING":
        if prof.dangerous_autoplay_cards > 0:
            return -0.045, -1.0
        return base + (0.010 if prof.hard_energy_deficit else 0.0), -0.3
    if rid == "LORDS_PARASOL":
        # Source-verified: forces ALL shop cards (7+) into deck before relics/potions/1-removal!
        return base, -1.0
    if rid == "BLOOD_SOAKED_ROSE":
        # Source-verified: Enthralled is 2-cost Eternal & must be played first!
        return base + (0.006 if prof.hard_energy_deficit else -0.006), -0.5
    if rid == "SERE_TALON":
        if prof.draw_cards <= 3 or prof.deck_count >= 22:
            return base + 0.020, 0.9
        return base + 0.004, 0.4
    if rid == "SIGNET_RING":
        if m.max_shops_single_path >= 2:
            return base + 0.026, 0.9
        if m.shops == 0:
            return -0.026, -1.0
        return base, 0.0
    if rid == "BRILLIANT_SCARF":
        if prof.zero_cost_cards >= 4 or (prof.draw_cards >= 4 and prof.avg_cost <= 1.05):
            return 0.022, 0.7
        return base - 0.014, -0.8
    if rid == "BLESSED_ANTLER":
        if prof.draw_cards <= 2:
            return base - 0.016, -0.7
        return base + (0.016 if prof.hard_energy_deficit else 0.004), 0.3
    if rid == "JEWELRY_BOX":
        unup_ratio = prof.unupgraded / max(1.0, float(prof.deck_count))
        if unup_ratio >= 0.45 or prof.unupgraded_rares >= 2:
            return base + 0.014, 0.6
        return base - 0.012, -0.3
    if rid == "MEAT_CLEAVER":
        return (base + 0.010, 0.6) if m.campfires >= 2 else (base - 0.010, -0.3)
    if rid == "SPIKED_GAUNTLETS":
        if prof.powers <= 2:
            return base + (0.018 if prof.hard_energy_deficit else 0.006), 0.7
        return base - 0.014, -0.6
    if rid == "TRI_BOOMERANG":
        return (base + 0.012, 0.7) if prof.strong_double_attacks >= 2 else (base - 0.008, -0.2)
    if rid == "WAR_HAMMER":
        return (base + 0.008, 0.5) if m.elites >= 2 else (base - 0.012, -0.5)
    if rid == "ECTOPLASM":
        if prof.hard_energy_deficit:
            return base + 0.022 + (0.006 if prof.act >= 3 else 0.0), 0.6
        return base - 0.008, -0.3
    if rid == "PHILOSOPHERS_STONE":
        return (base + 0.016, 0.3) if prof.hard_energy_deficit else (base - 0.012, -0.6)
    if rid == "SOZU":
        if prof.hard_energy_deficit:
            return base + 0.014 - (0.018 if prof.has_extra_potion_slots else 0.0), -0.2
        return base - 0.012, -0.6
    if rid == "VELVET_CHOKER":
        if prof.hard_energy_deficit and prof.zero_cost_cards <= 2 and prof.draw_cards <= 2:
            return base + 0.014, 0.3
        return base - 0.016, -0.8
    if rid == "SNECKO_EYE":
        if prof.avg_cost >= 1.45 or prof.high_cost_cards >= 5:
            return base + 0.026, 0.9
        if prof.zero_cost_cards >= 4 or prof.avg_cost <= 1.05:
            return base - 0.028, -0.9
        return base, 0.0
    if rid == "RUNIC_PYRAMID":
        return (base - 0.014, -0.4) if prof.high_cost_cards >= 7 else (base + 0.008, 0.6)
    if rid == "ELECTRIC_SHRYMP":
        return (base + 0.018, 0.8) if prof.strong_imbue_skills > 0 else (base - 0.010, -0.2)
    if rid == "TOUCH_OF_OROBAS":
        return (base + 0.008, 0.5) if "IRONCLAD" in prof.character else (base, 0.2)
    if rid == "SAND_CASTLE":
        return (base + 0.016, 0.4) if (prof.unupgraded_rares >= 2 or prof.unupgraded >= 10) else (base, -0.4)
    if rid == "PRISMATIC_GEM":
        return base, -0.9
    if rid == "PAELS_TOOTH":
        return base, -0.8
    if rid == "PAELS_WING":
        return (base + 0.012, 0.7) if prof.deck_count >= 20 else (base, 0.3)
    if rid == "PAELS_GROWTH":
        if prof.strong_clone_candidates > 0 and m.campfires >= 3:
            return base + 0.024, 0.8
        return base - 0.004, -0.2
    if rid == "BOOMING_CONCH":
        if prof.ascension >= 5:
            return base - 0.016, -0.5
        if m.elites <= 1:
            return base - 0.012, -0.5
        return base + 0.004, 0.4
    if rid == "CURSED_PEARL":
        # Greed is Eternal (unremovable); needs early shop!
        return (base + 0.010, 0.1) if m.early_shops > 0 else (base - 0.014, -0.8)
    if rid == "PRECARIOUS_SHEARS":
        dmg = _extract_num(desc, vars_dict, ("Damage", "HpLoss"), (r"lose\s*(\d+)\s*hp", r"失去\s*(\d+)\s*点生命")) or 16.0
        hp_pen = 0.042 if (prof.hp - dmg <= 14) else (0.004 if "IRONCLAD" in prof.character else 0.014)
        return base + 0.002 * min(prof.basics, 5) - hp_pen, (0.5 if hp_pen <= 0.010 else -0.5)
    if rid == "SILKEN_TRESS":
        if prof.gold <= 110:
            return base - (0.004 if m.early_shops > 0 else 0.0), 0.6
        return base - 0.024, -0.7
    if rid == "DOWSING_ROD":
        # Source-verified: requires 4 Unknown rooms!
        return (base + 0.004, 0.3) if m.unknowns >= 4 else (base - 0.008, -0.4)
    if rid == "GOLDEN_PEARL":
        return (base + 0.006, 0.4) if m.early_shops > 0 else (base - (0.014 if m.shops == 0 else 0.0), 0.0)
    if rid == "SEAL_OF_GOLD":
        return (base + 0.008, 0.6) if prof.gold >= 150 else (base - (0.012 if prof.gold < 50 else 0.0), 0.0)
    if rid == "PUMPKIN_CANDLE":
        return (base + 0.006, 0.5) if m.campfires >= 3 else (base - 0.006, -0.2)
    if rid == "NUTRITIOUS_SOUP":
        return (base + 0.012, 0.5) if prof.strikes >= 3 else (base - 0.012, -0.5)
    if rid == "BIIIG_HUG":
        return (base + 0.008, 0.2) if prof.deck_count >= 20 else (base - 0.014, -0.6)
    if rid == "TOASTY_MITTENS":
        return (base + 0.008, 0.3) if prof.deck_count >= 22 else (base - 0.010, -0.5)

    return base, synergy


def encode_event_options(
    state: dict[str, Any],
    vocab: EntityVocab,
    meta: GameMetadata,
    rules: dict[str, dict[str, Any]] | None = None,
) -> list[tuple[str, int, list[float], int]]:
    """Encode all unlocked `event_choice` options into `(entity_kind, entity_id, feats_16, option_index)`.

    Returns a list of tuples ready for `_make_action_row("event_option", entity_kind, entity_id, PAD_ID, feats)`.
    Compatible 1:1 with `ACTION_NUM_DIM = 16` in `v4_obs.py` and `v4_model.py` (zero architecture change!).
    """
    active_rules = rules if rules is not None else load_ancient_rules()
    ev_id = vocab.event_id(state.get("event_name") or state.get("event_id") or "")
    opts = [o for o in (state.get("options") or []) if not o.get("is_locked")]
    if not opts:
        return []

    prof = _build_deck_profile(state, meta)
    m = prof.map_info

    # First pass: compute contextual score & raw semantic signals for every option
    # so we can also compute pairwise relative advantage across all presented options!
    staging: list[dict[str, Any]] = []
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

        # Extract verified semantic signals (works for BOTH known relics AND future/generic events!)
        energy_sig = 0.0
        if rid in ("VERY_HOT_COCOA", "RADIANT_PEARL", "ECTOPLASM", "SOZU", "PHILOSOPHERS_STONE",
                   "VELVET_CHOKER", "BLOOD_SOAKED_ROSE", "WHISPERING_EARRING", "SPIKED_GAUNTLETS",
                   "BLESSED_ANTLER", "PUMPKIN_CANDLE", "SEAL_OF_GOLD", "PAELS_FLESH", "PAELS_TEARS",
                   "PRISMATIC_GEM", "BOOMING_CONCH"):
            energy_sig = 1.0
        elif "energy" in desc or "能量" in desc or "energyicons" in desc:
            energy_sig = 0.8

        draw_sig = 0.0
        if rid in ("PAELS_BLOOD", "SNECKO_EYE", "BEAUTIFUL_BRACELET", "IRON_CLUB", "SERE_TALON"):
            draw_sig = 1.0
        elif rid == "FIDDLE":
            draw_sig = 1.0 if prof.draw_cards == 0 else -1.0
        elif rid in ("BIG_MUSHROOM", "BLESSED_ANTLER", "PRESERVED_FOG"):
            draw_sig = -0.8
        elif "draw" in desc or "抽" in desc:
            draw_sig = -0.8 if ("fewer" in desc or "less" in desc or "少抽" in desc or "不再能抽" in desc) else 0.7

        curse_sig = 0.0
        if rid in ("LORDS_PARASOL", "DISTINGUISHED_CAPE", "BLOOD_SOAKED_ROSE", "CURSED_PEARL", "PAELS_TOOTH"):
            curse_sig = 1.0
        elif rid in ("BIIIG_HUG", "PRESERVED_FOG", "NEOWS_BONES", "LARGE_CAPSULE", "HEFTY_TABLET", "CALLING_BELL"):
            curse_sig = 0.65
        elif "curse" in desc or "诅咒" in desc or "贪婪" in desc or "执迷" in desc or "愚行" in desc or "受伤" in desc:
            curse_sig = 0.75

        rem_sig = 1.0 if (rid in ("PRECISE_SCISSORS", "PRECARIOUS_SHEARS", "EMPTY_CAGE", "MEAT_CLEAVER",
                                  "ASTROLABE", "NEW_LEAF", "LEAFY_POULTICE", "BIIIG_HUG", "PRESERVED_FOG")
                          or any(w in desc for w in ("remove", "移除", "transform", "变化", "烹饪", "cook"))) else 0.0

        up_sig = 1.0 if (rid in ("POMANDER", "YUMMY_COOKIE", "SILKEN_TRESS", "SILVER_CRUCIBLE", "JEWELRY_BOX",
                                 "ELECTRIC_SHRYMP", "TRI_BOOMERANG", "PAELS_GROWTH", "NUTRITIOUS_SOUP",
                                 "WAR_HAMMER", "GLITTER", "SAND_CASTLE", "NEOWS_TALISMAN")
                         or any(w in desc for w in ("upgrade", "升级", "enchant", "附魔"))) else 0.0

        rel_pot_sig = 0.0
        if rid == "DELICATE_FROND":
            rel_pot_sig = 1.0 if prof.has_extra_potion_slots else 0.7
        elif rid in ("SMALL_CAPSULE", "LARGE_CAPSULE", "TOY_BOX", "CALLING_BELL", "NEOWS_BONES", "LAVA_ROCK",
                     "BLACK_STAR", "PAELS_WING", "TOUCH_OF_OROBAS", "ALCHEMICAL_COFFER", "PHIAL_HOLSTER",
                     "NEOWS_SACRIFICE", "LOST_COFFER"):
            rel_pot_sig = 0.9
        elif any(w in desc for w in ("relic", "遗物", "potion", "药水")):
            rel_pot_sig = 0.7

        card_sig = 1.0 if (rid in ("SERE_TALON", "JEWELRY_BOX", "CHOICES_PARADOX", "LEAD_PAPERWEIGHT",
                                   "HEFTY_TABLET", "ARCANE_SCROLL", "GLASS_EYE", "DUSTY_TOME", "TANXS_WHISTLE")
                           or any(w in desc for w in ("rare", "稀有", "colorless", "无色", "card", "牌"))) else 0.0

        hp_heal = _extract_num(desc, vars_dict, ("Heal",), (r"heal\s*(\d+)", r"恢?回复\s*(\d+)"))
        hp_loss = _extract_num(desc, vars_dict, ("HpLoss", "Damage"), (r"lose\s*(\d+)\s*hp", r"失去\s*(\d+)\s*点生命", r"take\s*(\d+)\s*damage"))
        if will_kill:
            hp_delta_norm = -1.0
        else:
            hp_delta_norm = max(-1.0, min(1.0, (hp_heal - hp_loss) / max(1.0, float(prof.max_hp))))

        max_hp_val = _extract_num(desc, vars_dict, ("MaxHp",), (r"(\d+)\s*max hp", r"最大生命[^\d]{0,4}(\d+)"))
        if any(w in desc for w in ("lose", "失去", "降低")) and ("max hp" in desc or "最大生命" in desc):
            max_hp_val = -abs(max_hp_val)
        max_hp_norm = max(-1.0, min(1.0, max_hp_val / 35.0))

        gold_val = _extract_num(desc, vars_dict, ("Gold",), (r"(\d+)\s*gold", r"(\d+)\s*金币"))
        if any(w in desc for w in ("lose", "pay", "失去", "花费")) and ("gold" in desc or "金币" in desc):
            gold_val = -abs(gold_val)
        if "失去所有金币" in desc or "lose all gold" in desc:
            gold_val = -float(prof.gold)
        gold_norm = max(-1.0, min(1.0, gold_val / 400.0))

        # Contextual score (rule-based for known relics, text-based fallback for generic/new events)
        if will_kill:
            ctx_score, syn_flag = -0.15, -1.0
        elif rid and rid in active_rules:
            ctx_score, syn_flag = _score_contextual_relic(rid, desc, vars_dict, prof, active_rules)
        else:
            # Generic event / newly patched unseen Ancient relic fallback
            ctx_score = (
                0.022 * rel_pot_sig
                + 0.018 * energy_sig
                + 0.014 * draw_sig
                + 0.014 * rem_sig
                + 0.014 * up_sig
                + 0.010 * card_sig
                - 0.026 * curse_sig
                + 0.040 * hp_delta_norm
                + 0.015 * max_hp_norm
                + 0.022 * gold_norm
            )
            syn_flag = 0.0

        staging.append({
            "ent_kind": ent_kind,
            "ent_id": ent_id,
            "opt_index": int(o["index"]),
            "ctx_score": ctx_score,
            "syn_flag": syn_flag,
            "energy_sig": energy_sig,
            "draw_sig": draw_sig,
            "curse_sig": curse_sig,
            "rem_sig": rem_sig,
            "up_sig": up_sig,
            "rel_pot_sig": rel_pot_sig,
            "card_sig": card_sig,
            "hp_delta_norm": hp_delta_norm,
            "max_hp_norm": max_hp_norm,
            "gold_norm": gold_norm,
        })

    # Second pass: compute pairwise softmax share across the actual presented choices
    max_s = max(x["ctx_score"] for x in staging)
    exps = [math.exp(max(-12.0, min(0.0, (x["ctx_score"] - max_s) / 0.018))) for x in staging]
    sum_exp = sum(exps) or 1.0

    map_shop_feat = min(m.max_shops_single_path, 3) / 3.0
    map_elite_feat = min(m.elites, 4) / 4.0
    map_camp_feat = min(m.campfires, 4) / 4.0

    encoded: list[tuple[str, int, list[float], int]] = []
    for item, e_val in zip(staging, exps):
        share = e_val / sum_exp  # in (0, 1], sums to 1 across choices
        feats = [
            max(-1.0, min(1.0, item["ctx_score"] / 0.06)),  # [0] calibrated contextual score
            share,                                           # [1] pairwise relative share
            item["energy_sig"],                              # [2] energy gain
            item["draw_sig"],                                # [3] draw (+1) vs draw-lock (-1)
            item["curse_sig"],                               # [4] curse / deck pollution severity
            item["rem_sig"],                                 # [5] remove / transform / cook
            item["up_sig"],                                  # [6] upgrade / enchant
            item["rel_pot_sig"],                             # [7] relic / potion gain
            item["card_sig"],                                # [8] card / tutor / apotheosis gain
            item["hp_delta_norm"],                           # [9] net HP delta (-1 if will_kill)
            item["max_hp_norm"],                             # [10] net MaxHP delta
            item["gold_norm"],                               # [11] net Gold delta
            map_shop_feat,                                   # [12] max single-path shops on Act map
            map_elite_feat,                                  # [13] reachable elites on Act map
            map_camp_feat,                                   # [14] reachable campfires on Act map
            item["syn_flag"],                                # [15] live deck/map synergy signal [-1, 1]
        ]
        encoded.append((item["ent_kind"], item["ent_id"], feats, item["opt_index"]))

    return encoded
