"""Brain v9.05 Backward Curriculum Archetype Synthesizer for Slay the Spire 2 A10 Double-Boss Mastery.

Takes real `SerializableRun` Act 3 Boss JSON snapshots (preserving 100% legal map, RNG, bosses, and
engine state) and synthesizes verified STS2 Ironclad winning archetypes + matching relics + Boss
counter-potions at two curriculum tiers (`full` and `mid`), so `combat_actor` learns to pilot
scaling engines & budget Boss #1 -> Boss #2 potions/HP while `V_macro` learns exact pre-Boss deck
valuation for backward macro alignment.
"""
from __future__ import annotations

import json
import random
from typing import Any

# 100% verified STS2 Ironclad Card IDs from data/meta/latest.json
ARCHETYPE_DECKS: dict[str, dict[str, Any]] = {
    "str_scale": {
        "core": [
            ("CARD.DEMON_FORM", 1),
            ("CARD.INFLAME", 1),
            ("CARD.DOMINATE", 1),
            ("CARD.OFFERING", 1),
            ("CARD.IMPERVIOUS", 1),
            ("CARD.FEED", 1),
            ("CARD.BATTLE_TRANCE", 1),
            ("CARD.SWORD_BOOMERANG", 1),
            ("CARD.TWIN_STRIKE", 1),
            ("CARD.UPPERCUT", 1),
            ("CARD.FLAME_BARRIER", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.POMMEL_STRIKE", 1),
            ("CARD.TRUE_GRIT", 1),
            ("CARD.BASH", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
            ("CARD.STRIKE_IRONCLAD", 0),
        ],
        "relics": [
            "RELIC.VAJRA",
            "RELIC.PAPER_PHROG",
            "RELIC.BAG_OF_PREPARATION",
            "RELIC.LANTERN",
            "RELIC.ORICHALCUM",
            "RELIC.MEAT_ON_THE_BONE",
            "RELIC.TUNGSTEN_ROD",
            "RELIC.HORN_CLEAT",
        ],
    },
    "exhaust_block": {
        "core": [
            ("CARD.CORRUPTION", 1),
            ("CARD.FEEL_NO_PAIN", 1),
            ("CARD.FEEL_NO_PAIN", 1),
            ("CARD.DARK_EMBRACE", 1),
            ("CARD.BARRICADE", 1),
            ("CARD.JUGGERNAUT", 1),
            ("CARD.IMPERVIOUS", 1),
            ("CARD.SECOND_WIND", 1),
            ("CARD.BURNING_PACT", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.TRUE_GRIT", 1),
            ("CARD.TRUE_GRIT", 1),
            ("CARD.FLAME_BARRIER", 1),
            ("CARD.BODY_SLAM", 1),
            ("CARD.OFFERING", 1),
            ("CARD.BATTLE_TRANCE", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
        ],
        "relics": [
            "RELIC.CHARONS_ASHES",
            "RELIC.MUMMIFIED_HAND",
            "RELIC.HORN_CLEAT",
            "RELIC.CAPTAINS_WHEEL",
            "RELIC.BAG_OF_PREPARATION",
            "RELIC.LANTERN",
            "RELIC.SELF_FORMING_CLAY",
            "RELIC.ODDLY_SMOOTH_STONE",
        ],
    },
    "barricade_tank": {
        "core": [
            ("CARD.BARRICADE", 1),
            ("CARD.UNMOVABLE", 1),
            ("CARD.STONE_ARMOR", 1),
            ("CARD.TANK", 1),
            ("CARD.CRIMSON_MANTLE", 1),
            ("CARD.JUGGERNAUT", 1),
            ("CARD.IMPERVIOUS", 1),
            ("CARD.IMPERVIOUS", 1),
            ("CARD.FLAME_BARRIER", 1),
            ("CARD.FLAME_BARRIER", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.BODY_SLAM", 1),
            ("CARD.BODY_SLAM", 1),
            ("CARD.BATTLE_TRANCE", 1),
            ("CARD.OFFERING", 1),
            ("CARD.ARMAMENTS", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
        ],
        "relics": [
            "RELIC.ANCHOR",
            "RELIC.HORN_CLEAT",
            "RELIC.CAPTAINS_WHEEL",
            "RELIC.ODDLY_SMOOTH_STONE",
            "RELIC.ORICHALCUM",
            "RELIC.TUNGSTEN_ROD",
            "RELIC.PANTOGRAPH",
            "RELIC.LANTERN",
        ],
    },
    "exhaust_burst": {
        "core": [
            ("CARD.FIEND_FIRE", 1),
            ("CARD.DARK_EMBRACE", 1),
            ("CARD.FEEL_NO_PAIN", 1),
            ("CARD.INFLAME", 1),
            ("CARD.AGGRESSION", 1),
            ("CARD.PYRE", 1),
            ("CARD.OFFERING", 1),
            ("CARD.BATTLE_TRANCE", 1),
            ("CARD.BATTLE_TRANCE", 1),
            ("CARD.BURNING_PACT", 1),
            ("CARD.POMMEL_STRIKE", 1),
            ("CARD.POMMEL_STRIKE", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.IMPERVIOUS", 1),
            ("CARD.ONE_TWO_PUNCH", 1),
            ("CARD.UPPERCUT", 1),
            ("CARD.BASH", 1),
            ("CARD.TRUE_GRIT", 1),
            ("CARD.DEFEND_IRONCLAD", 0),
        ],
        "relics": [
            "RELIC.BAG_OF_PREPARATION",
            "RELIC.PEN_NIB",
            "RELIC.AKABEKO",
            "RELIC.LANTERN",
            "RELIC.MUMMIFIED_HAND",
            "RELIC.PAPER_PHROG",
            "RELIC.CENTENNIAL_PUZZLE",
            "RELIC.VAJRA",
        ],
    },
    "goodstuff_a10": {
        "core": [
            ("CARD.INFLAME", 1),
            ("CARD.FEEL_NO_PAIN", 1),
            ("CARD.CRUELTY", 1),
            ("CARD.CRIMSON_MANTLE", 1),
            ("CARD.IMPERVIOUS", 1),
            ("CARD.OFFERING", 1),
            ("CARD.FLAME_BARRIER", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.SHRUG_IT_OFF", 1),
            ("CARD.BATTLE_TRANCE", 1),
            ("CARD.POMMEL_STRIKE", 1),
            ("CARD.UPPERCUT", 1),
            ("CARD.BLUDGEON", 1),
            ("CARD.ARMAMENTS", 1),
            ("CARD.TRUE_GRIT", 1),
            ("CARD.BASH", 1),
            ("CARD.DISMANTLE", 1),
            ("CARD.IRON_WAVE", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
            ("CARD.DEFEND_IRONCLAD", 1),
        ],
        "relics": [
            "RELIC.PANTOGRAPH",
            "RELIC.LANTERN",
            "RELIC.BAG_OF_PREPARATION",
            "RELIC.HORN_CLEAT",
            "RELIC.ODDLY_SMOOTH_STONE",
            "RELIC.VAJRA",
            "RELIC.BLOOD_VIAL",
            "RELIC.ORICHALCUM",
        ],
    },
}

# Verified STS2 Shared + Ironclad Boss Counter-Potions
BOSS_COUNTER_POTIONS: tuple[str, ...] = (
    "POTION.FAIRY_IN_A_BOTTLE",
    "POTION.STRENGTH_POTION",
    "POTION.DEXTERITY_POTION",
    "POTION.HEART_OF_IRON",
    "POTION.REGEN_POTION",
    "POTION.BLOCK_POTION",
    "POTION.FORTIFIER",
    "POTION.POWER_POTION",
    "POTION.ENERGY_POTION",
    "POTION.BLESSING_OF_THE_FORGE",
    "POTION.DUPLICATOR",
    "POTION.GAMBLERS_BREW",
    "POTION.BLOOD_POTION",
    "POTION.SHACKLING_POTION",
    "POTION.LIQUID_BRONZE",
    "POTION.VULNERABLE_POTION",
    "POTION.WEAK_POTION",
)


def synthesize_archetype_boss_save(
    base_save_json: str,
    rng: random.Random,
    tier: str = "full",
    archetype: str | None = None,
) -> tuple[str, str]:
    """Mutate a real Act 3 Boss `SerializableRun` JSON into a legal STS2 Ironclad archetype save.

    Returns `(mutated_save_json, archetype_tag)`.
    """
    data = json.loads(base_save_json)
    players = data.get("players")
    if not isinstance(players, list) or not players:
        return base_save_json, "raw"
    p0 = players[0]

    arch_name = archetype if archetype in ARCHETYPE_DECKS else rng.choice(list(ARCHETYPE_DECKS.keys()))
    spec = ARCHETYPE_DECKS[arch_name]
    cards = list(spec["core"])

    if tier == "mid":
        # Partial archetype: drop 2 high-impact cards, un-upgrade 30%, add 3 starter Strikes/Defends
        if len(cards) > 10:
            drop_idxs = set(rng.sample(range(min(8, len(cards))), k=2))
            cards = [c for i, c in enumerate(cards) if i not in drop_idxs]
        cards = [(cid, 0 if (up and rng.random() < 0.35) else up) for cid, up in cards]
        cards.extend([("CARD.STRIKE_IRONCLAD", 0), ("CARD.STRIKE_IRONCLAD", 0), ("CARD.DEFEND_IRONCLAD", 0)])
        max_hp = int(rng.randint(76, 86))
        cur_hp = int(round(max_hp * rng.uniform(0.58, 0.78)))
        n_rel = rng.randint(3, 4)
        n_pots = rng.randint(1, 2)
        max_energy = rng.choice([3, 4])
    else:
        # Full winning archetype: slight natural card variance + healthy Act 3 Boss entry + 2-3 counter potions
        if rng.random() < 0.4:
            cards.append(rng.choice([("CARD.SHRUG_IT_OFF", 1), ("CARD.POMMEL_STRIKE", 1), ("CARD.TRUE_GRIT", 1)]))
        max_hp = int(rng.randint(84, 98))
        cur_hp = int(round(max_hp * rng.uniform(0.78, 0.96)))
        n_rel = rng.randint(5, 6)
        n_pots = rng.randint(2, 3)
        max_energy = 4

    p0["deck"] = [
        {"id": cid, "current_upgrade_level": int(up), "floor_added_to_deck": max(1, (i * 2) % 45 + 1)}
        for i, (cid, up) in enumerate(cards)
    ]

    rel_pool = list(spec["relics"])
    chosen_rels = rng.sample(rel_pool, k=min(n_rel, len(rel_pool)))
    p0["relics"] = [{"id": "RELIC.BURNING_BLOOD", "floor_added_to_deck": 1}] + [
        {"id": rid, "floor_added_to_deck": 5 + idx * 7} for idx, rid in enumerate(chosen_rels)
    ]

    max_pot_slots = max(int(p0.get("max_potion_slot_count", 2) or 2), n_pots)
    p0["max_potion_slot_count"] = max_pot_slots
    chosen_pots = rng.sample(list(BOSS_COUNTER_POTIONS), k=min(n_pots, len(BOSS_COUNTER_POTIONS)))
    p0["potions"] = [{"id": pid, "slot_index": idx} for idx, pid in enumerate(chosen_pots)]

    p0["max_hp"] = max_hp
    p0["current_hp"] = max(1, min(max_hp, cur_hp))
    p0["max_energy"] = int(max_energy)

    return json.dumps(data, separators=(",", ":")), f"{arch_name}:{tier}"
