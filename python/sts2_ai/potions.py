"""Version-adaptive Potion Valuation & Combat Effect Parser from data/meta/latest.json.

Used both for:
1. Post-combat `reward_screen` potion swapping on A4/A10 (only 2 potion slots!),
   plus out-of-combat `AnyTime` potion usage (e.g., Fruit Juice / Blood Potion).
2. Joint Card + Potion planning inside `turn_planner.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .metadata import GameMetadata


@dataclass(frozen=True)
class PotionProfile:
    potion_id: str
    rarity: str
    usage: str         # CombatOnly, AnyTime, Automatic
    target_type: str   # Self, AnyEnemy, AllEnemies, None
    tier_value: float  # Higher = stronger / save for Elite & Boss
    damage: int
    is_aoe_damage: bool
    block: int
    strength: int
    energy: int
    draw: int
    applies_vuln: bool
    applies_weak: bool
    heal_pct_or_flat: float
    is_max_hp: bool
    is_revive: bool
    utility_combat_value: float = 0.0  # Specialty STS2 effects: Dex, Plating, Intangible, Dup, Card-Gen, Poison/Doom, Orbs/Stars


def profile_potion(potion_id: str, meta: GameMetadata, runtime_dict: dict[str, Any] | None = None) -> PotionProfile:
    raw = meta.potions.get(potion_id) or {}
    rarity = str(raw.get("rarity") or (runtime_dict or {}).get("rarity") or "Common")
    usage = str(raw.get("usage") or (runtime_dict or {}).get("usage") or "CombatOnly")
    target = str(raw.get("target_type") or (runtime_dict or {}).get("target_type") or "Self")
    desc = str(raw.get("desc_en") or "").lower()
    v = raw.get("vars") or (runtime_dict or {}).get("vars") or {}

    def gvar(*keys: str) -> float:
        for k in keys:
            if k in v:
                return float(v[k])
        return 0.0

    dmg = int(gvar("damage", "calculateddamage"))
    is_aoe = target == "AllEnemies" or "all enemies" in desc
    blk = int(gvar("block"))
    strength = int(gvar("strengthpower", "strength"))
    if strength == 0 and "strength" in desc:
        strength = 2
    energy = int(gvar("energy"))
    if energy == 0 and "gain [" in desc and "energy" in desc:
        energy = 2
    draw = int(gvar("cards", "draw"))
    if draw == 0 and "draw" in desc:
        draw = 3
    vuln = "vulnerable" in desc
    weak = "weak" in desc
    heal = gvar("heal", "healpercent", "regen")
    is_max_hp = "max hp" in desc
    is_revive = "instead of dying" in desc or "when you would die" in desc or usage == "Automatic"

    # Intrinsic tier value for A10 Boss/Elite saving & slot swapping
    base = {"Rare": 7.5, "Uncommon": 5.5, "Common": 3.5}.get(rarity, 4.0)
    if is_revive:
        base += 5.0
    if is_max_hp:
        base += 2.0
    if "duplicat" in desc or "twice" in desc or "intangible" in desc or "ghost" in desc:
        base += 3.5
    if "cultist" in desc or "ritual" in desc or (strength >= 2 and "end of your turn" not in desc):
        base += 2.5
    if energy >= 2 or draw >= 3:
        base += 1.5
    if dmg >= 20 or blk >= 12:
        base += 1.0

    # Estimate combat value for specialty / non-direct-damage STS2 potions so combat search uses them in Elites/Bosses!
    util_val = 0.0
    if "intangible" in desc or "ghost" in desc:
        util_val += 85.0
    if "duplicat" in desc or "twice" in desc:
        util_val += 42.0
    if "ritual" in desc or "cultist" in desc:
        util_val += 55.0
    if "dexterity" in desc or "plating" in desc or "metallicize" in desc:
        util_val += 36.0
    if "thorns" in desc or "artifact" in desc or "regen" in desc:
        util_val += 28.0
    if "poison" in desc or "doom" in desc:
        util_val += 34.0
    if "upgrade" in desc or "choose" in desc or "add" in desc or "orb" in desc or "star" in desc or "forge" in desc:
        util_val += 26.0
    if util_val == 0.0 and dmg == 0 and blk == 0 and strength == 0 and energy == 0 and draw == 0 and not vuln and not weak and not is_revive:
        # Generic fallback for any unrecognized combat-only potion in future patches
        util_val = 22.0

    return PotionProfile(
        potion_id=potion_id,
        rarity=rarity,
        usage=usage,
        target_type=target,
        tier_value=base,
        damage=dmg,
        is_aoe_damage=is_aoe,
        block=blk,
        strength=strength,
        energy=energy,
        draw=draw,
        applies_vuln=vuln,
        applies_weak=weak,
        heal_pct_or_flat=heal,
        is_max_hp=is_max_hp,
        is_revive=is_revive,
        utility_combat_value=util_val,
    )


def should_drink_out_of_combat(prof: PotionProfile, hp: int, max_hp: int, slots_full: bool) -> bool:
    """Return True if an AnyTime potion should be drunk immediately on reward_screen."""
    if prof.usage != "AnyTime":
        return False
    if prof.is_max_hp:
        return True  # Fruit Juice: immediate permanent Max HP + frees a slot!
    if prof.heal_pct_or_flat > 0:
        missing = max_hp - hp
        if slots_full and missing >= 8:
            return True
        if hp <= max_hp * 0.65:
            return True
    return False
