"""Version-adaptive metadata feature extractor built from data/meta/latest.json.

All card/relic/potion features are derived dynamically from the live exported
ModelDb snapshot so game balance patches and newly added cards generalize
immediately without hardcoded card tables.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_META_PATH = REPO_ROOT / "data/meta/latest.json"


@dataclass(frozen=True)
class CardFeatures:
    card_id: str
    entry: str
    pool: str
    card_type: str  # Attack, Skill, Power, Status, Curse
    rarity: str     # Basic, Common, Uncommon, Rare, Special, Curse, Status
    target_type: str
    cost: int
    is_x_cost: bool
    upgraded_cost: int
    damage: float
    upgraded_damage: float
    block: float
    upgraded_block: float
    draw: float
    energy_gain: float
    heal: float
    hits: float
    is_aoe: bool
    applies_vulnerable: bool
    applies_weak: bool
    gains_strength: bool
    exhausts: bool
    innate: bool
    ethereal: bool
    retains: bool
    is_scaling: bool
    is_curse_or_status: bool
    title_zh: str
    title_en: str


def _first_var(v: dict[str, float], *keys: str) -> float:
    for k in keys:
        if k in v:
            return float(v[k])
    return 0.0


def _build_card_features(raw: dict[str, Any]) -> CardFeatures:
    v = raw.get("vars") or {}
    uv = raw.get("upgraded_vars") or v
    kws = set(raw.get("keywords") or [])
    desc = (raw.get("desc_en") or "").lower()
    ctype = raw.get("type", "Skill")
    target = raw.get("target_type", "Self")

    damage = _first_var(v, "damage", "calculateddamage", "hp_loss")
    up_damage = _first_var(uv, "damage", "calculateddamage", "hp_loss") or damage
    block = _first_var(v, "block", "calculatedblock")
    up_block = _first_var(uv, "block", "calculatedblock") or block
    draw = _first_var(v, "cards", "carddraw", "draw")
    if draw == 0.0 and "draw" in desc:
        m = re.search(r"draw\s+(\d+)", desc)
        draw = float(m.group(1)) if m else 1.0
    energy_gain = _first_var(v, "energy")
    if energy_gain == 0.0 and ("gain [" in desc or "gain 1 energy" in desc or "gain 2 energy" in desc):
        energy_gain = 1.0
    heal = _first_var(v, "heal")
    hits = max(1.0, _first_var(v, "repeat", "hits", "calculationextra"))

    is_aoe = (
        target in ("AllEnemies", "RandomEnemy")
        or "all enemies" in desc
    )
    applies_vuln = "vulnerable" in desc or any("vulnerable" in k for k in v)
    applies_weak = "weak" in desc or any("weak" in k for k in v)
    gains_str = "strength" in desc or any("strength" in k for k in v)
    is_scaling = (
        ctype == "Power"
        or gains_str
        or "whenever" in desc
        or "at the start of your turn" in desc
        or "at the end of your turn" in desc
        or "double" in desc
        or "every time" in desc
    )
    is_curse_or_status = ctype in ("Curse", "Status") or raw.get("rarity") in ("Curse", "Status")

    cost = int(raw.get("cost", 0))
    up_cost = int(raw["upgraded_cost"]) if raw.get("upgraded_cost") is not None else cost

    return CardFeatures(
        card_id=raw["id"],
        entry=raw["entry"],
        pool=raw.get("pool", "NONE"),
        card_type=ctype,
        rarity=raw.get("rarity", "Common"),
        target_type=target,
        cost=max(0, cost),
        is_x_cost=bool(raw.get("is_x_cost", False)),
        upgraded_cost=max(0, up_cost),
        damage=damage,
        upgraded_damage=up_damage,
        block=block,
        upgraded_block=up_block,
        draw=draw,
        energy_gain=energy_gain,
        heal=heal,
        hits=hits,
        is_aoe=is_aoe,
        applies_vulnerable=applies_vuln,
        applies_weak=applies_weak,
        gains_strength=gains_str,
        exhausts="Exhaust" in kws,
        innate="Innate" in kws,
        ethereal="Ethereal" in kws,
        retains="Retain" in kws,
        is_scaling=is_scaling,
        is_curse_or_status=is_curse_or_status,
        title_zh=raw.get("title_zh") or raw.get("title_en") or raw["entry"],
        title_en=raw.get("title_en") or raw["entry"],
    )


class GameMetadata:
    """In-memory indexed catalog of the active STS2 version."""

    def __init__(self, path: Path = DEFAULT_META_PATH) -> None:
        self.path = Path(path)
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.version: str = (raw.get("release_info") or {}).get("version", "unknown")
        self.cards: dict[str, CardFeatures] = {}
        for c in raw.get("cards", []):
            cf = _build_card_features(c)
            self.cards[cf.card_id] = cf
        self.relics: dict[str, dict[str, Any]] = {r["id"]: r for r in raw.get("relics", [])}
        self.potions: dict[str, dict[str, Any]] = {p["id"]: p for p in raw.get("potions", [])}
        self.monsters: dict[str, dict[str, Any]] = {m["id"]: m for m in raw.get("monsters", [])}
        self.powers: dict[str, dict[str, Any]] = {p["id"]: p for p in raw.get("powers", [])}
        self.events: dict[str, dict[str, Any]] = {e["id"]: e for e in raw.get("events", [])}

    def get_card(self, card_id: str) -> CardFeatures | None:
        return self.cards.get(card_id)
