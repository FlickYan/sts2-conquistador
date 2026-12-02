"""Dynamic Deck/Run Rating Engine + Community Slang Formatter.

Computes context-aware expected win rate V(s) and 6-dimension deck breakdown
from live metadata features (version-adaptive). Phase 2 uses an analytical
baseline model; Phase 3 swaps in the Modal-trained Neural Value Network V_theta(s)
behind this exact same RatingResult API.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metadata import CardFeatures, GameMetadata

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELS_PATH = REPO_ROOT / "configs/rating_labels.json"


@dataclass
class DeckEvaluation:
    expected_wr: float  # [0, 1]
    dimensions: dict[str, float]  # frontload, aoe, defense, cycle, scaling, boss_tech in [0, 1]


@dataclass
class ChoiceRating:
    label: str
    delta_wr: float
    grade: str
    slang: str
    badge: str
    dim_deltas: dict[str, float]


class SlangFormatter:
    def __init__(self, path: Path = DEFAULT_LABELS_PATH) -> None:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self.tiers = sorted(cfg["tiers"], key=lambda t: t["min_delta_wr"], reverse=True)
        self.dimensions = cfg.get("dimensions", [])

    def classify(self, delta_wr: float) -> dict[str, Any]:
        for t in self.tiers:
            if delta_wr >= t["min_delta_wr"]:
                return t
        return self.tiers[-1]

    def format_badge(self, delta_wr: float) -> tuple[str, str, str]:
        tier = self.classify(delta_wr)
        sign = "+" if delta_wr >= 0 else ""
        badge = f"{sign}{delta_wr * 100.0:.1f}% | {tier['grade']} | {tier['slang']}"
        return tier["grade"], tier["slang"], badge


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class DynamicDeckEvaluator:
    """Context-aware Ironclad A10 dynamic deck & run evaluator (analytical Phase 2 baseline)."""

    def __init__(self, meta: GameMetadata, formatter: SlangFormatter | None = None) -> None:
        self.meta = meta
        self.formatter = formatter or SlangFormatter()

    def _card_contrib(self, cf: CardFeatures, upgraded: bool) -> dict[str, float]:
        cost = cf.upgraded_cost if upgraded else cf.cost
        dmg = (cf.upgraded_damage if upgraded else cf.damage) * cf.hits
        blk = cf.upgraded_block if upgraded else cf.block
        eff_cost = max(0.75, float(cost) + (1.0 if cf.is_x_cost else 0.0))

        # Strike/Defend/Curse/Status baseline awareness via features (no hardcoded card names)
        if cf.is_curse_or_status:
            return {
                "frontload": -0.25,
                "aoe": -0.1,
                "defense": -0.25,
                "cycle": -0.45,
                "scaling": -0.15,
                "boss_tech": -0.2,
            }

        rarity_bonus = {"Rare": 0.32, "Uncommon": 0.16, "Common": 0.05, "Basic": -0.10}.get(cf.rarity, 0.0)
        up_bonus = 0.12 if upgraded else 0.0

        frontload = (dmg / eff_cost) / 11.0 + (0.25 if cf.applies_vulnerable else 0.0)
        if cf.card_type == "Attack" and dmg == 0:
            frontload += 0.45  # special damage-formula attacks (Body Slam, etc.)
        aoe = (dmg / eff_cost) / 9.0 + 0.45 if cf.is_aoe else 0.0
        defense = (blk / eff_cost) / 9.0 + (0.28 if cf.applies_weak else 0.0) + (cf.heal / 10.0)
        cycle = (cf.draw * 0.42 + cf.energy_gain * 0.65) / max(1.0, float(cost) + 0.5)
        if cost == 0 and not cf.is_x_cost:
            cycle += 0.20
        scaling = 0.0
        if cf.gains_strength:
            scaling += 0.85
        if cf.is_scaling:
            scaling += 0.55
        if cf.card_type == "Power":
            scaling += 0.35
        if cf.exhausts and (blk > 0 or dmg > 0 or cf.draw > 0):
            scaling += 0.25
        boss_tech = 0.45 * scaling + 0.35 * defense + (0.20 if cf.applies_weak else 0.0) + (0.20 if cf.applies_vulnerable else 0.0)

        scale = 1.0 + rarity_bonus + up_bonus
        return {
            "frontload": frontload * scale,
            "aoe": aoe * scale,
            "defense": defense * scale,
            "cycle": cycle * scale,
            "scaling": scaling * scale,
            "boss_tech": boss_tech * scale,
        }

    def evaluate(
        self,
        deck: list[dict[str, Any]],
        relics: list[dict[str, Any]],
        potions: list[dict[str, Any]],
        hp: int,
        max_hp: int,
        gold: int,
        act: int,
        floor: int,
        ascension: int = 10,
    ) -> DeckEvaluation:
        n = max(1, len(deck))
        sums = {k: 0.0 for k in ("frontload", "aoe", "defense", "cycle", "scaling", "boss_tech")}
        curse_count = 0
        basic_count = 0
        high_cost_count = 0

        for c in deck:
            cid = c.get("id", "")
            upgraded = bool(c.get("upgraded", False))
            cf = self.meta.get_card(cid)
            if cf is None:
                continue
            if cf.is_curse_or_status:
                curse_count += 1
            if cf.rarity == "Basic":
                basic_count += 1
            if (cf.upgraded_cost if upgraded else cf.cost) >= 2:
                high_cost_count += 1
            contrib = self._card_contrib(cf, upgraded)
            for k, v in contrib.items():
                sums[k] += v

        # Density matters: adding mediocre cards to a bloated deck lowers per-draw quality!
        ideal_size = 16.0 + 4.0 * max(0, act - 1)
        bloat_penalty = max(0.0, (n - ideal_size) / 18.0)
        density_norm = math.sqrt(n / 12.0)

        dims = {
            "frontload": _sigmoid((sums["frontload"] / density_norm) * 0.55 - 1.15 - 0.5 * bloat_penalty),
            "aoe": _sigmoid((sums["aoe"] / max(1.0, density_norm * 0.8)) * 0.9 - 0.85),
            "defense": _sigmoid((sums["defense"] / density_norm) * 0.60 - 1.15 - 0.5 * bloat_penalty),
            "cycle": _sigmoid((sums["cycle"] / density_norm) * 0.85 - 0.55 - 0.6 * bloat_penalty - 0.08 * max(0, high_cost_count - 4)),
            "scaling": _sigmoid((sums["scaling"] / max(1.0, density_norm * 0.85)) * 0.70 - 1.05),
            "boss_tech": _sigmoid((sums["boss_tech"] / max(1.0, density_norm * 0.85)) * 0.60 - 1.10),
        }

        # Act-dependent weights (Act 1 prizes frontload + defense; Act 2 prizes AOE + defense + cycle; Act 3 prizes scaling + boss_tech for A10 DoubleBoss!)
        if act <= 1:
            w = {"frontload": 0.34, "aoe": 0.14, "defense": 0.24, "cycle": 0.12, "scaling": 0.10, "boss_tech": 0.06}
        elif act == 2:
            w = {"frontload": 0.18, "aoe": 0.22, "defense": 0.24, "cycle": 0.16, "scaling": 0.12, "boss_tech": 0.08}
        else:
            w = {"frontload": 0.10, "aoe": 0.12, "defense": 0.22, "cycle": 0.16, "scaling": 0.22, "boss_tech": 0.18}

        deck_score = sum(dims[k] * w[k] for k in w)

        hp_ratio = hp / max(1, max_hp)
        relic_score = min(0.28, len(relics) * 0.028)
        potion_score = min(0.10, len(potions) * 0.04)
        gold_score = min(0.08, gold / 2500.0)
        progress_bonus = (act - 1) * 0.22 + (floor / 50.0) * 0.15
        curse_pen = curse_count * 0.045
        basic_pen = max(0, basic_count - 5) * 0.015
        asc_shift = -0.14 * ascension

        logit = (
            (deck_score - 0.45) * 4.4
            + (hp_ratio - 0.55) * 2.2
            + relic_score * 3.0
            + potion_score * 2.5
            + gold_score * 2.0
            + progress_bonus
            - curse_pen * 3.0
            - basic_pen * 2.0
            + asc_shift
        )
        wr = _sigmoid(logit)
        return DeckEvaluation(expected_wr=wr, dimensions=dims)

    def rate_card_reward(self, state: dict[str, Any]) -> tuple[DeckEvaluation, list[ChoiceRating]]:
        p = state["player"]
        ctx = state.get("context") or {}
        act = int(ctx.get("act", state.get("act", 1)))
        floor = int(ctx.get("floor", state.get("floor", 1)))
        asc = int(state.get("ascension", 10))
        deck = list(p.get("deck") or [])
        relics = list(p.get("relics") or [])
        potions = list(p.get("potions") or [])
        hp, max_hp, gold = int(p.get("hp", 64)), int(p.get("max_hp", 80)), int(p.get("gold", 0))

        base = self.evaluate(deck, relics, potions, hp, max_hp, gold, act, floor, asc)
        ratings: list[ChoiceRating] = []
        for c in state.get("cards") or []:
            cand_deck = deck + [{"id": c["id"], "upgraded": bool(c.get("upgraded", False))}]
            ev = self.evaluate(cand_deck, relics, potions, hp, max_hp, gold, act, floor, asc)
            dwr = ev.expected_wr - base.expected_wr
            grade, slang, badge = self.formatter.format_badge(dwr)
            dim_deltas = {k: ev.dimensions[k] - base.dimensions[k] for k in base.dimensions}
            ratings.append(
                ChoiceRating(
                    label=f"{c.get('name', c['id'])} ({c['id']})",
                    delta_wr=dwr,
                    grade=grade,
                    slang=slang,
                    badge=badge,
                    dim_deltas=dim_deltas,
                )
            )
        return base, ratings
