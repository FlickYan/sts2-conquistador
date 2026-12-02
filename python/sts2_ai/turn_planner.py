"""Strict No-SL Turn-Level Combat Sequence Planner (Beam Search).

Plans optimal multi-card play sequences within the current turn using ONLY
human-visible information (current hand, energy, enemies, intents, powers,
block, HP). Never inspects draw pile order or RNG.

When a card-drawing or card-generating card is selected as the first step of
the best plan, only that single card is executed so the planner immediately
re-plans with the newly revealed hand.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .metadata import CardFeatures, GameMetadata
from .potions import PotionProfile, profile_potion


@dataclass
class _SimEnemy:
    index: int
    hp: int
    max_hp: int
    block: int
    incoming_dmg: int
    vulnerable: int
    weak: int

    def clone(self) -> "_SimEnemy":
        return _SimEnemy(
            self.index, self.hp, self.max_hp, self.block,
            self.incoming_dmg, self.vulnerable, self.weak,
        )


@dataclass
class _HandCard:
    index: int
    card_id: str
    cost: int
    card_type: str
    target_type: str
    can_play: bool
    base_damage: int
    damage_by_target: dict[int, int]
    block: int
    draw: int
    energy_gain: int
    is_aoe: bool
    is_x_cost: bool
    applies_vuln: bool
    applies_weak: bool
    gains_str: int
    is_power: bool
    is_curse_or_status: bool
    exhausts: bool
    ethereal: bool


def _enemy_intent_damage(enemy: dict[str, Any]) -> int:
    total = 0
    for intent in enemy.get("intents") or []:
        if "total_damage" in intent:
            total += int(intent["total_damage"])
        elif "damage" in intent:
            total += int(intent["damage"]) * int(intent.get("hits", 1))
    return total


def _enemy_power_amount(enemy: dict[str, Any], substr: str) -> int:
    for pw in enemy.get("powers") or []:
        pid = (pw.get("id") or "").upper()
        if substr in pid:
            return int(pw.get("amount", 0))
    return 0


def _player_power_amount(powers: list[dict[str, Any]] | None, substr: str) -> int:
    for pw in powers or []:
        pid = (pw.get("id") or "").upper()
        if substr in pid:
            return int(pw.get("amount", 0))
    return 0


def _extract_hand_cards(
    hand: list[dict[str, Any]], energy: int, meta: GameMetadata
) -> list[_HandCard]:
    cards: list[_HandCard] = []
    for c in hand:
        cid = c.get("id", "")
        cf: CardFeatures | None = meta.get_card(cid)
        stats = c.get("stats") or {}
        cost = int(c.get("cost", 0))
        is_x = bool(cf.is_x_cost) if cf else False

        dbt: dict[int, int] = {}
        for row in c.get("damage_by_target") or []:
            ti = int(row["target_index"])
            if "total_damage" in row:
                dbt[ti] = int(row["total_damage"])
            elif "damage" in row:
                dbt[ti] = int(row["damage"]) * int(row.get("repeat", 1))

        base_dmg = int(stats.get("calculateddamage") or stats.get("damage") or 0)
        rep = int(stats.get("repeat") or 1)
        if is_x:
            rep = max(1, energy)
        base_dmg *= rep

        blk = int(stats.get("calculatedblock") or stats.get("block") or 0)
        draw = int(round(cf.draw)) if cf else 0
        e_gain = int(round(cf.energy_gain)) if cf else 0
        str_gain = int(stats.get("strengthpower") or stats.get("strength") or (2 if (cf and cf.gains_strength) else 0))

        cards.append(
            _HandCard(
                index=int(c["index"]),
                card_id=cid,
                cost=cost,
                card_type=str(c.get("type", "Skill")),
                target_type=str(c.get("target_type", "Self")),
                can_play=bool(c.get("can_play", False)),
                base_damage=base_dmg,
                damage_by_target=dbt,
                block=blk,
                draw=draw,
                energy_gain=e_gain,
                is_aoe=bool(cf.is_aoe) if cf else (c.get("target_type") == "AllEnemies"),
                is_x_cost=is_x,
                applies_vuln=bool(cf.applies_vulnerable) if cf else False,
                applies_weak=bool(cf.applies_weak) if cf else False,
                gains_str=str_gain,
                is_power=(c.get("type") == "Power"),
                is_curse_or_status=bool(cf.is_curse_or_status) if cf else False,
                exhausts=bool(cf.exhausts) if cf else False,
                ethereal=bool(cf.ethereal) if cf else False,
            )
        )
    return cards


def plan_next_combat_action(
    state: dict[str, Any], meta: GameMetadata, beam_width: int = 24, max_depth: int = 5
) -> tuple[str, dict[str, Any] | None]:
    """Return the optimal first action of the highest-scoring full-turn sequence."""
    p = state["player"]
    hp = int(p.get("hp", 1))
    max_hp = int(p.get("max_hp", 80))
    init_block = int(p.get("block", 0))
    init_energy = int(state.get("energy", 0))
    has_burning_blood = any(r.get("id") == "RELIC.BURNING_BLOOD" for r in (p.get("relics") or []))
    player_powers = state.get("player_powers") or []
    init_str_bonus = 0
    player_weak = _player_power_amount(player_powers, "WEAK") > 0

    raw_enemies = [e for e in (state.get("enemies") or []) if int(e.get("hp", 0)) > 0]
    if not raw_enemies:
        return "end_turn", None

    init_enemies = [
        _SimEnemy(
            index=int(e["index"]),
            hp=int(e["hp"]),
            max_hp=int(e.get("max_hp", e["hp"])),
            block=int(e.get("block", 0)),
            incoming_dmg=_enemy_intent_damage(e),
            vulnerable=_enemy_power_amount(e, "VULNERABLE"),
            weak=_enemy_power_amount(e, "WEAK"),
        )
        for e in raw_enemies
    ]

    ctx = state.get("context") or {}
    room_type = str(ctx.get("room_type", "Monster"))
    is_tough = room_type in ("Elite", "Boss")
    act = int(ctx.get("act", state.get("act", 1)))

    # Profile usable combat potions so they can be jointly planned INSIDE the turn beam search!
    # (Skip Automatic potions like Fairy in a Bottle which trigger automatically on death.)
    usable_potions: list[tuple[int, PotionProfile]] = []
    for pot in p.get("potions") or []:
        prof = profile_potion(str(pot.get("id", "")), meta, pot)
        if prof.usage in ("CombatOnly", "AnyTime") and not prof.is_revive:
            usable_potions.append((int(pot["index"]), prof))

    hand_cards = _extract_hand_cards(state.get("hand") or [], init_energy, meta)
    playable_any = [c for c in hand_cards if c.can_play and c.cost <= init_energy]
    if not playable_any and not usable_potions:
        return "end_turn", None

    # Weight HP preservation heavily on A10 (every HP matters across Act 1/2/3!)
    hp_weight = 4.2 if hp < max_hp * 0.50 else (3.1 if hp < max_hp * 0.75 else 2.3)
    if is_tough:
        hp_weight *= 1.15

    # Calibrated opportunity cost of spending a potion (save high-tier potions for Elites & Bosses!)
    pot_cost_mult = 4.2 if room_type == "Boss" else (6.5 if room_type == "Elite" else 11.5)
    if hp <= max_hp * 0.35:
        pot_cost_mult *= 0.65

    init_enemy_hp_sum = sum(e.hp + e.block for e in init_enemies)

    def eval_terminal(
        enemies: list[_SimEnemy],
        block: int,
        bonus_str: int,
        powers_played: int,
        draw_value: float,
        vuln_value: float,
        energy_left: int,
        potion_cost: float,
    ) -> float:
        alive = [e for e in enemies if e.hp > 0]
        if not alive:
            # Combat won this turn! No incoming damage + Burning Blood heal!
            heal_bonus = 6.0 * hp_weight if has_burning_blood else 0.0
            return 1000.0 + heal_bonus - potion_cost

        # Compute remaining incoming damage (Weak reduces enemy attack by 25%)
        rem_inc = 0
        for e in alive:
            d = e.incoming_dmg
            if e.weak > 0:
                d = int(d * 0.75)
            rem_inc += d

        hp_loss = max(0, rem_inc - block)
        if hp_loss >= hp:
            return -2000.0 - float(hp_loss) - potion_cost

        dmg_dealt = init_enemy_hp_sum - sum(e.hp + e.block for e in alive)
        kills = len(init_enemies) - len(alive)

        # Favor focusing one enemy down so it dies next turn
        min_alive_hp = min(e.hp for e in alive)
        focus_bonus = max(0.0, 25.0 - min_alive_hp) * 0.25 if len(alive) > 1 else 0.0

        scaling_bonus = (bonus_str * (9.5 if is_tough else 5.0)) + (powers_played * (18.0 if is_tough else 10.0))
        if act >= 2:
            scaling_bonus *= 1.25

        return (
            -hp_loss * hp_weight
            + dmg_dealt * 1.45
            + kills * 38.0
            + focus_bonus
            + scaling_bonus
            + draw_value
            + vuln_value
            - energy_left * 0.15
            - potion_cost
        )

    # Beam state tuple:
    # (score, first_action, used_cards_mask, used_pots_mask, enemies, energy, block, bonus_str, powers_played, draw_val, vuln_val, pot_cost)
    base_score = eval_terminal(init_enemies, init_block, 0, 0, 0.0, 0.0, init_energy, 0.0)
    best_overall = (base_score, ("end_turn", None))

    beam: list[tuple[float, tuple[str, dict[str, Any] | None] | None, int, int, list[_SimEnemy], int, int, int, int, float, float, float]] = [
        (base_score, None, 0, 0, init_enemies, init_energy, init_block, init_str_bonus, 0, 0.0, 0.0, 0.0)
    ]

    for _depth in range(max_depth):
        next_beam = []
        for _, first_act, used_mask, pot_mask, enemies, energy, block, b_str, p_cnt, d_val, v_val, p_cost in beam:
            alive = [e for e in enemies if e.hp > 0]
            if not alive:
                continue

            # Branch A: Play a card from hand
            for ci, card in enumerate(hand_cards):
                if (used_mask >> ci) & 1:
                    continue
                if not card.can_play:
                    continue
                play_cost = energy if card.is_x_cost else card.cost
                if play_cost > energy:
                    continue
                if card.is_curse_or_status and card.block == 0 and card.base_damage == 0 and card.draw == 0:
                    continue

                targets = [e.index for e in alive] if card.target_type == "AnyEnemy" else [None]
                for tidx in targets:
                    new_enemies = [e.clone() for e in enemies]
                    new_energy = energy - play_cost + card.energy_gain
                    new_block = block + card.block
                    new_str = b_str + card.gains_str
                    new_p = p_cnt + (1 if card.is_power else 0)
                    new_d = d_val + (card.draw * (4.5 + 2.5 * min(new_energy, 2)))
                    new_v = v_val

                    def apply_dmg(target_e: _SimEnemy, raw_d: int, already_has_preview: bool) -> None:
                        d = raw_d
                        if not already_has_preview:
                            d = max(0, d + b_str)
                            if player_weak:
                                d = int(d * 0.75)
                            if target_e.vulnerable > 0:
                                d = int(d * 1.5)
                        else:
                            orig_e = next(oe for oe in init_enemies if oe.index == target_e.index)
                            d += b_str
                            if target_e.vulnerable > 0 and orig_e.vulnerable == 0:
                                d = int(d * 1.5)
                        if d <= 0:
                            return
                        absorbed = min(target_e.block, d)
                        target_e.block -= absorbed
                        target_e.hp = max(0, target_e.hp - (d - absorbed))

                    if card.target_type == "AnyEnemy" and tidx is not None:
                        te = next(e for e in new_enemies if e.index == tidx)
                        if tidx in card.damage_by_target:
                            apply_dmg(te, card.damage_by_target[tidx], True)
                        elif card.base_damage > 0:
                            apply_dmg(te, card.base_damage, False)
                        if card.applies_vuln and te.hp > 0:
                            if te.vulnerable == 0:
                                new_v += 5.5
                            te.vulnerable += 2
                        if card.applies_weak and te.hp > 0:
                            te.weak += 2
                    elif card.card_type == "Attack" or card.is_aoe:
                        for te in new_enemies:
                            if te.hp <= 0:
                                continue
                            if te.index in card.damage_by_target:
                                apply_dmg(te, card.damage_by_target[te.index], True)
                            elif card.base_damage > 0:
                                apply_dmg(te, card.base_damage, False)
                            if card.applies_vuln and te.hp > 0:
                                if te.vulnerable == 0:
                                    new_v += 4.0
                                te.vulnerable += 2
                            if card.applies_weak and te.hp > 0:
                                te.weak += 2
                    else:
                        if card.applies_weak:
                            for te in new_enemies:
                                if te.hp > 0:
                                    te.weak += 2
                        if card.applies_vuln:
                            for te in new_enemies:
                                if te.hp > 0:
                                    if te.vulnerable == 0:
                                        new_v += 4.0
                                    te.vulnerable += 2

                    sc = eval_terminal(new_enemies, new_block, new_str, new_p, new_d, new_v, new_energy, p_cost)
                    act_args: dict[str, Any] = {"card_index": card.index}
                    if tidx is not None:
                        act_args["target_index"] = tidx
                    f_act = first_act if first_act is not None else ("play_card", act_args)

                    if sc > best_overall[0] + 1e-6:
                        best_overall = (sc, f_act)

                    if any(e.hp > 0 for e in new_enemies):
                        next_beam.append(
                            (sc, f_act, used_mask | (1 << ci), pot_mask, new_enemies, new_energy, new_block, new_str, new_p, new_d, new_v, p_cost)
                        )

            # Branch B: Use a combat potion jointly inside the turn sequence!
            # (Evaluated at depth 0..1 so buff/energy/vuln potions trigger BEFORE attacks and damage/block potions save lethal!)
            if _depth <= 1:
                for pi, (pot_slot, prof) in enumerate(usable_potions):
                    if (pot_mask >> pi) & 1:
                        continue
                    # Only model potions whose effect is clearly captured or in lethal emergencies
                    has_effect = (
                        prof.damage > 0 or prof.block > 0 or prof.strength > 0
                        or prof.energy > 0 or prof.draw > 0 or prof.applies_vuln
                        or prof.applies_weak or prof.heal_pct_or_flat > 0
                    )
                    # If facing lethal this turn, consider ANY combat potion (e.g. Ghost/Fairy/DistilledChaos/etc.)!
                    rem_inc_now = sum(int(e.incoming_dmg * (0.75 if e.weak > 0 else 1.0)) for e in alive)
                    facing_lethal = (rem_inc_now - block) >= hp
                    if not has_effect and not facing_lethal:
                        continue
                    extra_emergency_bonus = 60.0 if (not has_effect and facing_lethal) else 0.0

                    targets = [e.index for e in alive] if prof.target_type == "AnyEnemy" else [None]
                    for tidx in targets:
                        new_enemies = [e.clone() for e in enemies]
                        new_energy = energy + prof.energy
                        new_block = block + prof.block
                        new_str = b_str + prof.strength
                        new_d = d_val + (prof.draw * (5.0 + 2.5 * min(new_energy, 2)))
                        new_v = v_val
                        step_p_cost = p_cost + prof.tier_value * pot_cost_mult

                        if prof.target_type == "AnyEnemy" and tidx is not None:
                            te = next(e for e in new_enemies if e.index == tidx)
                            if prof.damage > 0:
                                d = prof.damage
                                absorbed = min(te.block, d)
                                te.block -= absorbed
                                te.hp = max(0, te.hp - (d - absorbed))
                            if prof.applies_vuln and te.hp > 0:
                                if te.vulnerable == 0:
                                    new_v += 6.0
                                te.vulnerable += 3
                            if prof.applies_weak and te.hp > 0:
                                te.weak += 3
                        elif prof.damage > 0 and prof.is_aoe_damage:
                            for te in new_enemies:
                                if te.hp <= 0:
                                    continue
                                absorbed = min(te.block, prof.damage)
                                te.block -= absorbed
                                te.hp = max(0, te.hp - (prof.damage - absorbed))
                        elif prof.applies_weak or prof.applies_vuln:
                            for te in new_enemies:
                                if te.hp <= 0:
                                    continue
                                if prof.applies_weak:
                                    te.weak += 3
                                if prof.applies_vuln:
                                    te.vulnerable += 3

                        # Heal potions grant immediate effective HP preservation value
                        heal_bonus = 0.0
                        if prof.heal_pct_or_flat > 0:
                            est_heal = min(max_hp - hp, int(max_hp * 0.2) if prof.heal_pct_or_flat <= 1.0 else int(prof.heal_pct_or_flat))
                            heal_bonus = est_heal * hp_weight

                        sc = eval_terminal(new_enemies, new_block, new_str, p_cnt, new_d, new_v, new_energy, step_p_cost) + heal_bonus + extra_emergency_bonus
                        p_args: dict[str, Any] = {"potion_index": pot_slot}
                        if tidx is not None:
                            p_args["target_index"] = tidx
                        f_act = first_act if first_act is not None else ("use_potion", p_args)

                        if sc > best_overall[0] + 1e-6:
                            best_overall = (sc, f_act)

                        if any(e.hp > 0 for e in new_enemies):
                            next_beam.append(
                                (sc, f_act, used_mask, pot_mask | (1 << pi), new_enemies, new_energy, new_block, new_str, p_cnt, new_d, new_v, step_p_cost)
                            )

        if not next_beam:
            break
        next_beam.sort(key=lambda item: item[0], reverse=True)
        dedup = []
        seen_sig = set()
        for item in next_beam:
            sig = (item[2], item[3], sum(e.hp for e in item[4]), item[6], item[7])
            if sig not in seen_sig:
                seen_sig.add(sig)
                dedup.append(item)
                if len(dedup) >= beam_width:
                    break
        beam = dedup

    return best_overall[1]
