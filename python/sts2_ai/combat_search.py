"""Neural-Guided Strict No-SL Combat Expectimax (ISMC) & Combat Card-Select Module.

Combines:
  1. Relic & Buff-aware exact single-turn sequence simulation (Orichalcum, Pen Nib,
     Paper Phrog, Feel No Pain, Barricade, Kunai/Shuriken/Fan, Velvet Choker, Potions).
  2. Strict No-SL Information-Set Monte Carlo (ISMC) sampling over the canonically
     unordered `draw_pile` multiset when evaluating card-draw lines — NEVER uses draw order.
  3. Optional Neural Policy Prior π_θ(a|s) & Critic Value V_θ(s) from `Sts2CombatActorCritic`
     to guide pruning and break long-horizon strategic ties.
  4. Combat `card_select` tactical decision module (Exhaust / Discard / Headbutt / Upgrade / Copy).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from .metadata import GameMetadata
from .potions import PotionProfile, profile_potion
from .ppo_net import encode_combat_obs, encode_expert_combat_action
from .turn_planner import (
    _HandCard,
    _SimEnemy,
    _enemy_intent_damage,
    _enemy_power_amount,
    _extract_hand_cards,
)


@dataclass
class _RelicCombatCtx:
    has_orichalcum: bool = False
    has_paper_phrog: bool = False
    has_velvet_choker: bool = False
    has_kunai: bool = False
    has_shuriken: bool = False
    has_fan: bool = False
    pen_nib_counter: int = -1       # 9 means next Attack deals 2x
    attack_chain_counter: int = 0   # current attacks played toward 3-attack trigger
    feel_no_pain: int = 0
    barricade: bool = False
    corruption: bool = False
    strength: int = 0
    dexterity: int = 0
    frail: int = 0


def _extract_relic_buff_ctx(state: dict[str, Any]) -> _RelicCombatCtx:
    ctx = _RelicCombatCtx()
    p = state.get("player") or {}
    for r in p.get("relics") or []:
        rid = str(r.get("id") or "").upper()
        cnt = r.get("counter")
        if "ORICHALCUM" in rid:
            ctx.has_orichalcum = True
        elif "PAPER_PHROG" in rid:
            ctx.has_paper_phrog = True
        elif "VELVET_CHOKER" in rid:
            ctx.has_velvet_choker = True
        elif "KUNAI" in rid:
            ctx.has_kunai = True
            if isinstance(cnt, int) and cnt >= 0:
                ctx.attack_chain_counter = max(ctx.attack_chain_counter, cnt)
        elif "SHURIKEN" in rid:
            ctx.has_shuriken = True
            if isinstance(cnt, int) and cnt >= 0:
                ctx.attack_chain_counter = max(ctx.attack_chain_counter, cnt)
        elif "ORNAMENTAL_FAN" in rid:
            ctx.has_fan = True
            if isinstance(cnt, int) and cnt >= 0:
                ctx.attack_chain_counter = max(ctx.attack_chain_counter, cnt)
        elif "PEN_NIB" in rid and isinstance(cnt, int):
            ctx.pen_nib_counter = cnt

    for pw in state.get("player_powers") or []:
        pid = str(pw.get("id") or "").upper()
        amt = int(pw.get("amount", 0))
        if pid.endswith(".STRENGTH_POWER") or pid == "POWER.STRENGTH":
            ctx.strength = amt
        elif pid.endswith(".DEXTERITY_POWER") or pid == "POWER.DEXTERITY":
            ctx.dexterity = amt
        elif pid.endswith(".FRAIL_POWER") or pid == "POWER.FRAIL":
            ctx.frail = amt
        elif "FEEL_NO_PAIN" in pid:
            ctx.feel_no_pain = amt
        elif "BARRICADE" in pid:
            ctx.barricade = True
        elif "CORRUPTION" in pid:
            ctx.corruption = True
    return ctx


@dataclass
class _SearchNode:
    energy: int
    my_block: int
    bonus_str: int
    bonus_dex: int
    used_mask: int
    used_pot_mask: int
    potions_used: int
    potion_cost: float
    cards_played: int
    attacks_played: int
    pen_nib_ready: bool
    draw_bonus: float
    power_bonus: float
    prior_bonus: float
    enemies: list[_SimEnemy]
    first_action: tuple[str, dict[str, Any] | None] | None


def _eval_terminal(
    node: _SearchNode,
    ctx: _RelicCombatCtx,
    my_hp: int,
    my_max_hp: int,
    room_type: str,
) -> float:
    alive = [e for e in node.enemies if e.hp > 0]
    total_inc = 0
    rem_hp = 0
    for e in alive:
        inc = e.incoming_dmg
        if e.weak > 0:
            inc = int(inc * 0.75)
        total_inc += inc
        rem_hp += e.hp + e.block

    # Orichalcum rule: if ending turn with 0 block, gain 6 free block!
    eff_block = node.my_block
    if ctx.has_orichalcum and eff_block == 0:
        eff_block = 6

    if not alive:
        # Lethal victory bonus — huge priority, while saving potions if possible
        return 10000.0 - node.potion_cost * 30.0 + node.power_bonus * 2.0

    hp_loss = max(0, total_inc - eff_block)
    if hp_loss >= my_hp:
        # Fatal turn! Massive penalty so search ALWAYS prefers blocking or drinking a potion
        return -8000.0 - (hp_loss - my_hp) * 50.0 - rem_hp * 2.0

    # Risk-aware HP weight (tighter on low HP / Boss / Elite)
    hp_ratio = (my_hp - hp_loss) / max(1.0, float(my_max_hp))
    hp_w = 18.0 if hp_ratio < 0.35 else (13.0 if hp_ratio < 0.60 else 9.0)
    if room_type in ("Elite", "Boss"):
        hp_w += 2.0

    # Barricade retains excess block across turns
    excess_blk = max(0, eff_block - total_inc)
    barricade_bonus = excess_blk * 3.5 if ctx.barricade else 0.0

    killed = sum(1 for e in node.enemies if e.hp <= 0)
    vuln_bonus = sum(6.0 for e in alive if e.vulnerable > 0)
    weak_bonus = sum(5.0 for e in alive if e.weak > 0 and e.incoming_dmg > 0)
    scaling = node.bonus_str * 16.0 + node.bonus_dex * 14.0 + node.power_bonus

    # Potion conservation: conserve lightly in regular hallway fights, drink freely in Elite/Boss/low-HP fights
    pot_pen = node.potion_cost * (6.5 if room_type == "Monster" and hp_ratio >= 0.55 else 2.0)

    return (
        -hp_loss * hp_w
        - rem_hp * 3.2
        + killed * 42.0
        + scaling
        + node.draw_bonus
        + barricade_bonus
        + vuln_bonus
        + weak_bonus
        + node.prior_bonus
        - pot_pen
    )


def _sample_expected_draw_value(
    draw_pile: list[dict[str, Any]],
    discard_pile: list[dict[str, Any]],
    draw_count: int,
    energy_left: int,
    meta: GameMetadata,
    rng: random.Random,
    n_samples: int = 4,
) -> float:
    """Strict No-SL ISMC: estimates expected immediate value of drawing `draw_count` cards
    by randomly shuffling the unordered draw_pile multiset (never uses true pile order)."""
    if draw_count <= 0:
        return 0.0
    pool = list(draw_pile) if len(draw_pile) >= draw_count else (list(draw_pile) + list(discard_pile))
    if not pool:
        return 0.0

    total = 0.0
    k = min(draw_count, len(pool))
    for _ in range(n_samples):
        sample = rng.sample(pool, k)
        samp_val = 0.0
        for c in sample:
            cf = meta.get_card(str(c.get("id") or ""))
            if cf is None or cf.is_curse_or_status:
                samp_val -= 2.5
                continue
            cost = int(c.get("cost", cf.cost))
            if cost <= energy_left:
                dmg = cf.upgraded_damage if c.get("upgraded") else cf.damage
                blk = cf.upgraded_block if c.get("upgraded") else cf.block
                samp_val += 4.5 + (dmg * cf.hits * 0.45) + (blk * 0.45) + (cf.energy_gain * 6.0)
            else:
                samp_val += 1.0  # still cycles deck
        total += samp_val
    return total / max(1, n_samples)


class NeuralGuidedCombatSearch:
    """Strict No-SL Neural-Guided Combat Expectimax Planner."""

    def __init__(
        self,
        meta: GameMetadata,
        combat_model: Any | None = None,
        device: Any | None = None,
        beam_width: int = 24,
        max_depth: int = 6,
        neural_prior_weight: float = 12.0,
        ismc_samples: int = 4,
        seed: int = 1337,
    ) -> None:
        self.meta = meta
        self.combat_model = combat_model
        self.device = device
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.neural_prior_weight = neural_prior_weight
        self.ismc_samples = ismc_samples
        self.rng = random.Random(seed)

    def _get_neural_priors(self, state: dict[str, Any]) -> tuple[dict[int, float], dict[str, Any] | None]:
        if self.combat_model is None:
            return {}, None
        try:
            import torch

            obs = encode_combat_obs(state, self.meta)
            dev = self.device or torch.device("cpu")
            with torch.no_grad():
                g = torch.tensor([obs["g"]], dtype=torch.float32, device=dev)
                h = torch.tensor([obs["hand"]], dtype=torch.float32, device=dev)
                e = torch.tensor([obs["enemies"]], dtype=torch.float32, device=dev)
                p = torch.tensor([obs["potions"]], dtype=torch.float32, device=dev)
                m = torch.tensor([obs["mask"]], dtype=torch.bool, device=dev)
                logits, _ = self.combat_model(g, h, e, p, m)
                probs = torch.softmax(logits[0], dim=-1).cpu().tolist()
            return {aid: float(probs[aid]) for aid, ok in enumerate(obs["mask"]) if ok}, obs
        except Exception:
            return {}, None

    def choose_action(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        p = state.get("player") or {}
        ctx_info = state.get("context") or {}
        room_type = str(ctx_info.get("room_type", "Monster"))
        my_hp = int(p.get("hp", 50))
        my_max_hp = max(1, int(p.get("max_hp", 80)))
        my_block = int(p.get("block", 0))
        energy = int(state.get("energy", 0))

        rc = _extract_relic_buff_ctx(state)
        enemies = [
            _SimEnemy(
                index=int(e["index"]),
                hp=int(e.get("hp", 0)),
                max_hp=max(1, int(e.get("max_hp", 1))),
                block=int(e.get("block", 0)),
                incoming_dmg=_enemy_intent_damage(e),
                vulnerable=_enemy_power_amount(e, "VULNERABLE"),
                weak=_enemy_power_amount(e, "WEAK"),
            )
            for e in (state.get("enemies") or [])
            if int(e.get("hp", 0)) > 0
        ]
        if not enemies:
            return "end_turn", None

        hand = _extract_hand_cards(state.get("hand") or [], energy, self.meta)
        draw_pile = list(state.get("draw_pile") or [])
        discard_pile = list(state.get("discard_pile") or [])

        # Collect usable potions
        potions: list[tuple[int, PotionProfile]] = []
        for pot in p.get("potions") or []:
            prof = profile_potion(str(pot.get("id") or ""), self.meta, pot)
            if prof.usage in ("CombatOnly", "AnyTime") and not prof.is_revive:
                potions.append((int(pot["index"]), prof))

        priors, neural_obs = self._get_neural_priors(state)

        def prior_bonus_for(act: str, args: dict[str, Any] | None) -> float:
            if not priors or neural_obs is None:
                return 0.0
            aid = encode_expert_combat_action(act, args, neural_obs)
            prob = max(1e-4, priors.get(aid, 1e-4))
            return self.neural_prior_weight * math.log(prob)

        root = _SearchNode(
            energy=energy,
            my_block=my_block,
            bonus_str=0,
            bonus_dex=0,
            used_mask=0,
            used_pot_mask=0,
            potions_used=0,
            potion_cost=0.0,
            cards_played=0,
            attacks_played=0,
            pen_nib_ready=(rc.pen_nib_counter == 9),
            draw_bonus=0.0,
            power_bonus=0.0,
            prior_bonus=0.0,
            enemies=enemies,
            first_action=None,
        )

        best_score = _eval_terminal(root, rc, my_hp, my_max_hp, room_type) + prior_bonus_for("end_turn", None)
        best_action: tuple[str, dict[str, Any] | None] = ("end_turn", None)

        beam = [root]
        vuln_mult = 1.75 if rc.has_paper_phrog else 1.50
        max_cards = 6 if rc.has_velvet_choker else 12

        for depth in range(self.max_depth):
            next_beam: list[tuple[float, _SearchNode]] = []
            for node in beam:
                if not any(e.hp > 0 for e in node.enemies):
                    continue

                # 1. Expand playable hand cards
                if node.cards_played < max_cards:
                    for ci, card in enumerate(hand):
                        if (node.used_mask >> ci) & 1:
                            continue
                        if not card.can_play or card.is_curse_or_status:
                            continue
                        eff_cost = 0 if (rc.corruption and card.card_type == "Skill") else card.cost
                        if not card.is_x_cost and eff_cost > node.energy:
                            continue

                        targets: list[int | None]
                        if card.target_type == "AnyEnemy":
                            targets = [ei for ei, e in enumerate(node.enemies) if e.hp > 0]
                        else:
                            targets = [None]

                        for ti in targets:
                            new_en = [e.clone() for e in node.enemies]
                            e_spent = node.energy if card.is_x_cost else max(0, eff_cost)
                            new_energy = node.energy - e_spent + card.energy_gain
                            new_blk = node.my_block + max(0, card.block + node.bonus_dex)
                            if card.exhausts and rc.feel_no_pain > 0:
                                new_blk += rc.feel_no_pain

                            is_atk = card.card_type == "Attack"
                            new_attacks = node.attacks_played + (1 if is_atk else 0)
                            new_str = node.bonus_str + card.gains_str
                            new_dex = node.bonus_dex
                            nib_mult = 2.0 if (is_atk and node.pen_nib_ready) else 1.0
                            next_nib = False if (is_atk and node.pen_nib_ready) else node.pen_nib_ready

                            # Kunai / Shuriken / Fan 3-attack trigger
                            if is_atk and ((rc.attack_chain_counter + new_attacks) % 3 == 0):
                                if rc.has_shuriken:
                                    new_str += 1
                                if rc.has_kunai:
                                    new_dex += 1
                                if rc.has_fan:
                                    new_blk += 4

                            # Apply damage
                            if card.is_aoe:
                                for e in new_en:
                                    if e.hp <= 0:
                                        continue
                                    dmg = card.damage_by_target.get(e.index, card.base_damage) + node.bonus_str
                                    if e.vulnerable > 0 and card.damage_by_target.get(e.index) is None:
                                        dmg = int(dmg * vuln_mult)
                                    dmg = int(dmg * nib_mult)
                                    _apply_dmg(e, max(0, dmg))
                                    if card.applies_vuln:
                                        e.vulnerable += 2
                                    if card.applies_weak:
                                        e.weak += 2
                            elif ti is not None:
                                e = new_en[ti]
                                dmg = card.damage_by_target.get(e.index, card.base_damage) + node.bonus_str
                                if e.vulnerable > 0 and card.damage_by_target.get(e.index) is None:
                                    dmg = int(dmg * vuln_mult)
                                dmg = int(dmg * nib_mult)
                                _apply_dmg(e, max(0, dmg))
                                if card.applies_vuln:
                                    e.vulnerable += 2
                                if card.applies_weak:
                                    e.weak += 2

                            # Strict No-SL ISMC expected value of drawing cards
                            d_val = 0.0
                            if card.draw > 0:
                                d_val = _sample_expected_draw_value(
                                    draw_pile, discard_pile, card.draw, new_energy, self.meta, self.rng, self.ismc_samples
                                )

                            p_bonus = node.power_bonus + (26.0 if card.is_power else 0.0)
                            if card.ethereal:
                                p_bonus += 3.0

                            act_args: dict[str, Any] = {"card_index": card.index}
                            if ti is not None:
                                act_args["target_index"] = node.enemies[ti].index
                            act_tuple = ("play_card", act_args)
                            first_act = node.first_action or act_tuple
                            p_prior = node.prior_bonus + (prior_bonus_for(*act_tuple) if depth == 0 else 0.0)

                            child = _SearchNode(
                                energy=new_energy,
                                my_block=new_blk,
                                bonus_str=new_str,
                                bonus_dex=new_dex,
                                used_mask=node.used_mask | (1 << ci),
                                used_pot_mask=node.used_pot_mask,
                                potions_used=node.potions_used,
                                potion_cost=node.potion_cost,
                                cards_played=node.cards_played + 1,
                                attacks_played=new_attacks,
                                pen_nib_ready=next_nib,
                                draw_bonus=node.draw_bonus + d_val,
                                power_bonus=p_bonus,
                                prior_bonus=p_prior,
                                enemies=new_en,
                                first_action=first_act,
                            )
                            sc = _eval_terminal(child, rc, my_hp, my_max_hp, room_type)
                            if sc > best_score:
                                best_score = sc
                                best_action = first_act
                            next_beam.append((sc, child))

                # 2. Expand usable potions (cap at 1 potion per search line unless emergency)
                if node.potions_used < 2:
                    for pi, (pot_idx, prof) in enumerate(potions):
                        if (node.used_pot_mask >> pi) & 1:
                            continue
                        targets = (
                            [ei for ei, e in enumerate(node.enemies) if e.hp > 0]
                            if prof.target_type == "AnyEnemy"
                            else [None]
                        )
                        for ti in targets:
                            new_en = [e.clone() for e in node.enemies]
                            if prof.is_aoe_damage and prof.damage > 0:
                                for e in new_en:
                                    if e.hp > 0:
                                        _apply_dmg(e, prof.damage)
                            elif ti is not None and prof.damage > 0:
                                _apply_dmg(new_en[ti], prof.damage)
                            if ti is not None and prof.applies_vuln:
                                new_en[ti].vulnerable += 3
                            if ti is not None and prof.applies_weak:
                                new_en[ti].weak += 3

                            d_val = _sample_expected_draw_value(
                                draw_pile, discard_pile, prof.draw, node.energy + prof.energy, self.meta, self.rng, self.ismc_samples
                            ) if prof.draw > 0 else 0.0

                            act_args = {"potion_index": pot_idx}
                            if ti is not None:
                                act_args["target_index"] = node.enemies[ti].index
                            act_tuple = ("use_potion", act_args)
                            first_act = node.first_action or act_tuple
                            p_prior = node.prior_bonus + (prior_bonus_for(*act_tuple) if depth == 0 else 0.0)

                            child = _SearchNode(
                                energy=node.energy + prof.energy,
                                my_block=node.my_block + prof.block,
                                bonus_str=node.bonus_str + prof.strength,
                                bonus_dex=node.bonus_dex,
                                used_mask=node.used_mask,
                                used_pot_mask=node.used_pot_mask | (1 << pi),
                                potions_used=node.potions_used + 1,
                                potion_cost=node.potion_cost + max(1.0, prof.tier_value),
                                cards_played=node.cards_played,
                                attacks_played=node.attacks_played,
                                pen_nib_ready=node.pen_nib_ready,
                                draw_bonus=node.draw_bonus + d_val,
                                power_bonus=node.power_bonus + (prof.heal_pct_or_flat * 1.2) + prof.utility_combat_value,
                                prior_bonus=p_prior,
                                enemies=new_en,
                                first_action=first_act,
                            )
                            sc = _eval_terminal(child, rc, my_hp, my_max_hp, room_type)
                            if sc > best_score:
                                best_score = sc
                                best_action = first_act
                            next_beam.append((sc, child))

            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0], reverse=True)
            beam = [n for _, n in next_beam[: self.beam_width]]

        return best_action


def _apply_dmg(e: _SimEnemy, dmg: int) -> None:
    if dmg <= 0:
        return
    if e.block >= dmg:
        e.block -= dmg
    else:
        rem = dmg - e.block
        e.block = 0
        e.hp = max(0, e.hp - rem)


def choose_combat_card_select(state: dict[str, Any], meta: GameMetadata) -> tuple[str, dict[str, Any] | None]:
    """Tactical combat `card_select` handler (Exhaust / Discard / Upgrade / Headbutt / Copy)."""
    cards = state.get("cards") or []
    min_sel = max(1, int(state.get("min_select", 1)))
    if not cards:
        return "skip_select", None

    prompt = (
        str(state.get("prompt") or "") + " " + str(state.get("reason") or "") + " " + str(state.get("action") or "")
    ).lower()

    is_negative = any(kw in prompt for kw in ("exhaust", "discard", "remove", "burn", "消耗", "弃", "移除"))
    is_upgrade = any(kw in prompt for kw in ("upgrade", "升级", "armaments"))

    scored: list[tuple[float, int]] = []
    for i, c in enumerate(cards):
        cid = str(c.get("id") or "")
        cf = meta.get_card(cid)
        idx = int(c.get("index", i))
        if cf is None:
            scored.append((0.0, idx))
            continue

        if cf.is_curse_or_status:
            val = -100.0
        else:
            dmg = (cf.upgraded_damage if c.get("upgraded") else cf.damage) * cf.hits
            blk = cf.upgraded_block if c.get("upgraded") else cf.block
            val = (
                dmg * 1.1
                + blk * 1.1
                + cf.draw * 10.0
                + cf.energy_gain * 14.0
                + (22.0 if cf.card_type == "Power" else 0.0)
                + (12.0 if cf.gains_strength else 0.0)
                + (8.0 if cf.applies_vulnerable or cf.applies_weak else 0.0)
                + (6.0 if cf.rarity == "Rare" else (3.0 if cf.rarity == "Uncommon" else (-5.0 if cf.rarity == "Basic" else 0.0)))
            )
            if is_upgrade:
                up_gain = (cf.upgraded_damage - cf.damage) * cf.hits + (cf.upgraded_block - cf.block) + max(0, cf.cost - cf.upgraded_cost) * 14.0
                val = up_gain + (12.0 if cf.card_type == "Power" else 0.0) + (6.0 if cf.applies_vulnerable or cf.applies_weak else 0.0)

        scored.append((val, idx))

    if is_negative:
        scored.sort(key=lambda x: x[0])
    else:
        scored.sort(key=lambda x: x[0], reverse=True)

    chosen = [str(idx) for _, idx in scored[:min_sel]]
    return "select_cards", {"indices": ",".join(chosen)}
