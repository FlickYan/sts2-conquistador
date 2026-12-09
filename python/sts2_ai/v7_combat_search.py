"""Brain v7 Strict No-SL Neural-Guided 1-Turn Combat Beam Search.

Combines:
  1. Exact live single-turn combat simulation (reusing STS2 live `damage_by_target`,
     resolved costs, block, Vulnerable/Weak/Frail, Orichalcum, Pen Nib, Feel No Pain,
     Kunai/Shuriken/Fan, Velvet Choker, and enemy attack intents).
  2. Strict No-SL K-world Monte Carlo estimation over the canonically unordered `draw_pile`
     multiset when evaluating card-draw cards (NEVER inspects true draw order or RNG).
  3. Neural Policy Prior π_combat(a|s) from `Sts2UnifiedEntityAgentV7` (or v6) for prior
     guidance + exact lethal priority + search-improved policy distribution `improved_probs`
     for AlphaZero-style search-to-greedy distillation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from .combat_search import (
    _RelicCombatCtx,
    _SearchNode,
    _apply_dmg,
    _eval_terminal,
    _extract_relic_buff_ctx,
)
from .entity_obs import MAX_ACTIONS, encode_v4_obs
from .entity_vocab import EntityVocab
from .metadata import GameMetadata
from .turn_planner import (
    _HandCard,
    _SimEnemy,
    _enemy_intent_damage,
    _enemy_power_amount,
    _extract_hand_cards,
)


@dataclass
class CombatSearchResult:
    best_action_idx: int
    best_cmd: str
    best_args: dict[str, Any] | None
    best_score: float
    found_lethal: bool
    improved_probs: list[float]   # Length MAX_ACTIONS, normalized over legal actions for distillation
    nodes_expanded: int


def _estimate_draw_k_worlds(
    draw_pile: list[dict[str, Any]],
    draw_count: int,
    energy_left: int,
    meta: GameMetadata,
    k_worlds: int,
    rng: random.Random,
) -> float:
    """Strict No-SL K-world expected value of drawing `draw_count` cards from unordered `draw_pile`.

    Canonically sorts `draw_pile` first so input ordering can NEVER affect the estimate!
    """
    if draw_count <= 0 or not draw_pile or energy_left <= 0:
        return 0.0
    # Canonical sort guarantees 100% invariance to input list order (strict No-SL barrier!)
    canon = sorted(
        draw_pile,
        key=lambda c: (str(c.get("id") or ""), bool(c.get("upgraded")), int(c.get("cost", 1))),
    )
    n = len(canon)
    d = min(draw_count, n)
    total_val = 0.0
    for _ in range(max(1, k_worlds)):
        sampled = rng.sample(canon, d)
        rem_e = energy_left
        world_val = 0.0
        for c in sampled:
            cost = int(c.get("cost", 1))
            if cost < 0 or cost > rem_e:
                continue
            cf = meta.get_card(str(c.get("id") or ""))
            if cf is None:
                continue
            val = 0.0
            if cf.damage > 0:
                val += cf.damage * 0.9
            if cf.block > 0:
                val += cf.block * 0.85
            if cf.card_type == "Power":
                val += 8.0
            if val > 0.0:
                rem_e -= cost
                world_val += val
        total_val += world_val
    return (total_val / max(1, k_worlds)) * 0.45


def _match_first_action_to_idx(
    first_action: tuple[str, dict[str, Any] | None] | None,
    act_payloads: list[tuple[str, dict[str, Any] | None]],
) -> int:
    if first_action is None:
        for i, (cmd, _) in enumerate(act_payloads):
            if cmd == "end_turn":
                return i
        return 0
    f_cmd, f_args = first_action
    for i, (cmd, args) in enumerate(act_payloads):
        if cmd == f_cmd and (args or {}) == (f_args or {}):
            return i
    for i, (cmd, args) in enumerate(act_payloads):
        if cmd == f_cmd and f_args and args and args.get("card_index") == f_args.get("card_index"):
            return i
    return 0


def _apply_card_v7(
    node: _SearchNode,
    ci: int,
    card: _HandCard,
    ti: int | None,
    ctx: _RelicCombatCtx,
    init_vuln: dict[int, int],
) -> _SearchNode | None:
    eff_cost = 0 if (ctx.corruption and card.card_type == "Skill") else card.cost
    if not card.is_x_cost and eff_cost > node.energy:
        return None
    if card.is_x_cost and node.energy <= 0:
        return None

    new_en = [e.clone() for e in node.enemies]
    e_spent = node.energy if card.is_x_cost else max(0, eff_cost)
    new_energy = node.energy - e_spent + card.energy_gain
    new_blk = node.my_block + (max(0, card.block + node.bonus_dex) if card.block > 0 else 0)
    if card.exhausts and ctx.feel_no_pain > 0:
        new_blk += ctx.feel_no_pain

    is_atk = card.card_type == "Attack"
    new_attacks = node.attacks_played + (1 if is_atk else 0)
    new_str = node.bonus_str + card.gains_str
    new_dex = node.bonus_dex
    nib_mult = 2.0 if (is_atk and node.pen_nib_ready) else 1.0
    next_nib = False if (is_atk and node.pen_nib_ready) else node.pen_nib_ready

    if is_atk and ((ctx.attack_chain_counter + new_attacks) % 3 == 0):
        if ctx.has_shuriken:
            new_str += 1
        if ctx.has_kunai:
            new_dex += 1
        if ctx.has_fan:
            new_blk += 4

    vuln_mult = 1.75 if ctx.has_paper_phrog else 1.50

    def _hit(enemy: _SimEnemy) -> None:
        base = card.damage_by_target.get(enemy.index, card.base_damage)
        if base <= 0 and not card.applies_vuln and not card.applies_weak:
            return
        dmg = base + node.bonus_str
        # Apply Vulnerable multiplier if enemy became Vulnerable mid-turn (or damage_by_target absent)
        if enemy.vulnerable > 0 and (enemy.index not in card.damage_by_target or init_vuln.get(enemy.index, 0) == 0):
            dmg = int(dmg * vuln_mult)
        dmg = int(dmg * nib_mult)
        if dmg > 0:
            _apply_dmg(enemy, dmg)
        if card.applies_vuln:
            enemy.vulnerable += 2
        if card.applies_weak:
            enemy.weak += 2

    if card.is_aoe:
        for e in new_en:
            if e.hp > 0:
                _hit(e)
    elif ti is not None and 0 <= ti < len(new_en):
        _hit(new_en[ti])

    p_bonus = node.power_bonus + (26.0 if card.is_power else 0.0) + (3.0 if card.ethereal else 0.0)
    act_args: dict[str, Any] = {"card_index": card.index}
    if ti is not None and 0 <= ti < len(node.enemies):
        act_args["target_index"] = node.enemies[ti].index
    act_tuple: tuple[str, dict[str, Any] | None] = ("play_card", act_args)
    first_act = node.first_action or act_tuple

    return _SearchNode(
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
        draw_bonus=node.draw_bonus,
        power_bonus=p_bonus,
        prior_bonus=node.prior_bonus,
        enemies=new_en,
        first_action=first_act,
    )


def run_v7_combat_beam_search(
    state: dict[str, Any],
    meta: GameMetadata,
    vocab: EntityVocab,
    prior_probs: list[float] | None = None,
    beam_width: int = 12,
    max_depth: int = 6,
    k_worlds: int = 6,
    prior_weight: float = 4.0,
    distill_temp: float = 6.0,
    seed: int = 0,
    obs: dict[str, Any] | None = None,
) -> CombatSearchResult:
    """Run strict No-SL neural-guided 1-turn beam search over `combat_play` state.

    Args:
        state: Strict No-SL `combat_play` state dict from `Sts2Headless`.
        meta: Loaded `GameMetadata`.
        vocab: Loaded `EntityVocab`.
        prior_probs: Optional neural policy probabilities (length >= len(act_payloads)).
        beam_width: Beam width per depth ply.
        max_depth: Maximum cards chained in a single turn.
        k_worlds: Number of independent unordered draw-pile samples for card-draw lines.
        prior_weight: Weight on neural log-prior tie-breaking.
        distill_temp: Softmax temperature converting per-root-action search scores into `improved_probs`.
        seed: Deterministic RNG seed for K-world draw estimation.
        obs: Optional pre-computed `encode_v4_obs(state, meta, vocab)`.
    """
    if obs is None:
        obs = encode_v4_obs(state, meta, vocab)
    act_payloads: list[tuple[str, dict[str, Any] | None]] = obs["act_payloads"]
    n_acts = len(act_payloads)

    if n_acts <= 1 or state.get("decision") != "combat_play":
        probs = [0.0] * MAX_ACTIONS
        if n_acts >= 1:
            probs[0] = 1.0
            cmd, args = act_payloads[0]
        else:
            cmd, args = "end_turn", None
        return CombatSearchResult(0, cmd, args, 0.0, False, probs, 1)

    p = state.get("player") or {}
    my_hp = int(p.get("hp", 50))
    my_max_hp = max(1, int(p.get("max_hp", 80)))
    my_block = int(p.get("block", 0))
    energy = int(state.get("energy", 3))
    room_type = str((state.get("context") or {}).get("room_type") or "Monster")
    draw_pile = state.get("draw_pile") or []

    ctx: _RelicCombatCtx = _extract_relic_buff_ctx(state)
    hand_cards: list[_HandCard] = _extract_hand_cards(state.get("hand") or [], energy, meta)
    enemies: list[_SimEnemy] = []
    for i, e in enumerate(state.get("enemies") or []):
        hp = int(e.get("hp", 0))
        if hp <= 0:
            continue
        enemies.append(
            _SimEnemy(
                index=int(e.get("index", i)),
                hp=hp,
                max_hp=max(1, int(e.get("max_hp", hp))),
                block=int(e.get("block", 0)),
                incoming_dmg=_enemy_intent_damage(e),
                vulnerable=_enemy_power_amount(e, "VULNERABLE"),
                weak=_enemy_power_amount(e, "WEAK"),
            )
        )

    # Map candidate action -> prior log-bonus
    action_prior: dict[int, float] = {}
    if prior_probs is not None:
        for idx in range(n_acts):
            pr = max(1e-5, float(prior_probs[idx]))
            action_prior[idx] = prior_weight * math.log(pr)

    # Index of end_turn action
    end_turn_idx = _match_first_action_to_idx(None, act_payloads)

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
        pen_nib_ready=(ctx.pen_nib_counter == 9),
        draw_bonus=0.0,
        power_bonus=0.0,
        prior_bonus=0.0,
        enemies=enemies,
        first_action=None,
    )

    # Track best terminal score achieved for each root legal action index!
    root_scores: dict[int, float] = {}
    root_lethal: dict[int, bool] = {}

    end_score = _eval_terminal(root, ctx, my_hp, my_max_hp, room_type) + action_prior.get(end_turn_idx, 0.0)
    root_scores[end_turn_idx] = end_score
    root_lethal[end_turn_idx] = False

    # Also seed non-card legal actions (e.g. potions) with baseline + prior so they remain selectable when strongly preferred
    for idx, (cmd, _) in enumerate(act_payloads):
        if cmd == "use_potion":
            # Potions keep neural prior guidance when neural policy strongly favors them
            root_scores[idx] = end_score - 1.5 + action_prior.get(idx, 0.0)
            root_lethal[idx] = False

    rng = random.Random(seed)
    init_vuln = {e.index: e.vulnerable for e in enemies}
    beam: list[_SearchNode] = [root]
    nodes_expanded = 1

    for depth in range(max_depth):
        next_beam: list[tuple[float, _SearchNode]] = []
        for node in beam:
            if ctx.has_velvet_choker and node.cards_played >= 6:
                continue
            if all(e.hp <= 0 for e in node.enemies):
                continue

            for ci, card in enumerate(hand_cards):
                if node.used_mask & (1 << ci):
                    continue
                if not card.can_play or card.is_curse_or_status:
                    continue

                if card.target_type == "AnyEnemy":
                    targets: list[int | None] = [ei for ei, e in enumerate(node.enemies) if e.hp > 0]
                else:
                    targets = [None]

                for tgt in targets:
                    child = _apply_card_v7(node, ci, card, tgt, ctx, init_vuln)
                    if child is None:
                        continue
                    nodes_expanded += 1

                    if card.draw > 0 and draw_pile:
                        child.draw_bonus += _estimate_draw_k_worlds(
                            draw_pile, card.draw, child.energy, meta, k_worlds, rng
                        )

                    root_idx = _match_first_action_to_idx(child.first_action, act_payloads)
                    if depth == 0:
                        child.prior_bonus += action_prior.get(root_idx, 0.0)

                    is_lethal = all(e.hp <= 0 for e in child.enemies)
                    sc = _eval_terminal(child, ctx, my_hp, my_max_hp, room_type) + child.prior_bonus
                    if is_lethal:
                        sc += 250.0  # Strict exact-lethal dominance bonus

                    if root_idx not in root_scores or sc > root_scores[root_idx]:
                        root_scores[root_idx] = sc
                        root_lethal[root_idx] = is_lethal

                    # Stop expanding after a card draw so true revealed cards are planned next step
                    if not is_lethal and card.draw == 0:
                        next_beam.append((sc, child))

        if not next_beam:
            break
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = [nd for _, nd in next_beam[:beam_width]]

    # Pick highest-scoring root action (guaranteed legal)
    best_idx = max(root_scores.keys(), key=lambda i: root_scores[i])
    best_score = root_scores[best_idx]
    found_lethal = bool(root_lethal.get(best_idx, False))

    # Convert root search scores into a clean probability distribution over legal actions for distillation
    improved = [0.0] * MAX_ACTIONS
    temp = max(0.5, float(distill_temp))
    max_s = max(root_scores.values())
    raw_w = {i: math.exp(max(-30.0, (s - max_s) / temp)) for i, s in root_scores.items()}
    # Ensure any remaining unexpanded legal actions get tiny epsilon mass so KL stays smooth
    for i in range(n_acts):
        if i not in raw_w:
            raw_w[i] = 1e-4
    z = sum(raw_w.values())
    for i, w in raw_w.items():
        if i < MAX_ACTIONS:
            improved[i] = w / z

    best_cmd, best_args = act_payloads[best_idx]
    return CombatSearchResult(
        best_action_idx=best_idx,
        best_cmd=best_cmd,
        best_args=best_args,
        best_score=float(best_score),
        found_lethal=found_lethal,
        improved_probs=improved,
        nodes_expanded=nodes_expanded,
    )
