"""Phase 2 Strict No-SL Baseline Agent for Ironclad A10.

Combines:
1. Tactical Combat Planner: computes exact incoming damage, prioritizes lethal
   kills, applies Vulnerable/Strength/Powers before attacks, optimizes block vs
   HP preservation, and uses combat potions on high-threat turns.
2. Macro Dynamic Rating Policy: selects/skips card rewards, rest-site heals vs
   optimal upgrades, and shop purchases using DynamicDeckEvaluator delta-WR.
3. DP Map Path Planner: evaluates full remaining paths to Act Boss based on
   current deck readiness, HP ratio, and gold.
"""
from __future__ import annotations

from typing import Any

from .metadata import GameMetadata
from .potions import profile_potion, should_drink_out_of_combat
from .rating import ChoiceRating, DeckEvaluation, DynamicDeckEvaluator
from .turn_planner import plan_next_combat_action


class HeuristicNoSlAgent:
    def __init__(self, meta: GameMetadata, evaluator: DynamicDeckEvaluator | None = None) -> None:
        self.meta = meta
        self.evaluator = evaluator or DynamicDeckEvaluator(meta)
        self.review_events: list[dict[str, Any]] = []

    def reset_run_log(self) -> None:
        self.review_events = []

    def act(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        dec = state.get("decision")
        if dec == "combat_play":
            return self._decide_combat(state)
        if dec == "reward_screen":
            return self._decide_reward_screen(state)
        if dec == "card_reward":
            return self._decide_card_reward(state)
        if dec == "map_select":
            return self._decide_map(state)
        if dec == "rest_site":
            return self._decide_rest(state)
        if dec == "shop":
            return self._decide_shop(state)
        if dec == "event_choice":
            return self._decide_event(state)
        if dec == "card_select":
            return self._decide_card_select(state)
        if dec == "bundle_select":
            return "select_bundle", {"bundle_index": 0}
        return "proceed", None

    # ─── Micro: Combat Tactical Planner (Strictly No-SL) ───

    def _incoming_damage(self, enemies: list[dict[str, Any]]) -> int:
        total = 0
        for e in enemies:
            if e.get("hp", 0) <= 0:
                continue
            for intent in e.get("intents") or []:
                if "total_damage" in intent:
                    total += int(intent["total_damage"])
                elif "damage" in intent:
                    total += int(intent["damage"]) * int(intent.get("hits", 1))
        return total

    def _card_damage_on_target(self, card: dict[str, Any], target_idx: int, energy: int) -> int:
        for row in card.get("damage_by_target") or []:
            if row.get("target_index") == target_idx:
                if "total_damage" in row:
                    return int(row["total_damage"])
                if "damage" in row:
                    return int(row["damage"]) * int(row.get("repeat", 1))
        stats = card.get("stats") or {}
        dmg = int(stats.get("calculateddamage") or stats.get("damage") or 0)
        rep = int(stats.get("repeat") or 1)
        cf = self.meta.get_card(card.get("id", ""))
        if cf and cf.is_x_cost:
            rep = max(1, energy)
        return dmg * rep

    def _card_block(self, card: dict[str, Any]) -> int:
        stats = card.get("stats") or {}
        return int(stats.get("calculatedblock") or stats.get("block") or 0)

    def _decide_combat(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        return plan_next_combat_action(state, self.meta, beam_width=24, max_depth=5)

    def _decide_reward_screen(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        """Full human-parity post-combat reward handler (relics, multi-card rewards, A4/A10 potion swapping)."""
        rewards = state.get("rewards") or []
        if not rewards:
            return "skip_rewards", None

        p = state["player"]
        hp = int(p.get("hp", 64))
        max_hp = int(p.get("max_hp", 80))
        held_potions = p.get("potions") or []
        has_open_slot = bool(state.get("has_open_potion_slots", len(held_potions) < int(p.get("max_potions", 2))))

        # 1. Drink out-of-combat AnyTime potions (e.g., Fruit Juice / Blood Potion when low HP or full slots)
        for pot in held_potions:
            prof = profile_potion(str(pot.get("id", "")), self.meta, pot)
            if should_drink_out_of_combat(prof, hp, max_hp, slots_full=not has_open_slot):
                return "use_potion", {"potion_index": int(pot["index"])}

        # 2. Claim relics first (relics can affect card rewards/gold/HP)
        for r in rewards:
            if r.get("reward_type") == "relic" and r.get("can_claim", True):
                return "claim_reward", {"reward_index": int(r["index"])}

        # 3. Handle potion rewards (take if open slot; swap weakest held potion if new potion is strictly better!)
        for r in rewards:
            if r.get("reward_type") == "potion":
                if r.get("can_claim", False) or has_open_slot:
                    return "claim_reward", {"reward_index": int(r["index"])}
                if held_potions:
                    new_prof = profile_potion(str(r.get("id", "")), self.meta, r)
                    held_scored = [
                        (profile_potion(str(hp_pot.get("id", "")), self.meta, hp_pot).tier_value, hp_pot)
                        for hp_pot in held_potions
                    ]
                    weakest_val, weakest_pot = min(held_scored, key=lambda x: x[0])
                    if new_prof.tier_value >= weakest_val + 1.0:
                        return "discard_potion", {"potion_index": int(weakest_pot["index"])}

        # 4. Open card rewards sequentially (never drops 2nd+ card rewards!)
        for r in rewards:
            if r.get("reward_type") == "card" and r.get("can_claim", True):
                return "claim_reward", {"reward_index": int(r["index"])}

        # 5. Claim any remaining generic claimable reward, else skip remaining unwanted potions/rewards
        for r in rewards:
            if r.get("reward_type") not in ("potion",) and r.get("can_claim", True):
                return "claim_reward", {"reward_index": int(r["index"])}
        return "skip_rewards", None

    # ─── Macro: Card Rewards, Rest Sites, Shops, Map DP ───

    def _decide_card_reward(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        base_ev, ratings = self.evaluator.rate_card_reward(state)
        cards = state.get("cards") or []
        can_skip = bool(state.get("can_skip", True))

        best_idx = -1
        best_dwr = 0.0 if can_skip else -1e9
        for i, r in enumerate(ratings):
            if r.delta_wr > best_dwr:
                best_dwr = r.delta_wr
                best_idx = i

        ctx = state.get("context") or {}
        chosen_label = ratings[best_idx].label if best_idx >= 0 else "SKIP (跳过)"
        self.review_events.append({
            "type": "card_reward",
            "act": ctx.get("act", 1),
            "floor": ctx.get("floor", 1),
            "base_wr": base_ev.expected_wr,
            "dimensions": base_ev.dimensions,
            "chosen": chosen_label,
            "chosen_delta_wr": best_dwr if best_idx >= 0 else 0.0,
            "options": [
                {
                    "label": r.label,
                    "delta_wr": r.delta_wr,
                    "grade": r.grade,
                    "slang": r.slang,
                    "badge": r.badge,
                    "dim_deltas": r.dim_deltas,
                }
                for r in ratings
            ],
        })

        if best_idx >= 0 and (best_dwr > 0.001 or not can_skip):
            return "select_card_reward", {"card_index": best_idx}
        return "skip_card_reward", None

    def _decide_map(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        choices = state.get("choices") or []
        if not choices:
            return "proceed", None

        p = state["player"]
        hp, max_hp = int(p.get("hp", 64)), int(p.get("max_hp", 80))
        gold = int(p.get("gold", 0))
        hp_ratio = hp / max(1, max_hp)
        act = int(state.get("act", 1))
        floor = int(state.get("floor", 1))

        ev = self.evaluator.evaluate(
            list(p.get("deck") or []),
            list(p.get("relics") or []),
            list(p.get("potions") or []),
            hp, max_hp, gold, act, floor, int(state.get("ascension", 10)),
        )

        # Build node lookup from full Act map ("rows" is list of row lists) for full-Act DP lookahead!
        map_data = state.get("map") or {}
        nodes_by_coord: dict[tuple[int, int], dict[str, Any]] = {}
        for row_nodes in map_data.get("rows") or []:
            if isinstance(row_nodes, list):
                for node in row_nodes:
                    nodes_by_coord[(int(node["col"]), int(node["row"]))] = node
        boss_node = map_data.get("boss")
        if isinstance(boss_node, dict) and "col" in boss_node and "row" in boss_node:
            nodes_by_coord[(int(boss_node["col"]), int(boss_node["row"]))] = boss_node

        # On A10, avoid early Act 1 Elites before adding at least 3 solid cards or when below 72% HP!
        non_basic_cards = sum(
            1 for c in (p.get("deck") or [])
            if c.get("id") not in ("CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD", "CARD.BASH", "CARD.ASCENDERS_BANE")
        )
        ready_for_elite = (
            (act == 1 and non_basic_cards >= 3 and ev.dimensions["frontload"] >= 0.48 and hp_ratio >= 0.72)
            or (act >= 2 and ev.dimensions["defense"] >= 0.48 and hp_ratio >= 0.74)
        )

        def node_value(ntype: str, row: int) -> float:
            if ntype == "RestSite":
                return 10.5 if hp_ratio < 0.65 else 5.5
            if ntype == "Treasure":
                return 8.5
            if ntype == "Shop":
                return 7.0 if gold >= 170 else 1.2
            if ntype == "Elite":
                if ready_for_elite and row >= 6:
                    return 7.5
                return -14.0 if (hp_ratio < 0.68 or row < 6) else -2.0
            if ntype == "Monster":
                return 4.5 if (act == 1 and row <= 4) else 2.6
            if ntype == "Unknown":
                return 3.8
            if ntype == "Boss":
                return 5.0
            return 1.0

        memo: dict[tuple[int, int], float] = {}

        def dp(coord: tuple[int, int], depth: int = 0) -> float:
            if coord in memo:
                return memo[coord]
            node = nodes_by_coord.get(coord)
            if node is None or depth > 18:
                return 0.0
            val = node_value(str(node.get("type", "")), coord[1])
            children = node.get("children") or []
            if children:
                best_child = max(dp((int(ch["col"]), int(ch["row"])), depth + 1) for ch in children)
                val += 0.88 * best_child
            memo[coord] = val
            return val

        scored = []
        for ch in choices:
            coord = (int(ch["col"]), int(ch["row"]))
            score = dp(coord) if coord in nodes_by_coord else node_value(str(ch.get("type", "")), coord[1])
            scored.append((score, ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0][1]

        if len(choices) > 1:
            self.review_events.append({
                "type": "map_select",
                "act": act,
                "floor": floor,
                "base_wr": ev.expected_wr,
                "chosen": f"({best['col']},{best['row']}) {best['type']}",
                "options": [
                    {"label": f"({c['col']},{c['row']}) {c['type']}", "path_score": round(sc, 2)}
                    for sc, c in scored
                ],
            })

        return "select_map_node", {"col": best["col"], "row": best["row"]}

    def _decide_rest(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        opts = [o for o in (state.get("options") or []) if o.get("is_enabled", True)]
        if not opts:
            return "leave_room", None
        p = state["player"]
        hp_ratio = int(p.get("hp", 50)) / max(1, int(p.get("max_hp", 80)))
        heal = next((o for o in opts if o.get("option_id") == "HEAL"), None)
        smith = next((o for o in opts if o.get("option_id") == "SMITH"), None)
        if heal and hp_ratio < 0.65:
            return "choose_option", {"option_index": heal["index"]}
        if smith:
            return "choose_option", {"option_index": smith["index"]}
        return "choose_option", {"option_index": opts[0]["index"]}

    def _decide_shop(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        p = state["player"]
        gold = int(p.get("gold", 0))
        deck = list(p.get("deck") or [])
        relics = list(p.get("relics") or [])
        potions = list(p.get("potions") or [])
        hp, max_hp = int(p.get("hp", 64)), int(p.get("max_hp", 80))
        ctx = state.get("context") or {}
        act = int(ctx.get("act", 1))
        floor = int(ctx.get("floor", 1))
        asc = int(state.get("ascension", 10))

        # 1. Remove Strike / Curse if affordable and worthwhile
        rem_cost = state.get("card_removal_cost")
        has_removable = any(
            c.get("id") in ("CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD") or c.get("type") == "Curse"
            for c in deck
            if c.get("id") != "CARD.ASCENDERS_BANE"
        )
        if rem_cost is not None and gold >= int(rem_cost) and int(rem_cost) <= 100 and has_removable and len(deck) >= 12:
            return "remove_card", None

        # 2. Buy high-ΔWR stocked card
        base = self.evaluator.evaluate(deck, relics, potions, hp, max_hp, gold, act, floor, asc)
        best_card_idx = -1
        best_val = 0.015
        for c in state.get("cards") or []:
            if not c.get("is_stocked") or int(c.get("cost", 9999)) > gold:
                continue
            cand = deck + [{"id": c["id"], "upgraded": False}]
            ev = self.evaluator.evaluate(cand, relics, potions, hp, max_hp, gold - int(c["cost"]), act, floor, asc)
            dwr = ev.expected_wr - base.expected_wr
            if dwr > best_val:
                best_val = dwr
                best_card_idx = c["index"]
        if best_card_idx >= 0:
            return "buy_card", {"card_index": best_card_idx}

        # 3. Buy an affordable relic if gold allows
        for r in state.get("relics") or []:
            if r.get("is_stocked") and int(r.get("cost", 9999)) <= gold and int(r.get("cost", 9999)) <= 220:
                return "buy_relic", {"relic_index": r["index"]}

        return "leave_room", None

    def _decide_event(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        opts = [o for o in (state.get("options") or []) if not o.get("is_locked")]
        if not opts:
            return "leave_room", None
        p = state["player"]
        hp_ratio = int(p.get("hp", 64)) / max(1, int(p.get("max_hp", 80)))
        # Avoid curse/heavy-hp-loss event choices when possible
        def opt_score(o: dict[str, Any]) -> float:
            desc = ((o.get("description") or "") + " " + (o.get("title") or "")).lower()
            sc = 0.0
            if "curse" in desc or "诅咒" in desc or "贪婪" in desc:
                sc -= 15.0
            if "relic" in desc or "遗物" in desc:
                sc += 8.0
            if "upgrade" in desc or "升级" in desc:
                sc += 6.0
            if "heal" in desc or "回复" in desc:
                sc += 10.0 if hp_ratio < 0.65 else 2.0
            if "lose" in desc or "失去" in desc:
                sc -= 6.0 if hp_ratio < 0.55 else 2.0
            return sc
        best = max(opts, key=opt_score)
        return "choose_option", {"option_index": best["index"]}

    def _decide_card_select(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        cards = state.get("cards") or []
        min_sel = max(1, int(state.get("min_select", 1)))
        if not cards:
            return "skip_select", None
        prompt = (state.get("prompt") or "").lower()
        is_remove = any(w in prompt for w in ("remove", "移除", "exhaust", "消耗", "discard", "弃", "transform", "变化"))

        # Rank cards using metadata features: remove Strikes/Curses first, upgrade highest-value cards first!
        def card_keep_value(c: dict[str, Any]) -> float:
            cid = c.get("id", "")
            cf = self.meta.get_card(cid)
            if cf is None:
                return 0.0
            if cf.is_curse_or_status:
                return -10.0
            if cf.rarity == "Basic":
                return 0.5 if cid == "CARD.BASH" else -2.0
            base = {"Rare": 5.0, "Uncommon": 3.0, "Common": 1.5}.get(cf.rarity, 1.0)
            if not is_remove:
                # For upgrade selection: value cost reduction or strong stat delta
                if cf.upgraded_cost < cf.cost:
                    base += 4.0
                base += (cf.upgraded_damage - cf.damage) * 0.4 + (cf.upgraded_block - cf.block) * 0.4
            return base

        ranked = sorted(cards, key=card_keep_value, reverse=not is_remove)
        chosen = [str(c["index"]) for c in ranked[:min_sel]]
        return "select_cards", {"indices": ",".join(chosen)}
