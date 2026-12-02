"""Neural-Guided Strict No-SL Agent powered by Sts2EntityValueNet + Turn Planner.

Uses the trained Entity-Attention Value Network V_theta(s) for counterfactual
dynamic deck rating (Card Rewards, Shop, Rest Site Upgrades, Map Branches)
while combining our strict No-SL Turn-Level Combat Sequence Planner.
"""
from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from typing import Any

import torch

from .baseline_agent import HeuristicNoSlAgent
from .metadata import GameMetadata
from .neural_net import Sts2EntityValueNet, encode_entity_macro_sample
from .rating import SlangFormatter


class NeuralMacroNoSlAgent(HeuristicNoSlAgent):
    def __init__(
        self,
        meta: GameMetadata,
        model: Sts2EntityValueNet,
        device: torch.device | None = None,
        explore_temp: float = 0.0,
        rng_seed: int | None = None,
    ) -> None:
        super().__init__(meta)
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()
        self.explore_temp = explore_temp
        self.rng = random.Random(rng_seed)
        self.formatter = SlangFormatter()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        meta: GameMetadata,
        device: torch.device | None = None,
        explore_temp: float = 0.0,
    ) -> "NeuralMacroNoSlAgent":
        dev = device or torch.device("cpu")
        payload = torch.load(ckpt_path, map_location=dev, weights_only=True)
        cfg = payload.get("config") or {}
        model = Sts2EntityValueNet(
            d_model=int(cfg.get("d_model", 128)),
            n_heads=int(cfg.get("n_heads", 4)),
            n_layers=int(cfg.get("n_layers", 2)),
        )
        model.load_state_dict(payload["state_dict"])
        return cls(meta=meta, model=model, device=dev, explore_temp=explore_temp)

    def _pick_by_scores(self, scores: list[float]) -> int:
        if self.explore_temp <= 1e-6 or len(scores) <= 1:
            return max(range(len(scores)), key=lambda i: scores[i])
        max_s = max(scores)
        weights = [math.exp((s - max_s) / self.explore_temp) for s in scores]
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if r <= acc:
                return i
        return len(scores) - 1

    def _clone_with_deck(
        self, state: dict[str, Any], new_deck: list[dict[str, Any]], gold_delta: int = 0
    ) -> dict[str, Any]:
        st = {
            "ascension": state.get("ascension", 10),
            "game_mode": state.get("game_mode", "standard"),
            "context": state.get("context") or {},
            "players": state.get("players") or [state["player"]],
            "player": dict(state["player"]),
        }
        st["player"]["deck"] = new_deck
        st["player"]["gold"] = max(0, int(st["player"].get("gold", 0)) + gold_delta)
        return st

    def _decide_card_reward(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        cards = state.get("cards") or []
        can_skip = bool(state.get("can_skip", True))
        base_deck = list(state["player"].get("deck") or [])

        # Build batch: [skip_state, cand_0, cand_1, ...]
        candidates = [encode_entity_macro_sample(state, self.meta)]
        for c in cards:
            cand_deck = base_deck + [{"id": c["id"], "upgraded": bool(c.get("upgraded", False)), "cost": c.get("cost", 1)}]
            cand_st = self._clone_with_deck(state, cand_deck)
            candidates.append(encode_entity_macro_sample(cand_st, self.meta))

        evals = self.model.score_states(candidates, self.device)
        skip_eval = evals[0]
        card_evals = evals[1:]

        # Option indices: 0..len(cards)-1 for cards, len(cards) for skip (if can_skip)
        comp_scores = [e["composite"] for e in card_evals]
        if can_skip:
            comp_scores.append(skip_eval["composite"])

        chosen_idx = self._pick_by_scores(comp_scores)
        ctx = state.get("context") or {}

        options_log = []
        for c, ev in zip(cards, card_evals):
            dwr = ev["win_prob"] - skip_eval["win_prob"]
            # Use composite delta for badge ranking if win_prob is still near 0 early in training
            display_delta = dwr if abs(dwr) >= 0.002 else (ev["composite"] - skip_eval["composite"])
            grade, slang, badge = self.formatter.format_badge(display_delta)
            options_log.append({
                "label": f"{c.get('name', c['id'])} ({c['id']})",
                "delta_wr": display_delta,
                "grade": grade,
                "slang": slang,
                "badge": badge,
                "dim_deltas": {
                    "act1": ev["act1_clear"] - skip_eval["act1_clear"],
                    "act2": ev["act2_clear"] - skip_eval["act2_clear"],
                    "act3": ev["act3_clear"] - skip_eval["act3_clear"],
                },
            })

        chosen_label = (
            options_log[chosen_idx]["label"]
            if chosen_idx < len(cards)
            else "SKIP (跳过)"
        )
        self.review_events.append({
            "type": "card_reward",
            "act": ctx.get("act", 1),
            "floor": ctx.get("floor", 1),
            "base_wr": skip_eval["win_prob"],
            "chosen": chosen_label,
            "options": options_log,
        })

        if chosen_idx < len(cards):
            return "select_card_reward", {"card_index": chosen_idx}
        return "skip_card_reward", None

    def _decide_shop(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        p = state["player"]
        gold = int(p.get("gold", 0))
        deck = list(p.get("deck") or [])
        potions = list(p.get("potions") or [])
        max_pots = int(p.get("max_potions", 2))

        # 1. STS2 removal economics: cheap removal (<= 125G) is great for Strikes/Curses;
        # once removal >= 175G, only pay to purge a real Curse (prefer relics/cards/potions over expensive thinning).
        rem_cost = state.get("card_removal_cost")
        if rem_cost is not None and gold >= int(rem_cost) and len(deck) >= 12:
            rc = int(rem_cost)
            has_curse = any(c.get("type") == "Curse" and c.get("id") != "CARD.ASCENDERS_BANE" for c in deck)
            has_basic = any("STRIKE" in str(c.get("id", "")) or "DEFEND" in str(c.get("id", "")) for c in deck)
            if (rc <= 125 and (has_curse or has_basic)) or (rc <= 175 and has_curse):
                return "remove_card", None

        # 2. Evaluate stocked affordable cards using neural V_theta(s)
        stocked = [
            c for c in (state.get("cards") or [])
            if c.get("is_stocked") and int(c.get("cost", 9999)) <= gold
        ]
        if stocked:
            samples = [encode_entity_macro_sample(state, self.meta)]
            for c in stocked:
                cand_deck = deck + [{"id": c["id"], "upgraded": False, "cost": c.get("card_cost", 1)}]
                samples.append(
                    encode_entity_macro_sample(
                        self._clone_with_deck(state, cand_deck, gold_delta=-int(c["cost"])),
                        self.meta,
                    )
                )
            evals = self.model.score_states(samples, self.device)
            base_c = evals[0]["composite"]
            best_i = max(range(len(stocked)), key=lambda i: evals[i + 1]["composite"])
            if evals[best_i + 1]["composite"] - base_c > 0.012:
                return "buy_card", {"card_index": stocked[best_i]["index"]}

        # 3. Buy affordable relic (up to 320G — relics compound strongly across STS2)
        for r in sorted(
            [r for r in (state.get("relics") or []) if r.get("is_stocked")],
            key=lambda x: int(x.get("cost", 9999)),
        ):
            if int(r.get("cost", 9999)) <= min(gold, 320):
                return "buy_relic", {"relic_index": r["index"]}

        # 4. Buy high-impact potion if open slot and affordable (<= 95G)
        if len(potions) < max_pots:
            from .potions import profile_potion

            best_pot = None
            best_val = 4.5
            for pot in state.get("potions") or []:
                if not pot.get("is_stocked") or int(pot.get("cost", 9999)) > min(gold, 95):
                    continue
                prof = profile_potion(str(pot.get("id") or ""), self.meta, pot)
                if prof.tier_value > best_val:
                    best_val = prof.tier_value
                    best_pot = pot
            if best_pot is not None:
                return "buy_potion", {"potion_index": best_pot["index"]}

        return "leave_room", None

    def _decide_card_select(self, state: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        cards = state.get("cards") or []
        min_sel = max(1, int(state.get("min_select", 1)))
        if not cards:
            return "skip_select", None
        prompt = (state.get("prompt") or "").lower()
        is_upgrade = any(w in prompt for w in ("upgrade", "升级", "smith", "锻造"))
        is_remove = any(w in prompt for w in ("remove", "移除"))

        if min_sel == 1 and (is_upgrade or is_remove) and len(cards) <= 30:
            deck = list(state["player"].get("deck") or [])
            samples = []
            for c in cards:
                cand_deck = copy.deepcopy(deck)
                cid = c.get("id", "")
                if is_upgrade:
                    for dc in cand_deck:
                        if dc.get("id") == cid and not dc.get("upgraded"):
                            dc["upgraded"] = True
                            break
                elif is_remove:
                    for idx, dc in enumerate(cand_deck):
                        if dc.get("id") == cid:
                            cand_deck.pop(idx)
                            break
                samples.append(encode_entity_macro_sample(self._clone_with_deck(state, cand_deck), self.meta))
            evals = self.model.score_states(samples, self.device)
            best_i = max(range(len(cards)), key=lambda i: evals[i]["composite"])
            return "select_cards", {"indices": str(cards[best_i]["index"])}

        return super()._decide_card_select(state)
