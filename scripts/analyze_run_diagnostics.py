#!/usr/bin/env python3
"""Character-Stratified Death Attribution & Decision Diagnostic Analyzer (Strict No-SL).

Analyzes per-character bottlenecks for STS2 v0.114.0+:
  1. Monster / Elite / Boss lethality leaderboard stratified by Character & Act
  2. Character-specific deck size, Strike/Defend/Curse bloat, and Attack/Skill/Power/Draw ratios
  3. STS2 Shop & Removal Economy audit (removal cost buckets <=100 / 101-174 / >=175 / >=200 vs relics/cards/potions)
  4. Combat resource waste on death (unused potions, unspent gold, fatal-turn HP gap)
  5. Event outcome telemetry (including schema reservation for Co-op shared-vote events)

Usage:
  python3 scripts/analyze_run_diagnostics.py --character Ironclad --ascension 10 --games 20
  python3 scripts/analyze_run_diagnostics.py --character Ironclad --ascension 10 --games 20 --use-search
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.baseline_agent import HeuristicNoSlAgent
from sts2_ai.combat_search import NeuralGuidedCombatSearch, choose_combat_card_select
from sts2_ai.env import Sts2HeadlessEnv
from sts2_ai.metadata import GameMetadata


def _deck_profile(deck: list[dict[str, Any]], meta: GameMetadata) -> dict[str, float]:
    n = max(1, len(deck))
    atk = skl = pwr = cur = basic = draw = 0
    for c in deck:
        cf = meta.get_card(str(c.get("id") or ""))
        if cf is None:
            continue
        if cf.card_type == "Attack":
            atk += 1
        elif cf.card_type == "Skill":
            skl += 1
        elif cf.card_type == "Power":
            pwr += 1
        elif cf.is_curse_or_status:
            cur += 1
        if cf.rarity == "Basic":
            basic += 1
        if cf.draw > 0:
            draw += 1
    return {
        "size": float(len(deck)),
        "atk_pct": atk / n * 100.0,
        "skl_pct": skl / n * 100.0,
        "pwr_cnt": float(pwr),
        "curse_cnt": float(cur),
        "basic_cnt": float(basic),
        "draw_cnt": float(draw),
    }


def _removal_bucket(cost: int) -> str:
    if cost <= 100:
        return "<=100G"
    if cost < 175:
        return "101-174G"
    if cost < 200:
        return "175-199G"
    return ">=200G"


def run_diagnostics(
    character: str,
    ascension: int,
    games: int,
    use_search: bool,
    seed_prefix: str,
) -> dict[str, Any]:
    meta = GameMetadata()
    agent = HeuristicNoSlAgent(meta)
    searcher = NeuralGuidedCombatSearch(meta, combat_model=None, beam_width=20, max_depth=6, ismc_samples=4)

    t0 = time.perf_counter()
    killer_by_act: dict[int, Counter[str]] = defaultdict(Counter)
    room_deaths: Counter[str] = Counter()
    event_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"visits": 0, "hp_delta_sum": 0, "gold_delta_sum": 0, "options": Counter(), "coop_shared_vote_candidate": False}
    )
    shop_econ = {
        "visits": 0,
        "cards_bought": 0,
        "relics_bought": 0,
        "potions_bought": 0,
        "removals_by_bucket": Counter(),
        "expensive_removals_skipped_175plus": 0,
    }

    run_records: list[dict[str, Any]] = []
    unused_pots_on_death: list[int] = []
    unspent_gold_on_death: list[int] = []
    deck_profiles_on_death: list[dict[str, float]] = []
    deck_profiles_act2plus: list[dict[str, float]] = []

    with Sts2HeadlessEnv(quiet=True, lang="en") as env:
        for i in range(games):
            seed = f"{seed_prefix}_{character.lower()}_a{ascension}_{i + 1:04d}"
            state = env.start_run(character, ascension, seed)
            steps = 0
            last_combat_enemies = "Unknown"
            last_room_type = "Monster"
            last_player: dict[str, Any] = {}
            pending_event_id: str | None = None
            pending_event_hp = 0
            pending_event_gold = 0
            shop_seen_floor = -1

            while state.get("decision") != "game_over" and steps < 1800:
                if state.get("type") == "error":
                    state = env.step("proceed")
                    steps += 1
                    continue

                p = state.get("player") or {}
                ctx = state.get("context") or {}
                act = int(ctx.get("act", state.get("act", 1)))
                fl = int(ctx.get("floor", state.get("floor", 0)))
                dec = state.get("decision")
                last_player = p

                # Close pending event delta measurement
                if pending_event_id is not None and dec != "event_choice":
                    ev_rec = event_stats[pending_event_id]
                    ev_rec["hp_delta_sum"] += int(p.get("hp", pending_event_hp)) - pending_event_hp
                    ev_rec["gold_delta_sum"] += int(p.get("gold", pending_event_gold)) - pending_event_gold
                    pending_event_id = None

                if dec == "combat_play":
                    last_room_type = str(ctx.get("room_type", "Monster"))
                    alive = [
                        str(e.get("name") or e.get("id") or "?")
                        for e in (state.get("enemies") or [])
                        if int(e.get("hp", 0)) > 0
                    ]
                    if alive:
                        last_combat_enemies = " + ".join(sorted(alive))
                    if use_search:
                        action, args = searcher.choose_action(state)
                    else:
                        action, args = agent.act(state)
                elif dec == "card_select" and use_search and str(ctx.get("room_type", "")) in ("Monster", "Elite", "Boss"):
                    action, args = choose_combat_card_select(state, meta)
                else:
                    if dec == "shop":
                        if fl != shop_seen_floor:
                            shop_seen_floor = fl
                            shop_econ["visits"] += 1
                            rc = state.get("card_removal_cost")
                            if rc is not None and int(rc) >= 175:
                                shop_econ["expensive_removals_skipped_175plus"] += 1
                    action, args = agent.act(state)

                    if dec == "shop":
                        if action == "buy_card":
                            shop_econ["cards_bought"] += 1
                        elif action == "buy_relic":
                            shop_econ["relics_bought"] += 1
                        elif action == "buy_potion":
                            shop_econ["potions_bought"] += 1
                        elif action == "remove_card":
                            rc = int(state.get("card_removal_cost") or 75)
                            shop_econ["removals_by_bucket"][_removal_bucket(rc)] += 1
                    elif dec == "event_choice":
                        ev_id = str(state.get("event_name") or state.get("event_id") or state.get("title") or "UNKNOWN_EVENT")
                        ev_rec = event_stats[ev_id]
                        ev_rec["visits"] += 1
                        if args and "option_index" in args:
                            ev_rec["options"][str(args["option_index"])] += 1
                        # Heuristic flag for events with multi-option choices relevant to Co-op shared voting
                        if len(state.get("options") or []) >= 2:
                            ev_rec["coop_shared_vote_candidate"] = True
                        pending_event_id = ev_id
                        pending_event_hp = int(p.get("hp", 0))
                        pending_event_gold = int(p.get("gold", 0))

                state = env.step(action, args)
                steps += 1

            victory = bool(state.get("victory", False))
            act = int(state.get("act", 1))
            fl = int(state.get("floor", 0))
            total_fl = (act - 1) * 17 + fl
            deck = list((last_player.get("deck") or []))
            prof = _deck_profile(deck, meta)
            if act >= 2:
                deck_profiles_act2plus.append(prof)

            if not victory:
                killer_by_act[act][f"[{last_room_type}] {last_combat_enemies}"] += 1
                room_deaths[last_room_type] += 1
                unused_pots_on_death.append(len(last_player.get("potions") or []))
                unspent_gold_on_death.append(int(last_player.get("gold", 0)))
                deck_profiles_on_death.append(prof)

            run_records.append({
                "seed": seed,
                "victory": victory,
                "act": act,
                "floor": fl,
                "total_floor": total_fl,
                "killer": None if victory else f"[{last_room_type}] {last_combat_enemies}",
                "deck_size": len(deck),
                "unused_potions": len(last_player.get("potions") or []),
                "gold_left": int(last_player.get("gold", 0)),
            })

    def _avg_prof(profs: list[dict[str, float]]) -> dict[str, float]:
        if not profs:
            return {}
        keys = profs[0].keys()
        return {k: round(sum(p[k] for p in profs) / len(profs), 2) for k in keys}

    wins = sum(1 for r in run_records if r["victory"])
    act2 = sum(1 for r in run_records if r["act"] >= 2)
    act3 = sum(1 for r in run_records if r["act"] >= 3)
    avg_fl = sum(r["total_floor"] for r in run_records) / max(1, len(run_records))
    max_fl = max((r["total_floor"] for r in run_records), default=0)

    return {
        "character": character,
        "ascension": ascension,
        "games": games,
        "combat_mode": "NeuralGuidedCombatSearch(ISMC)" if use_search else "HeuristicTurnPlanner",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": {
            "wins": wins,
            "win_rate_pct": round(wins / max(1, games) * 100.0, 2),
            "act2_pct": round(act2 / max(1, games) * 100.0, 1),
            "act3_pct": round(act3 / max(1, games) * 100.0, 1),
            "avg_floor": round(avg_fl, 2),
            "max_floor": max_fl,
        },
        "deaths_by_room_type": dict(room_deaths),
        "top_killers_by_act": {
            f"Act {a}": cnt.most_common(8) for a, cnt in sorted(killer_by_act.items())
        },
        "deck_profile_on_death": _avg_prof(deck_profiles_on_death),
        "deck_profile_act2plus": _avg_prof(deck_profiles_act2plus),
        "resource_waste_on_death": {
            "avg_unused_potions": round(sum(unused_pots_on_death) / max(1, len(unused_pots_on_death)), 2),
            "pct_died_holding_potion": round(
                sum(1 for x in unused_pots_on_death if x > 0) / max(1, len(unused_pots_on_death)) * 100.0, 1
            ),
            "avg_unspent_gold": round(sum(unspent_gold_on_death) / max(1, len(unspent_gold_on_death)), 1),
        },
        "shop_economy": {
            "visits": shop_econ["visits"],
            "cards_bought": shop_econ["cards_bought"],
            "relics_bought": shop_econ["relics_bought"],
            "potions_bought": shop_econ["potions_bought"],
            "removals_by_bucket": dict(shop_econ["removals_by_bucket"]),
            "expensive_removals_seen_175plus": shop_econ["expensive_removals_skipped_175plus"],
        },
        "top_events": [
            {
                "event_id": eid,
                "visits": st["visits"],
                "avg_hp_delta": round(st["hp_delta_sum"] / max(1, st["visits"]), 1),
                "avg_gold_delta": round(st["gold_delta_sum"] / max(1, st["visits"]), 1),
                "coop_shared_vote_candidate": st["coop_shared_vote_candidate"],
            }
            for eid, st in sorted(event_stats.items(), key=lambda kv: kv[1]["visits"], reverse=True)[:10]
        ],
    }


def render_markdown(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    lines = [
        f"# STS2 死亡归因与决策诊断报告 ({rep['character']} · A{rep['ascension']})",
        f"- 战斗引擎: `{rep['combat_mode']}` | 局数: `{rep['games']}` | 耗时: `{rep['elapsed_s']}s`",
        f"- 成绩: **Win {s['win_rate_pct']}%** | Act2 `{s['act2_pct']}%` | Act3 `{s['act3_pct']}%` | AvgFloor `{s['avg_floor']}` | MaxFloor `{s['max_floor']}`",
        "",
        "## 1. 分幕致死怪物/精英/Boss 排行",
    ]
    for act_lbl, items in rep["top_killers_by_act"].items():
        lines.append(f"### {act_lbl}")
        for name, cnt in items:
            lines.append(f"- `{name}`: **{cnt}** 次阵亡")
    lines.extend([
        "",
        "## 2. 角色卡组结构与膨胀度（阵亡时 vs 进入 Act 2+）",
        f"- 阵亡时均值: `{json.dumps(rep['deck_profile_on_death'], ensure_ascii=False)}`",
        f"- Act2+ 均值: `{json.dumps(rep['deck_profile_act2plus'], ensure_ascii=False)}`",
        "",
        "## 3. 阵亡时资源浪费",
        f"- 平均剩余药水: `{rep['resource_waste_on_death']['avg_unused_potions']}`（`{rep['resource_waste_on_death']['pct_died_holding_potion']}%` 阵亡局手里仍捏着药水）",
        f"- 平均未花金币: `{rep['resource_waste_on_death']['avg_unspent_gold']}G`",
        "",
        "## 4. 商店经济与删牌成本审计（STS2 高价删牌规律）",
        f"- `{json.dumps(rep['shop_economy'], ensure_ascii=False)}`",
        "",
        "## 5. 高频事件损益（含多人共同投票事件字段预留）",
    ])
    for ev in rep["top_events"]:
        lines.append(
            f"- `{ev['event_id']}` (遭遇 {ev['visits']} 次): 平均血量 `{ev['avg_hp_delta']:+.1f}`, 金币 `{ev['avg_gold_delta']:+.1f}`"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--use-search", action="store_true", help="Use NeuralGuidedCombatSearch (ISMC) + combat card_select")
    parser.add_argument("--seed-prefix", default="diag_nosl")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "logs")
    args = parser.parse_args()

    rep = run_diagnostics(args.character, args.ascension, args.games, args.use_search, args.seed_prefix)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.character.lower()}_a{args.ascension}_{'ismc' if args.use_search else 'base'}"
    json_p = args.out_dir / f"diagnostics_{tag}.json"
    md_p = args.out_dir / f"diagnostics_{tag}.md"
    json_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    md_p.write_text(render_markdown(rep), encoding="utf-8")

    print(render_markdown(rep))
    print(f"Saved JSON -> {json_p}\nSaved Markdown -> {md_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
