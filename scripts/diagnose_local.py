#!/usr/bin/env python3
"""Fast Multi-Process Local X-Ray Diagnostic for any v4 Checkpoint (Apple M5 / Linux / Kaggle — $0).

Runs parallel Strict No-SL evaluation suites (default: 60 A0 + 30 A10) and reports:
  - Win rate, Act2%, Act3%, AvgFloor, MaxFloor, Completed%, Uncompleted reasons & top errors
  - Rest-site actions (SMITH vs HEAL + avg HP% on each)
  - Shop actions (buy_relic / buy_card / buy_potion / remove_card / leave_room)
  - Card reward skip vs pick, deck composition (size / Powers / Draw / Basics / Upgraded / Enchanted)
  - Combat actions, wasted end-turns, potion discipline, unspent gold, top killers by Act.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.env import Sts2HeadlessEnv  # noqa: E402
from sts2_ai.metadata import GameMetadata  # noqa: E402
from sts2_ai.entity_model import Sts2UnifiedEntityAgent, collate_v4_obs, load_v4_state_dict_compat  # noqa: E402
from sts2_ai.entity_obs import encode_v4_obs, maybe_auto_step_trivial_reward  # noqa: E402
from sts2_ai.entity_vocab import EntityVocab  # noqa: E402


def _worker_eval(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    ckpt_path, meta_path, dll_path, character, asc, seeds = args
    import torch

    torch.set_num_threads(1)
    meta = GameMetadata(Path(meta_path))
    device = torch.device("cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = payload["config"]
    vocab = EntityVocab.from_dict(payload["vocab"])
    model = Sts2UnifiedEntityAgent(
        vocab_sizes=cfg["vocab_sizes"],
        d_model=int(cfg.get("d_model", 192)),
        n_heads=int(cfg.get("n_heads", 6)),
        n_layers=int(cfg.get("n_layers", 4)),
        ff_dim=int(cfg.get("ff_dim", 512)),
    ).to(device)
    load_v4_state_dict_compat(model, payload["state_dict"])
    model.eval()

    results: list[dict[str, Any]] = []
    with Sts2HeadlessEnv(dll_path=Path(dll_path) if dll_path else None, quiet=True, lang="en", allow_debug=False) as env:
        for seed in seeds:
            st = env.start_run(character, asc, seed)
            steps = 0
            errs = 0
            last_err = ""
            last_cmd = ""
            last_enemies = "Unknown"
            last_room = "Monster"
            last_p: dict[str, Any] = {}
            repeat_key = (-1, "")
            repeat_cnt = 0
            act_map = None
            act_map_act = 0
            cur_coord = None

            combat_acts: Counter[str] = Counter()
            wasted_end_turns = 0
            total_end_turns = 0
            card_rw_acts: Counter[str] = Counter()
            rest_acts: Counter[str] = Counter()
            rest_hp_heal: list[float] = []
            rest_hp_smith: list[float] = []
            shop_acts: Counter[str] = Counter()
            map_acts: Counter[str] = Counter()
            err_msgs: Counter[str] = Counter()

            while st.get("decision") != "game_over" and steps < 2200 and errs < 5:
                if st.get("type") == "error":
                    errs += 1
                    last_err = str(st.get("message") or st.get("error") or str(st)[:140])
                    err_msgs[f"{last_cmd} -> {last_err[:80]}"] += 1
                    if errs >= 5:
                        break
                    err_cmd = "leave_room" if (last_cmd.startswith(("event_choice:", "shop:", "rest_site:")) or errs >= 2) else "proceed"
                    st = env.step(err_cmd)
                    steps += 1
                    continue

                ctx = st.get("context") or {}
                cur_act = int(ctx.get("act", st.get("act", 1)))
                cur_fl = int(ctx.get("floor", st.get("floor", 0)))
                cur_tot = (cur_act - 1) * 17 + cur_fl
                dec = str(st.get("decision") or "other")
                p = st.get("player") or {}
                last_p = p

                if dec in ("event_choice", "shop", "rest_site"):
                    rk = (cur_tot, dec)
                    repeat_cnt = repeat_cnt + 1 if rk == repeat_key else 1
                    repeat_key = rk
                    if repeat_cnt >= 10:
                        if dec == "event_choice":
                            opts = [o for o in (st.get("options") or []) if not o.get("is_locked")]
                            st = env.step("choose_option", {"option_index": int(opts[-1]["index"])}) if opts else env.step("leave_room")
                        else:
                            st = env.step("leave_room")
                        steps += 1
                        continue
                else:
                    repeat_cnt = 0

                if st.get("map") and (act_map is None or cur_act != act_map_act):
                    act_map = st.get("map")
                    act_map_act = cur_act
                    cc = (act_map or {}).get("current_coord")
                    cur_coord = (int(cc["col"]), int(cc["row"])) if isinstance(cc, dict) and "col" in cc and "row" in cc else None
                elif st.get("map"):
                    cc = (st.get("map") or {}).get("current_coord")
                    if isinstance(cc, dict) and "col" in cc and "row" in cc:
                        cur_coord = (int(cc["col"]), int(cc["row"]))
                elif cur_act != act_map_act:
                    act_map = None
                    cur_coord = None

                auto = maybe_auto_step_trivial_reward(st, meta)
                if auto is not None:
                    last_cmd = f"auto:{auto[0]}"
                    st = env.step(*auto)
                    steps += 1
                    continue

                obs = encode_v4_obs(st, meta, vocab, cached_map=act_map, cur_coord=cur_coord)
                with torch.no_grad():
                    batch = collate_v4_obs([obs], device)
                    logits, _, _ = model(batch)
                    aid = int(logits[0].argmax().item())
                cmd, args_d = obs["act_payloads"][aid]
                if cmd == "select_map_node" and args_d and "col" in args_d and "row" in args_d:
                    cur_coord = (int(args_d["col"]), int(args_d["row"]))
                last_cmd = f"{dec}:{cmd}"

                if dec == "combat_play":
                    last_room = str(ctx.get("room_type", "Monster"))
                    alive = [str(e.get("name") or e.get("id") or "?") for e in (st.get("enemies") or []) if int(e.get("hp", 0)) > 0]
                    if alive:
                        last_enemies = " + ".join(sorted(alive))
                    combat_acts[cmd] += 1
                    if cmd == "end_turn":
                        total_end_turns += 1
                        if int(st.get("energy", 0)) > 0 and any(pl[0] == "play_card" for pl in obs["act_payloads"]):
                            wasted_end_turns += 1
                elif dec == "card_reward":
                    card_rw_acts[cmd] += 1
                elif dec == "rest_site":
                    hp_r = float(p.get("hp", 50)) / max(1.0, float(p.get("max_hp", 80)))
                    if cmd == "choose_option":
                        opts = st.get("options") or []
                        chosen_opt = next((o for o in opts if args_d and int(o["index"]) == int(args_d.get("option_index", -1))), None)
                        oid = str((chosen_opt or {}).get("option_id", cmd)).upper()
                    else:
                        oid = cmd.upper()
                    rest_acts[oid] += 1
                    if oid == "HEAL":
                        rest_hp_heal.append(hp_r)
                    elif oid == "SMITH":
                        rest_hp_smith.append(hp_r)
                elif dec == "shop":
                    shop_acts[cmd] += 1
                elif dec == "map_select":
                    if cmd == "select_map_node":
                        chs = st.get("choices") or []
                        ch = next((c for c in chs if args_d and int(c["col"]) == args_d.get("col") and int(c["row"]) == args_d.get("row")), None)
                        map_acts[str((ch or {}).get("type", "?"))] += 1
                    else:
                        map_acts[cmd] += 1

                st = env.step(cmd, args_d)
                steps += 1

            ctx = st.get("context") or {}
            act = int(ctx.get("act", st.get("act", 1)))
            fl = int(ctx.get("floor", st.get("floor", 0)))
            tot_fl = (act - 1) * 17 + fl
            vic = bool(st.get("victory", False))
            comp = st.get("decision") == "game_over"

            deck = last_p.get("deck") or []
            pwrs = sum(1 for c in deck if (meta.get_card(str(c.get("id") or "")) and meta.get_card(str(c.get("id") or "")).card_type == "Power"))  # type: ignore
            drws = sum(1 for c in deck if (meta.get_card(str(c.get("id") or "")) and meta.get_card(str(c.get("id") or "")).draw > 0))  # type: ignore
            basc = sum(1 for c in deck if (meta.get_card(str(c.get("id") or "")) and meta.get_card(str(c.get("id") or "")).rarity == "Basic"))  # type: ignore
            upgr = sum(1 for c in deck if c.get("upgraded"))
            ench = sum(1 for c in deck if c.get("enchantment"))
            dp = {"size": float(len(deck)), "pwr": float(pwrs), "draw": float(drws), "basic": float(basc), "upgraded": float(upgr), "enchanted": float(ench)}

            results.append({
                "seed": seed,
                "act": act,
                "floor": fl,
                "total_floor": tot_fl,
                "victory": vic,
                "completed": comp,
                "steps": steps,
                "errors": errs,
                "decision": str(st.get("decision") or st.get("type") or "?"),
                "last_cmd": last_cmd,
                "last_room": last_room,
                "last_enemies": last_enemies,
                "last_err": last_err[:120],
                "combat_acts": dict(combat_acts),
                "wasted_end_turns": wasted_end_turns,
                "total_end_turns": total_end_turns,
                "card_rw_acts": dict(card_rw_acts),
                "rest_acts": dict(rest_acts),
                "rest_hp_heal": rest_hp_heal,
                "rest_hp_smith": rest_hp_smith,
                "shop_acts": dict(shop_acts),
                "map_acts": dict(map_acts),
                "err_msgs": dict(err_msgs),
                "unused_pots": len(last_p.get("potions") or []),
                "unspent_gold": int(last_p.get("gold", 0)),
                "deck": dp,
            })
    return results


def _aggregate(asc: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    killers: dict[int, Counter[str]] = defaultdict(Counter)
    room_deaths: Counter[str] = Counter()
    combat_acts: Counter[str] = Counter()
    card_rw_acts: Counter[str] = Counter()
    rest_acts: Counter[str] = Counter()
    shop_acts: Counter[str] = Counter()
    map_acts: Counter[str] = Counter()
    err_msgs: Counter[str] = Counter()
    rest_hp_heal: list[float] = []
    rest_hp_smith: list[float] = []
    unused_pots: list[int] = []
    unspent_gold: list[int] = []
    deck_death: list[dict[str, float]] = []
    deck_win: list[dict[str, float]] = []
    deck_act2: list[dict[str, float]] = []
    win_details: list[dict[str, Any]] = []
    uncompleted: list[dict[str, Any]] = []
    wasted_et = total_et = 0

    for r in rows:
        combat_acts.update(r["combat_acts"])
        card_rw_acts.update(r["card_rw_acts"])
        rest_acts.update(r["rest_acts"])
        shop_acts.update(r["shop_acts"])
        map_acts.update(r["map_acts"])
        err_msgs.update(r["err_msgs"])
        rest_hp_heal.extend(r["rest_hp_heal"])
        rest_hp_smith.extend(r["rest_hp_smith"])
        wasted_et += r["wasted_end_turns"]
        total_et += r["total_end_turns"]
        if r["act"] >= 2:
            deck_act2.append(r["deck"])
        if not r["completed"]:
            uncompleted.append({k: r[k] for k in ("seed", "act", "floor", "total_floor", "steps", "errors", "decision", "last_cmd", "last_room", "last_enemies", "last_err")})
        if r["victory"]:
            deck_win.append(r["deck"])
            win_details.append({
                "seed": r["seed"],
                "steps": r["steps"],
                "boss": r["last_enemies"],
                "rest_acts": r["rest_acts"],
                "shop_acts": r["shop_acts"],
                "deck": r["deck"],
            })
        else:
            killers[r["act"]][f"[{r['last_room']}] {r['last_enemies']}"] += 1
            room_deaths[r["last_room"]] += 1
            unused_pots.append(r["unused_pots"])
            unspent_gold.append(r["unspent_gold"])
            deck_death.append(r["deck"])

    def _avg(lst: list[dict[str, float]]) -> dict[str, float]:
        if not lst:
            return {}
        return {k: round(sum(x[k] for x in lst) / len(lst), 2) for k in lst[0]}

    return {
        "ascension": asc,
        "games": len(rows),
        "completed": sum(1 for r in rows if r["completed"]),
        "uncompleted": len(uncompleted),
        "wins": sum(1 for r in rows if r["victory"]),
        "win_rate_pct": round(sum(1 for r in rows if r["victory"]) / n * 100, 2),
        "act2_pct": round(sum(1 for r in rows if r["act"] >= 2) / n * 100, 1),
        "act3_pct": round(sum(1 for r in rows if r["act"] >= 3) / n * 100, 1),
        "avg_floor": round(sum(r["total_floor"] for r in rows) / n, 2),
        "max_floor": max((r["total_floor"] for r in rows), default=0),
        "uncompleted_sample": uncompleted[:10],
        "top_errors": err_msgs.most_common(10),
        "deaths_by_room": dict(room_deaths),
        "top_killers_by_act": {f"Act {a}": c.most_common(6) for a, c in sorted(killers.items())},
        "combat_actions": dict(combat_acts),
        "wasted_end_turn_pct": round(wasted_et / max(1, total_et) * 100, 1),
        "card_reward_actions": dict(card_rw_acts),
        "rest_actions": dict(rest_acts),
        "avg_hp_pct_on_heal": round(sum(rest_hp_heal) / max(1, len(rest_hp_heal)) * 100, 1),
        "avg_hp_pct_on_smith": round(sum(rest_hp_smith) / max(1, len(rest_hp_smith)) * 100, 1),
        "shop_actions": dict(shop_acts),
        "map_node_choices": dict(map_acts),
        "pct_died_holding_potion": round(sum(1 for x in unused_pots if x > 0) / max(1, len(unused_pots)) * 100, 1),
        "avg_unused_potions_on_death": round(sum(unused_pots) / max(1, len(unused_pots)), 2),
        "avg_unspent_gold_on_death": round(sum(unspent_gold) / max(1, len(unspent_gold)), 1),
        "deck_on_win": _avg(deck_win),
        "win_details": win_details[:10],
        "deck_on_death": _avg(deck_death),
        "deck_act2plus": _avg(deck_act2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast Multi-Process Local v4 X-Ray Diagnostic")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--a0-games", type=int, default=60)
    ap.add_argument("--a10-games", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--meta-path", default=str(REPO_ROOT / "data/meta/latest.json"))
    ap.add_argument("--dll-path", default=str(REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"))
    args = ap.parse_args()

    if not os.environ.get("STS2_LIB"):
        os.environ["STS2_LIB"] = str(REPO_ROOT / "gamebin/patched")

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")

    def run_suite(asc: int, n_games: int) -> dict[str, Any]:
        seeds = [f"diag_v41_a{asc}_{i + 1:04d}" for i in range(n_games)]
        chunks = [seeds[i :: args.workers] for i in range(args.workers)]
        tasks = [(args.ckpt, args.meta_path, args.dll_path, args.character, asc, ch) for ch in chunks if ch]
        with ctx.Pool(processes=len(tasks)) as pool:
            parts = pool.map(_worker_eval, tasks)
        flat = [r for p in parts for r in p]
        return _aggregate(asc, flat)

    rep = {
        "ckpt": args.ckpt,
        "a0": run_suite(0, args.a0_games),
        "a10": run_suite(10, args.a10_games),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = Path(args.out or (REPO_ROOT / f"logs/diagnostics_{Path(args.ckpt).stem}.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved local X-ray diagnostic -> {out_p} in {rep['elapsed_s']}s]", flush=True)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
