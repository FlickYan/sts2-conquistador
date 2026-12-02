#!/usr/bin/env python3
"""Parallel Held-Out Strict No-SL Benchmark for Ironclad A10.

Usage:
  python3 scripts/benchmark_a10.py --runs 40 --workers 4 --ascension 10
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.baseline_agent import HeuristicNoSlAgent
from sts2_ai.env import Sts2HeadlessEnv
from sts2_ai.metadata import GameMetadata
from sts2_ai.review_log import export_review_report


def _worker_run_batch(args: tuple[list[str], str, int, bool]) -> list[dict[str, Any]]:
    seeds, character, ascension, save_first_review = args
    meta = GameMetadata()
    agent = HeuristicNoSlAgent(meta)
    results: list[dict[str, Any]] = []

    with Sts2HeadlessEnv(quiet=True, lang="zh") as env:
        for idx, seed in enumerate(seeds):
            t0 = time.perf_counter()
            agent.reset_run_log()
            state = env.start_run(character=character, ascension=ascension, seed=seed)
            steps = 0
            errors = 0
            last_room = ""

            while state.get("decision") != "game_over" and steps < 2500:
                if state.get("type") == "error":
                    errors += 1
                    if errors >= 5:
                        break
                    state = env.step("proceed")
                    steps += 1
                    continue
                ctx = state.get("context") or {}
                if ctx.get("room_type"):
                    last_room = str(ctx.get("room_type"))
                action, action_args = agent.act(state)
                state = env.step(action, action_args)
                steps += 1

            elapsed = time.perf_counter() - t0
            ctx = state.get("context") or {}
            act = int(ctx.get("act", state.get("act", 1)))
            floor = int(ctx.get("floor", state.get("floor", 0)))
            victory = bool(state.get("victory", False))
            completed = state.get("decision") == "game_over"

            review_path = None
            if save_first_review and idx == 0:
                rp = export_review_report(
                    seed=seed,
                    character=character,
                    ascension=ascension,
                    victory=victory,
                    final_act=act,
                    final_floor=floor,
                    events=agent.review_events,
                    out_dir=REPO_ROOT / "logs/reviews",
                    include_dimensions=True,
                )
                review_path = str(rp)

            results.append({
                "seed": seed,
                "completed": completed,
                "victory": victory,
                "act": act,
                "floor": floor,
                "total_floor": (act - 1) * 17 + floor,
                "steps": steps,
                "errors": errors,
                "last_room": last_room,
                "elapsed_s": elapsed,
                "review_path": review_path,
            })
    return results


def longest_streak(victories: list[bool]) -> int:
    best = cur = 0
    for v in victories:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--character", type=str, default="Ironclad")
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument("--seed-prefix", type=str, default="a10_bench")
    args = parser.parse_args()

    all_seeds = [f"{args.seed_prefix}_{i + 1:04d}" for i in range(args.runs)]
    workers = max(1, min(args.workers, args.runs))
    chunks: list[list[str]] = [[] for _ in range(workers)]
    for i, s in enumerate(all_seeds):
        chunks[i % workers].append(s)

    print(
        f"Running {args.runs} strict No-SL {args.character} A{args.ascension} games "
        f"across {workers} parallel .NET workers..."
    )
    t0 = time.perf_counter()
    all_results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        tasks = [
            (chunks[w], args.character, args.ascension, w == 0)
            for w in range(workers)
        ]
        for batch in ex.map(_worker_run_batch, tasks):
            all_results.extend(batch)
    total_wall = time.perf_counter() - t0

    all_results.sort(key=lambda r: r["seed"])
    n = len(all_results)
    completed = sum(1 for r in all_results if r["completed"])
    wins = sum(1 for r in all_results if r["victory"])
    act2_plus = sum(1 for r in all_results if r["act"] >= 2)
    act3_plus = sum(1 for r in all_results if r["act"] >= 3)
    avg_total_floor = sum(r["total_floor"] for r in all_results) / max(1, n)
    max_floor = max((r["total_floor"] for r in all_results), default=0)
    total_steps = sum(r["steps"] for r in all_results)
    streak = longest_streak([r["victory"] for r in all_results])
    death_rooms = Counter(r["last_room"] for r in all_results if not r["victory"])
    sample_review = next((r["review_path"] for r in all_results if r.get("review_path")), None)

    summary = {
        "character": args.character,
        "ascension": args.ascension,
        "runs": n,
        "completed": completed,
        "wins": wins,
        "win_rate": wins / max(1, n),
        "longest_nosl_streak": streak,
        "reached_act2": act2_plus,
        "reached_act3": act3_plus,
        "avg_total_floor": round(avg_total_floor, 2),
        "max_total_floor": max_floor,
        "total_steps": total_steps,
        "wall_seconds": round(total_wall, 2),
        "runs_per_sec": round(n / max(total_wall, 1e-6), 2),
        "decisions_per_sec": round(total_steps / max(total_wall, 1e-6), 1),
        "death_room_counts": dict(death_rooms),
        "sample_review_report": sample_review,
    }

    out_path = REPO_ROOT / f"logs/benchmark_{args.character.lower()}_a{args.ascension}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "runs": all_results}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ STRICT NO-SL BENCHMARK SUMMARY ================")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Saved detailed results -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
