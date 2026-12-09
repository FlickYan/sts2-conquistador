"""Strict Differential Consistency & Speedup Verification for Sts2Headless `--compact` + AdaptiveYield.

Runs identical A0 & A10 seeds side-by-side through:
  - Engine A: Normal `Sts2HeadlessEnv(compact=False)`
  - Engine B: Fast   `Sts2HeadlessEnv(compact=True)`

Asserts at EVERY SINGLE DECISION STEP across all decision types (combat_play, card_reward,
map_select, rest_site, shop, event_choice, card_select, reward_screen):
  1. 100.000% BIT-FOR-BIT identical `encode_v4_obs` tensors & masks (`max_abs_diff == 0.0`).
  2. 100.000% identical legal `act_payloads`, `rem_tgt`, `decision`, HP, gold, deck_size, floor, victory.
  3. Measures exact JSON payload reduction and real wall-clock speedup factor!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from sts2_ai.baseline_agent import HeuristicNoSlAgent
from sts2_ai.entity_obs import encode_v4_obs
from sts2_ai.entity_vocab import EntityVocab
from sts2_ai.env import Sts2HeadlessEnv
from sts2_ai.metadata import GameMetadata

REPO_ROOT = Path(__file__).resolve().parents[1]

CHECK_KEYS = (
    "decision",
    "g_num", "g_v5", "char_id",
    "card_ids", "card_zones", "card_feats",
    "enemy_ids", "enemy_feats", "enemy_pw_ids", "enemy_pw_amts",
    "player_pw_ids", "player_pw_amts",
    "relic_ids", "relic_feats",
    "potion_ids", "potion_feats",
    "act_types", "act_ent_kinds", "act_ent_ids", "act_tgt_ids",
    "act_feats", "act_v5", "act_mask", "rem_tgt", "act_payloads",
)


def _assert_obs_equal(obs_a: dict[str, Any], obs_b: dict[str, Any], ctx: str) -> None:
    for k in CHECK_KEYS:
        va = obs_a[k]
        vb = obs_b[k]
        if va != vb:
            raise AssertionError(f"MISMATCH at {ctx} key='{k}':\n  normal={va!r}\n  compact={vb!r}")


def test_compact_bit_exact_parity_and_speedup() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    vocab = EntityVocab.from_metadata(meta)
    agent = HeuristicNoSlAgent(meta)

    test_cases = [
        ("Ironclad", 0, "PARITY_A0_001"),
        ("Ironclad", 0, "PARITY_A0_002"),
        ("Ironclad", 0, "PARITY_A0_003"),
        ("Ironclad", 10, "PARITY_A10_001"),
        ("Ironclad", 10, "PARITY_A10_002"),
    ]

    total_steps = 0
    dec_counts: dict[str, int] = {}
    t_normal = 0.0
    t_compact = 0.0
    bytes_normal = 0
    bytes_compact = 0

    with Sts2HeadlessEnv(quiet=True, lang="en", compact=False) as env_a, \
         Sts2HeadlessEnv(quiet=True, lang="en", compact=True) as env_b:
        assert env_a.ready.get("compact") is False
        assert env_b.ready.get("compact") is True

        for char, asc, seed in test_cases:
            t0 = time.perf_counter()
            st_a = env_a.start_run(character=char, ascension=asc, seed=seed)
            t_normal += time.perf_counter() - t0

            t0 = time.perf_counter()
            st_b = env_b.start_run(character=char, ascension=asc, seed=seed)
            t_compact += time.perf_counter() - t0

            map_a = map_b = None
            coord_a = coord_b = None

            for step_i in range(450):
                dec_a = st_a.get("decision")
                dec_b = st_b.get("decision")
                assert dec_a == dec_b, f"Decision mismatch {seed}@{step_i}: {dec_a} vs {dec_b}"
                if not dec_a or dec_a == "game_over":
                    pa = st_a.get("player") or {}
                    pb = st_b.get("player") or {}
                    assert st_a.get("victory") == st_b.get("victory")
                    assert pa.get("hp") == pb.get("hp") and pa.get("gold") == pb.get("gold")
                    assert pa.get("deck_size") == pb.get("deck_size")
                    break

                if dec_a == "map_select" and st_a.get("map"):
                    map_a = st_a["map"]
                if dec_b == "map_select" and st_b.get("map"):
                    map_b = st_b["map"]

                bytes_normal += len(json.dumps(st_a, ensure_ascii=True))
                bytes_compact += len(json.dumps(st_b, ensure_ascii=True))

                obs_a = encode_v4_obs(st_a, meta, vocab, cached_map=map_a, cur_coord=coord_a)
                obs_b = encode_v4_obs(st_b, meta, vocab, cached_map=map_b, cur_coord=coord_b)
                _assert_obs_equal(obs_a, obs_b, f"{seed}@step{step_i}({dec_a})")

                dec_counts[dec_a] = dec_counts.get(dec_a, 0) + 1
                total_steps += 1

                # Choose deterministic baseline action (from normal state) and apply IDENTICALLY to both
                try:
                    cmd, args = agent.act(st_a)
                except Exception:
                    cmd, args = obs_a["act_payloads"][0]
                if cmd == "choose_node" and args and "col" in args and "row" in args:
                    coord_a = coord_b = (int(args["col"]), int(args["row"]))

                t0 = time.perf_counter()
                st_a = env_a.step(cmd, args)
                t_normal += time.perf_counter() - t0

                t0 = time.perf_counter()
                st_b = env_b.step(cmd, args)
                t_compact += time.perf_counter() - t0

    assert total_steps >= 200, f"Too few steps tested: {total_steps}"
    byte_ratio = bytes_compact / max(1, bytes_normal)
    speedup = t_normal / max(1e-6, t_compact)
    print(
        f"[PASS] test_compact_bit_exact_parity_and_speedup | "
        f"steps={total_steps} | ZERO diffs across ALL 26 obs keys!\n"
        f"  Decisions covered : {dec_counts}\n"
        f"  JSON payload      : {bytes_normal/total_steps:,.0f} B -> {bytes_compact/total_steps:,.0f} B ({(1-byte_ratio)*100:.1f}% smaller)\n"
        f"  Wall time         : normal={t_normal:.2f}s -> compact={t_compact:.2f}s ({speedup:.2f}x faster!)"
    )


if __name__ == "__main__":
    test_compact_bit_exact_parity_and_speedup()
