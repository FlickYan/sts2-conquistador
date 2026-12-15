"""Multi-Process GIL-Free Vectorized Sts2Headless Pool for Async Batched GPU Inference.

Breaks the Python GIL completely on 16-vCPU Modal containers:
  - Spawns `num_workers` (e.g., 8) independent Python processes, each running
    `envs_per_worker` (e.g., 4) persistent `.NET 9` Sts2Headless subprocesses
    (total 32 concurrent games with JSON parsing & v4 feature encoding spread
    across all CPU cores in parallel).
  - Asynchronous double-buffered IPC: main GPU process collects whichever workers
    have ready observations via `connection.wait`, runs ONE batched CUDA forward
    pass, and dispatches actions back immediately — zero straggler lockstep stalls.
  - Persistent `.NET` processes survive across iterations (zero cold-start per iter).
  - Compact NumPy packing (`int16`/`float16`) when NumPy is installed (Modal),
    with pure-Python fallback for local unit tests.
"""
from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import random
import re
import tempfile
import time
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

from .env import Sts2HeadlessEnv
from .metadata import GameMetadata
from .entity_obs import encode_v4_obs, maybe_auto_step_trivial_reward
from .vec_env import compute_gae, compute_macro_micro_gae
from .v7_gae import compute_decoupled_gae
from .entity_vocab import EntityVocab

OBS_TENSOR_KEYS = (
    "g_num", "g_v5", "char_id", "card_ids", "card_zones", "card_feats",
    "enemy_ids", "enemy_feats", "enemy_pw_ids", "enemy_pw_amts",
    "player_pw_ids", "player_pw_amts", "relic_ids", "relic_feats",
    "potion_ids", "potion_feats", "act_types", "act_ent_kinds",
    "act_ent_ids", "act_tgt_ids", "act_feats", "act_v5", "act_mask",
)

INT16_KEYS = {
    "char_id", "card_ids", "enemy_ids", "enemy_pw_ids", "player_pw_ids",
    "relic_ids", "potion_ids", "act_ent_ids", "act_tgt_ids", "a", "ep_asc",
}
INT32_KEYS = {"pair_gid", "ep_id"}
UINT8_KEYS = {"card_zones", "act_types", "act_ent_kinds"}
BOOL_KEYS = {"act_mask", "rem_tgt", "ep_win", "ep_diverse", "is_card_or_shop"}
FLOAT16_KEYS = {
    "g_num", "g_v5", "card_feats", "enemy_feats", "enemy_pw_amts", "player_pw_amts",
    "relic_feats", "potion_feats", "act_feats", "act_v5", "y_aux", "hp_post", "hp_mask",
}
FLOAT32_KEYS = {"logp", "v", "adv", "ret", "ep_ret"}


DIVERSE_ENGINE_CARDS: frozenset[str] = frozenset({
    "CARD.BARRICADE",
    "CARD.BODY_SLAM",
    "CARD.FEEL_NO_PAIN",
    "CARD.DARK_EMBRACE",
    "CARD.PYRE",
    "CARD.FLAME_BARRIER",
    "CARD.TRUE_GRIT",
    "CARD.JUGGERNAUT",
    "CARD.UNMOVABLE",
    "CARD.IMPERVIOUS",
    "CARD.CORRUPTION",
})


def _pack_obs_batch(obs_list: list[dict[str, Any]], explore_arch: list[int] | None = None) -> dict[str, Any]:
    """Pack a list of obs dicts into compact NumPy arrays (or lists if NumPy absent) for fast IPC.

    `explore_arch` (v9.07): optional per-row archetype-exploration goal id (0 = none) forwarded to the
    GPU behaviour policy; it is NOT a model input and never enters transitions.
    """
    if np is None:
        out_l = {k: [o[k] for o in obs_list] for k in OBS_TENSOR_KEYS}
        if explore_arch is not None:
            out_l["explore_arch"] = list(explore_arch)
        return out_l
    out: dict[str, Any] = {}
    if explore_arch is not None:
        out["explore_arch"] = np.asarray(explore_arch, dtype=np.int16)
    for k in OBS_TENSOR_KEYS:
        if k in INT16_KEYS:
            out[k] = np.asarray([o[k] for o in obs_list], dtype=np.int16)
        elif k in UINT8_KEYS:
            out[k] = np.asarray([o[k] for o in obs_list], dtype=np.uint8)
        elif k in BOOL_KEYS:
            out[k] = np.asarray([o[k] for o in obs_list], dtype=np.bool_)
        else:
            out[k] = np.asarray([o[k] for o in obs_list], dtype=np.float16)
    return out


def _pack_transitions(transitions: list[dict[str, Any]]) -> dict[str, Any]:
    if not transitions:
        return {}
    all_keys = list(OBS_TENSOR_KEYS) + ["a", "logp", "v", "adv", "ret", "y_aux", "hp_post", "hp_mask", "rem_tgt", "pair_gid", "ep_ret"]
    for extra_k in ("ep_id", "ep_win", "ep_asc", "ep_diverse", "is_card_or_shop"):
        if extra_k in transitions[0]:
            all_keys.append(extra_k)
    if np is None:
        return {k: [t[k] for t in transitions] for k in all_keys}
    out: dict[str, Any] = {}
    for k in all_keys:
        if k in INT16_KEYS:
            out[k] = np.asarray([t[k] for t in transitions], dtype=np.int16)
        elif k in INT32_KEYS:
            out[k] = np.asarray([t[k] for t in transitions], dtype=np.int32)
        elif k in UINT8_KEYS:
            out[k] = np.asarray([t[k] for t in transitions], dtype=np.uint8)
        elif k in BOOL_KEYS:
            out[k] = np.asarray([t[k] for t in transitions], dtype=np.bool_)
        elif k in FLOAT16_KEYS:
            out[k] = np.asarray([t[k] for t in transitions], dtype=np.float16)
        else:
            out[k] = np.asarray([t[k] for t in transitions], dtype=np.float32)
    return out


def compute_a10_step_shaping(
    state: dict[str, Any],
    dec_now: str,
    cmd: str,
    act_args: dict[str, Any] | None,
    ascension: int,
    meta: GameMetadata,
) -> float:
    """Brain v8.04 X-Ray-driven A10 shaping:
    (A) Stop wasting ~68% of potions on healthy normal hallway monsters (preserve for Elites & Bosses!).
    (B) Cure 31-card deck bloat & shop waste (reward removals/relics, discourage filler commons in Act 2/3).
    """
    ctx = state.get("context") or {}
    cur_act = int(ctx.get("act", state.get("act", 1)))
    cur_room = str(ctx.get("room_type") or "Monster")
    p = state.get("player") or {}
    hp = int(p.get("hp", 50))
    max_hp = max(1, int(p.get("max_hp", 80)))
    hp_frac = hp / float(max_hp)
    deck = p.get("deck") or state.get("deck") or []
    deck_len = len(deck) if isinstance(deck, list) else 0

    # Surgery A (v8.05 balanced): Steer potions FROM healthy hallway mobs TO Elites & Bosses
    # without making `buy_potion` negative-EV!
    if dec_now == "combat_play" and cmd == "use_potion":
        if cur_room in ("Boss", "Elite"):
            return 0.10
        if cur_room == "Monster" and hp_frac > 0.55:
            n_pots = len(p.get("potions") or [])
            max_pots = max(1, int(p.get("max_potions", 2 if ascension >= 10 else 3)))
            if n_pots >= max_pots:
                return -0.04 if cur_act <= 2 else -0.03
            return -0.12 if cur_act <= 2 else -0.08
        return 0.0

    if ascension < 10:
        return 0.0

    # Surgery B1 (v8.05 smooth): Shop Removal & Relic Priority + Anti-Bloat Card Filter
    if dec_now == "shop":
        if cmd == "remove_card":
            basics_or_curses = 0
            for c in deck:
                cid = str(c.get("id") or "").upper()
                cf = meta.get_card(cid)
                if ("STRIKE" in cid and ("IRONCLAD" in cid or (cf and cf.rarity == "Basic"))) or (
                    "DEFEND" in cid and ("IRONCLAD" in cid or (cf and cf.rarity == "Basic"))
                ) or (cf and cf.card_type in ("Curse", "Status")):
                    basics_or_curses += 1
            return 0.08 if basics_or_curses >= 6 else 0.03
        if cmd == "buy_relic":
            return 0.10
        if cmd == "buy_card" and deck_len >= 20 and act_args:
            cidx = int(act_args.get("card_index", -1))
            shop_cards = state.get("cards") or (state.get("shop") or {}).get("cards") or []
            chosen = next((c for i, c in enumerate(shop_cards) if int(c.get("index", i)) == cidx), None)
            if isinstance(chosen, dict):
                cf = meta.get_card(str(chosen.get("id") or ""))
                if cf and cf.card_type != "Power" and cf.rarity != "Rare" and cf.draw == 0:
                    return -0.04
        return 0.0

    # Surgery B2 (v8.05 smooth): Act 2/3 Card Reward Bloat Discipline (Powers, Rares, Draw 100% unpenalized!)
    if dec_now == "card_reward" and cmd == "select_card_reward" and cur_act >= 2 and deck_len >= 22 and act_args:
        cidx = int(act_args.get("card_index", -1))
        reward_cards = state.get("cards") or []
        chosen = next((c for i, c in enumerate(reward_cards) if int(c.get("index", i)) == cidx), None)
        if isinstance(chosen, dict):
            cf = meta.get_card(str(chosen.get("id") or ""))
            if cf and cf.card_type != "Power" and cf.rarity != "Rare" and cf.draw == 0:
                return -0.03
    return 0.0


def compute_v10_draft_shaping(
    state: dict[str, Any],
    dec_now: str,
    cmd: str,
    act_args: dict[str, Any] | None,
    meta: GameMetadata,
) -> float:
    """Brain v10.3 Low-Tier Attack Bloat & Redundant Duplicate Discipline (training-only).

    Allows 1-3 Act-1 frontload attacks freely for early survival, then discourages spamming
    redundant pure-damage filler attacks (Slice / Precise Cut / Backstab / etc. with no draw/block),
    3rd+ copies of non-Rare attacks, 2nd+ Infinite Blades, and late-game shop card bloat.
    """
    if cmd not in ("select_card_reward", "buy_card") or not act_args:
        return 0.0
    ctx = state.get("context") or {}
    cur_act = int(ctx.get("act", state.get("act", 1)))
    p = state.get("player") or {}
    deck = p.get("deck") or state.get("deck") or []
    deck_len = len(deck) if isinstance(deck, list) else 0

    cidx = int(act_args.get("card_index", -1))
    if cmd == "select_card_reward":
        pool_cards = state.get("cards") or []
    else:
        pool_cards = state.get("cards") or (state.get("shop") or {}).get("cards") or []
    chosen = next((c for i, c in enumerate(pool_cards) if int(c.get("index", i)) == cidx), None)
    if not isinstance(chosen, dict):
        return 0.0
    cid = str(chosen.get("id") or "")
    cf = meta.get_card(cid)
    if cf is None:
        return 0.0

    cid_up = cid.upper()
    copies = 0
    n_nonbasic_atk = 0
    for c in deck:
        if not isinstance(c, dict):
            continue
        dcid = str(c.get("id") or "")
        if dcid.upper() == cid_up:
            copies += 1
        dcf = meta.get_card(dcid)
        if dcf is not None and dcf.card_type == "Attack" and dcf.rarity != "Basic":
            n_nonbasic_atk += 1

    pen = 0.0
    # 1. Suppress excess low-tier pure-damage Attacks (non-Rare, no draw, no block) once Act 1 frontload is met
    if cf.card_type == "Attack" and cf.rarity != "Rare" and cf.draw == 0 and cf.block == 0:
        if cur_act >= 2 or n_nonbasic_atk >= 4:
            pen -= 0.10 if (n_nonbasic_atk >= 6 or deck_len >= 24) else 0.06
        if copies >= 2:
            pen -= 0.06

    # 2. Suppress redundant non-stacking card-gen Powers (e.g. 2nd Infinite Blades) and 3rd+ non-Rare Powers
    if cf.card_type == "Power" and cf.rarity != "Rare":
        if copies >= 1 and ("INFINITE_BLADES" in cid_up or copies >= 2):
            pen -= 0.08

    # 3. Late-game shop card bloat discipline (free up gold for relics, removals & Boss potions)
    if cmd == "buy_card" and cur_act >= 2 and deck_len >= 24 and cf.card_type != "Power" and cf.rarity != "Rare" and cf.draw == 0:
        pen -= 0.04

    return pen


class _WorkerSlot:
    __slots__ = (
        "env", "active", "seed", "ascension", "pair_gid", "restarted_fdr", "state",
        "steps", "errors", "ep_steps", "prev_total_fl", "prev_act", "prev_room_type",
        "in_combat_prev", "combat_seq", "a10_boss1_rewarded", "last_saved_floor", "latest_save_json", "save_ring", "tmp_save",
        "pending_obs", "repeat_key", "repeat_cnt", "act_map", "act_map_act", "cur_coord",
        "tel", "card_draft", "explore_arch",
    )

    def __init__(self, env: Sts2HeadlessEnv, worker_id: int, slot_id: int) -> None:
        self.env = env
        self.active = False
        self.seed = ""
        self.ascension = 0
        self.pair_gid = 0
        self.restarted_fdr = False
        self.state: dict[str, Any] = {}
        self.steps = 0
        self.errors = 0
        self.ep_steps: list[dict[str, Any]] = []
        self.prev_total_fl = 0
        self.prev_act = 0
        self.prev_room_type = "Monster"
        self.in_combat_prev = False
        self.combat_seq = 0
        self.a10_boss1_rewarded = False
        self.last_saved_floor = -1
        self.latest_save_json: str | None = None
        self.save_ring: list[str] = []
        self.tmp_save = Path(tempfile.gettempdir()) / f"sts2_mp_{os.getpid()}_w{worker_id}_s{slot_id}.json"
        self.pending_obs: dict[str, Any] | None = None
        self.repeat_key: tuple[int, str] = (-1, "")
        self.repeat_cnt = 0
        self.act_map: dict[str, Any] | None = None
        self.act_map_act: int = 0
        self.cur_coord: tuple[int, int] | None = None
        self.tel: dict[str, int] = {}
        self.card_draft: dict[str, list[int]] = {}
        self.explore_arch = 0


def select_stratified_fdr(new_fdr_scored: list[tuple[int, int, str]], max_total: int = 24) -> list[str]:
    """Select up to `max_total` deep-boss FDR failure saves, scaling cleanly across Pure A0, Mixed, and Pure A10."""
    a0_fdr = sorted([(fl, sv) for asc_i, fl, sv in new_fdr_scored if asc_i == 0], key=lambda x: x[0], reverse=True)
    a10_fdr = sorted([(fl, sv) for asc_i, fl, sv in new_fdr_scored if asc_i > 0], key=lambda x: x[0], reverse=True)
    if not a0_fdr:
        # Pure A10 mode: dedicate 100% of FDR slots to deep A10 failures (prefer fl>=20, fallback fl>=16, else deepest)
        a10_vdeep = [sv for fl, sv in a10_fdr if fl >= 20]
        a10_deep = [sv for fl, sv in a10_fdr if fl >= 16]
        if len(a10_vdeep) >= max(8, max_total // 3):
            return a10_vdeep[:max_total]
        if len(a10_deep) >= max(6, max_total // 4):
            return a10_deep[:max_total]
        return [sv for _, sv in a10_fdr[:max_total]]
    if not a10_fdr:
        # Pure A0 mode: dedicate 100% of FDR slots to deep A0 failures
        a0_deep = [sv for fl, sv in a0_fdr if fl >= 30]
        return (a0_deep if len(a0_deep) >= 8 else [sv for _, sv in a0_fdr])[:max_total]

    # Mixed A0 + A10: balanced quota with dynamic overflow so neither half wastes capacity
    a0_deep = [sv for fl, sv in a0_fdr if fl >= 30]
    a10_deep = [sv for fl, sv in a10_fdr if fl >= 18]
    a0_cand = a0_deep if len(a0_deep) >= 6 else [sv for _, sv in a0_fdr]
    a10_cand = a10_deep if len(a10_deep) >= 4 else [sv for _, sv in a10_fdr]
    q_a10 = min(len(a10_cand), max(10, max_total - len(a0_cand)))
    q_a0 = min(len(a0_cand), max_total - q_a10)
    return (a0_cand[:q_a0] + a10_cand[:q_a10])[:max_total]


def _worker_main(
    worker_id: int,
    envs_per_worker: int,
    meta_path_str: str,
    vocab_dict: dict[str, dict[str, int]],
    dll_path_str: str | None,
    allow_debug: bool,
    conn: Connection,
) -> None:
    """Persistent worker process owning `envs_per_worker` `.NET 9` subprocesses."""
    meta = GameMetadata(Path(meta_path_str))
    vocab = EntityVocab.from_dict(vocab_dict)
    io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=envs_per_worker)

    def _spawn(sid: int) -> _WorkerSlot:
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": allow_debug, "compact": True}
        if dll_path_str is not None:
            kw["dll_path"] = Path(dll_path_str)
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        return _WorkerSlot(env, worker_id, sid)

    slots = list(io_pool.map(_spawn, range(envs_per_worker)))
    exc_log_budget = [5]

    def _log_worker_exc(where: str, exc: Exception, sl: _WorkerSlot) -> None:
        if exc_log_budget[0] > 0:
            exc_log_budget[0] -= 1
            print(f"[WORKER w{worker_id} {where} seed={sl.seed} steps={sl.steps}] {type(exc).__name__}: {exc}", flush=True)

    def _respawn(sl: _WorkerSlot) -> None:
        try:
            sl.env.proc.kill()
            sl.env.proc.wait(timeout=2)
        except Exception:
            pass
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": allow_debug, "compact": True}
        if dll_path_str is not None:
            kw["dll_path"] = Path(dll_path_str)
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        sl.env = env
        sl.state = {"decision": "game_over", "victory": False, "act": 1, "floor": 0}
        sl.pending_obs = None
        sl.errors += 1

    def _advance(sl: _WorkerSlot) -> None:
        try:
            while sl.active and sl.state.get("decision") != "game_over" and sl.steps < 2200:
                if sl.state.get("type") == "error":
                    sl.errors += 1
                    if sl.errors >= 5:
                        sl.pending_obs = None
                        return
                    # If stuck in an event/shop/rest error, leave_room escapes cleanly instead of looping proceed
                    err_cmd = "leave_room" if (sl.repeat_key[1] in ("event_choice", "shop", "rest_site") or sl.errors >= 2) else "proceed"
                    sl.state = sl.env.step(err_cmd)
                    sl.steps += 1
                    continue

                ctx = sl.state.get("context") or {}
                cur_act = int(ctx.get("act", sl.state.get("act", 1)))
                cur_fl = int(ctx.get("floor", sl.state.get("floor", 0)))
                cur_total_fl = (cur_act - 1) * 17 + cur_fl
                cur_room = str(ctx.get("room_type", "Monster"))
                p = sl.state.get("player") or {}
                cur_hp = int(p.get("hp", 50))
                max_hp = max(1, int(p.get("max_hp", 80)))
                dec = str(sl.state.get("decision") or "other")

                # Anti-loop guard for repeatable STS2 events / shops / rest sites
                if dec in ("event_choice", "shop", "rest_site"):
                    rkey = (cur_total_fl, dec)
                    if rkey == sl.repeat_key:
                        sl.repeat_cnt += 1
                    else:
                        sl.repeat_key = rkey
                        sl.repeat_cnt = 1
                    if sl.repeat_cnt >= 10:
                        if dec == "event_choice":
                            opts = [o for o in (sl.state.get("options") or []) if not o.get("is_locked")]
                            if opts:
                                sl.state = sl.env.step("choose_option", {"option_index": int(opts[-1]["index"])})
                            else:
                                sl.state = sl.env.step("leave_room")
                        else:
                            sl.state = sl.env.step("leave_room")
                        sl.steps += 1
                        continue
                else:
                    sl.repeat_key = (-1, "")
                    sl.repeat_cnt = 0

                # Deep-floor FDR rolling 3-floor lookback (Act 1 Boss / Act 2 / Act 3):
                # Keeping the last 3 map_select saves lets FDR reload 2-3 floors BEFORE death (at a routing fork
                # or Pre-Boss campfire) instead of a hopeless 12-HP 1-floor-before-death dead-end!
                if allow_debug and dec == "map_select" and cur_total_fl >= 14 and cur_total_fl != sl.last_saved_floor:
                    sl.last_saved_floor = cur_total_fl
                    sv = sl.env.send({"cmd": "write_continue_save", "path": str(sl.tmp_save)})
                    if sv.get("success") and sl.tmp_save.exists():
                        try:
                            sv_txt = sl.tmp_save.read_text(encoding="utf-8")
                            sl.latest_save_json = sv_txt
                            sl.save_ring.append(sv_txt)
                            if len(sl.save_ring) > 3:
                                sl.save_ring.pop(0)
                        except Exception:
                            pass

                # v8.01 A10-Clean Boss-Breaker Rewards:
                # On A10, REMOVE the artificial +0.06 Elite bribe! Elites already grant real relics/gold/rares;
                # bribing Elites on A10 caused reckless Act 1/2 suicide into early Elites!
                floor_advanced = False
                was_act3 = sl.prev_act >= 3
                if sl.prev_act == 0:
                    sl.prev_act = cur_act
                    sl.prev_total_fl = cur_total_fl
                elif cur_total_fl > sl.prev_total_fl or cur_act > sl.prev_act:
                    floor_advanced = cur_total_fl > sl.prev_total_fl
                    if sl.ep_steps:
                        elite_bonus = 0.0 if sl.ascension >= 10 else (0.06 if sl.prev_room_type == "Elite" else 0.0)
                        r_prog = 0.035 + elite_bonus
                        if cur_act > sl.prev_act:
                            if mode == "v10_ladder":
                                r_prog += 0.80 if cur_act == 2 else 4.00
                            else:
                                r_prog += 0.80 if cur_act == 2 else 2.20
                        sl.ep_steps[-1]["r"] += r_prog
                sl.prev_total_fl = max(sl.prev_total_fl, cur_total_fl)
                sl.prev_act = max(sl.prev_act, cur_act)

                in_combat_now = (
                    (dec == "combat_play")
                    or (sl.in_combat_prev and dec == "card_select")
                    or bool(sl.state.get("in_combat") or sl.state.get("hand"))
                )
                # v8.01 A10 Double-Boss Bridge Reward (FIXED for direct Boss #1 -> Boss #2 transition,
                # strictly guarded by `was_act3 and cur_fl >= 14` so clearing Act-2 Boss -> Act-3 Floor 1 NEVER false-triggers!):
                boss1_just_cleared = (
                    sl.ascension >= 10
                    and was_act3
                    and cur_act >= 3
                    and cur_fl >= 14
                    and sl.prev_room_type == "Boss"
                    and not sl.a10_boss1_rewarded
                    and dec != "game_over"
                    and (floor_advanced or (sl.in_combat_prev and not in_combat_now))
                )
                if boss1_just_cleared:
                    sl.a10_boss1_rewarded = True
                    if sl.ep_steps:
                        sl.ep_steps[-1]["r"] += 3.00
                        sl.ep_steps[-1]["boss1_clear"] = True

                if in_combat_now:
                    if (not sl.in_combat_prev) or boss1_just_cleared:
                        sl.combat_seq += 1
                    sl.in_combat_prev = True
                    sl.prev_room_type = cur_room
                elif sl.in_combat_prev:
                    sl.in_combat_prev = False

                if sl.state.get("map") and (sl.act_map is None or cur_act != sl.act_map_act):
                    sl.act_map = sl.state.get("map")
                    sl.act_map_act = cur_act
                    cc = (sl.act_map or {}).get("current_coord")
                    if isinstance(cc, dict) and "col" in cc and "row" in cc:
                        sl.cur_coord = (int(cc["col"]), int(cc["row"]))
                    else:
                        sl.cur_coord = None
                elif sl.state.get("map"):
                    cc = (sl.state.get("map") or {}).get("current_coord")
                    if isinstance(cc, dict) and "col" in cc and "row" in cc:
                        sl.cur_coord = (int(cc["col"]), int(cc["row"]))
                elif cur_act != sl.act_map_act:
                    sl.act_map = None
                    sl.cur_coord = None

                auto = maybe_auto_step_trivial_reward(sl.state, meta)
                if auto is not None:
                    sl.state = sl.env.step(*auto)
                    sl.steps += 1
                    continue

                sl.pending_obs = encode_v4_obs(sl.state, meta, vocab, cached_map=sl.act_map, cur_coord=sl.cur_coord)
                return

            sl.pending_obs = None
        except Exception as exc:
            _log_worker_exc("_advance", exc, sl)
            _respawn(sl)

    _ASC_RE = re.compile(r'"ascension"\s*:\s*(\d+)')

    def _start_job(
        sl: _WorkerSlot,
        seed: str,
        asc: int,
        pair_gid: int,
        character: str,
        f_saves_by_asc: dict[int, list[str]],
        fdr_p: float,
        rng: random.Random,
        inject_card_id: str = "",
    ) -> None:
        sl.seed = seed
        sl.ascension = asc
        sl.pair_gid = pair_gid
        sl.steps = 0
        sl.errors = 0
        sl.ep_steps = []
        sl.prev_total_fl = 0
        sl.prev_act = 0
        sl.prev_room_type = "Monster"
        sl.in_combat_prev = False
        sl.combat_seq = 0
        sl.a10_boss1_rewarded = False
        sl.last_saved_floor = -1
        sl.latest_save_json = None
        sl.save_ring = []
        sl.restarted_fdr = False
        sl.pending_obs = None
        sl.repeat_key = (-1, "")
        sl.repeat_cnt = 0
        sl.act_map = None
        sl.act_map_act = 0
        sl.cur_coord = None
        sl.tel = {
            "shop_rem": 0, "shop_rel": 0, "shop_pot": 0, "shop_card": 0, "shop_leave": 0,
            "rest_smith": 0, "rest_heal": 0, "end_turns": 0, "wasted_et": 0, "last_gold": 0,
            "card_pick": 0, "card_skip": 0, "card_pick_a23": 0, "card_skip_a23": 0,
            "pot_mob": 0, "pot_eb": 0,
        }
        sl.card_draft = {}
        try:
            # Never hijack paired-seed jobs (pair_gid > 0) with FDR saves so both twins run the exact same seed!
            # Strictly match ascension so A0 & A10 deep-boss FDR pools never cross-contaminate!
            cand_saves = f_saves_by_asc.get(asc) or []
            if allow_debug and pair_gid == 0 and cand_saves and rng.random() < fdr_p:
                sv = rng.choice(cand_saves)
                sl.tmp_save.write_text(sv, encoding="utf-8")
                st = sl.env.send({"cmd": "load_save", "path": str(sl.tmp_save), "lang": "en"}, timeout_s=45.0)
                if st.get("type") == "error":
                    st = sl.env.start_run(character, asc, seed)
                else:
                    sl.restarted_fdr = True
            else:
                st = sl.env.start_run(character, asc, seed)
                # Training-ONLY Floor-1 Archetype Seed Card Injection (100% legal engine load_save; never in eval!)
                if allow_debug and inject_card_id and st.get("type") != "error":
                    try:
                        wr = sl.env.send({"cmd": "write_continue_save", "path": str(sl.tmp_save)}, timeout_s=15.0)
                        if wr.get("type") != "error" and sl.tmp_save.exists():
                            sv_d = json.loads(sl.tmp_save.read_text(encoding="utf-8"))
                            pls = sv_d.get("players")
                            if isinstance(pls, list) and pls:
                                deck_l = pls[0].get("deck")
                                if isinstance(deck_l, list):
                                    for inj_one in [x.strip() for x in str(inject_card_id).split(",") if x.strip()]:
                                        deck_l.append({"id": inj_one, "current_upgrade_level": 0, "floor_added_to_deck": 1})
                                    sl.tmp_save.write_text(json.dumps(sv_d, separators=(",", ":")), encoding="utf-8")
                                    st_inj = sl.env.send({"cmd": "load_save", "path": str(sl.tmp_save), "lang": "en"}, timeout_s=30.0)
                                    if st_inj.get("type") != "error":
                                        st = st_inj
                    except Exception:
                        pass
            sl.state = st
            sl.active = True
            _advance(sl)
        except Exception as exc:
            _log_worker_exc("_start_job", exc, sl)
            _respawn(sl)
            sl.active = True

    conn.send(("ready", worker_id))

    try:
        while True:
            msg = conn.recv()
            cmd_type = msg[0]
            if cmd_type == "shutdown":
                break
            if cmd_type != "run":
                continue

            _, jobs, record_transitions, mode, character, f_saves, fdr_prob, seed_rng = msg
            f_saves_by_asc: dict[int, list[str]] = {}
            for sv in (f_saves or []):
                m_asc = _ASC_RE.search(sv)
                sv_asc = int(m_asc.group(1)) if m_asc else 0
                f_saves_by_asc.setdefault(sv_asc, []).append(sv)
            rng = random.Random(seed_rng)
            job_iter = iter(jobs)
            summaries: list[dict[str, Any]] = []
            transitions: list[dict[str, Any]] = []
            new_fdr_scored: list[tuple[int, int, str]] = []
            ep_seq = [0]

            init_tasks = []
            for sl in slots:
                jb = next(job_iter, None)
                if jb is not None:
                    pgid = int(jb[2]) if len(jb) >= 3 else 0
                    inj = str(jb[3]) if len(jb) >= 4 else ""
                    arch_g = int(jb[4]) if len(jb) >= 5 else 0
                    init_tasks.append((sl, jb[0], int(jb[1]), pgid, rng.randint(0, 1 << 30), inj, arch_g))
                else:
                    sl.active = False

            def _init_one(t: Any) -> None:
                sl, sd, asc, pgid, rs, inj, arch_g = t
                sl.explore_arch = int(arch_g)
                _start_job(sl, sd, asc, pgid, character, f_saves_by_asc, fdr_prob, random.Random(rs), inject_card_id=inj)

            if init_tasks:
                list(io_pool.map(_init_one, init_tasks))

            while True:
                done_slots = [sl for sl in slots if sl.active and sl.pending_obs is None]
                refill_tasks = []
                for sl in done_slots:
                    ctx = sl.state.get("context") or {}
                    act = int(ctx.get("act", sl.state.get("act", 1)))
                    floor = int(ctx.get("floor", sl.state.get("floor", 0)))
                    victory = bool(sl.state.get("victory", False))
                    completed = sl.state.get("decision") == "game_over"
                    total_fl = (act - 1) * 17 + floor

                    ep_uid_summary = 0
                    if record_transitions and sl.ep_steps:
                        win_bonus = 16.0 if sl.ascension >= 10 else 14.0
                        sl.ep_steps[-1]["r"] += win_bonus if victory else -0.50
                        # v6.01 Zero-Shock Value Scale Preservation:
                        # Keep gamma=0.999 and hp_pot_coef=0.0 so warm-started v5 Critic stays 100% calibrated
                        # from Iter 1 (avoiding -0.35*hp value-shift shock!); combat HP precision is learned
                        # cleanly via the independent zero-shock `aux_hp_head` + macro_micro combat isolation!
                        gamma_v6 = 0.999
                        n_ep = len(sl.ep_steps)

                        # v6.0 Post-Combat HP auxiliary targets (for combat steps only)
                        next_hp_after: float | None = None
                        for ti in range(n_ep - 1, -1, -1):
                            cid_i = sl.ep_steps[ti]["cid"]
                            if cid_i < 0:
                                sl.ep_steps[ti]["hp_post"] = 0.0
                                sl.ep_steps[ti]["hp_mask"] = 0.0
                                next_hp_after = sl.ep_steps[ti]["hp_frac"]
                            else:
                                if ti + 1 == n_ep:
                                    # Episode ended inside this combat: 0.0 on death, last hp on victory
                                    next_hp_after = sl.ep_steps[ti]["hp_frac"] if victory else 0.0
                                elif sl.ep_steps[ti + 1]["cid"] != cid_i:
                                    next_hp_after = sl.ep_steps[ti + 1]["hp_frac"]
                                sl.ep_steps[ti]["hp_post"] = float(next_hp_after if next_hp_after is not None else 0.0)
                                sl.ep_steps[ti]["hp_mask"] = 1.0

                        y_aux = [
                            1.0 if victory else 0.0,
                            1.0 if (act >= 2 or victory) else 0.0,
                            1.0 if (act >= 3 or victory) else 0.0,
                            1.0 if victory else 0.0,
                            min(1.0, total_fl / 52.0),
                        ]
                        ep_ret_val = float(sum(t["r"] for t in sl.ep_steps))
                        ep_pgid = 0 if sl.restarted_fdr else int(sl.pair_gid)
                        if mode == "ppo_train":
                            advs, rets = compute_macro_micro_gae(
                                [t["r"] for t in sl.ep_steps],
                                [t["v"] for t in sl.ep_steps],
                                [t["cid"] for t in sl.ep_steps],
                                gamma=gamma_v6,
                                lam_micro=0.95,
                                lam_macro=0.92,
                            )
                            for t, adv, ret in zip(sl.ep_steps, advs, rets):
                                t["adv"] = adv
                                t["ret"] = ret
                                t["y_aux"] = y_aux
                                t["pair_gid"] = ep_pgid
                                t["ep_ret"] = ep_ret_val
                        elif mode in ("v7_ppo", "v9_macro_ladder", "v10_ladder"):
                            # Brain v7/v9 Decoupled Credit Assignment:
                            #   - Macro steps get clean 30-55 step high-gamma GAE (gamma=1.0, lam=0.96)
                            #   - Combat segments bootstrap at combat exit directly from V_macro(post_combat)!
                            in_c_list = [t["cid"] >= 0 for t in sl.ep_steps]
                            dones_list = [i == n_ep - 1 for i in range(n_ep)]
                            macro_r_list = [float(t["r"]) for t in sl.ep_steps]
                            combat_r_list = [
                                float(t["r"])
                                if (in_c_list[i] and (i == n_ep - 1 or float(t["r"]) < 0.0 or t.get("boss1_clear")))
                                else 0.0
                                for i, t in enumerate(sl.ep_steps)
                            ]
                            v_mac_list = [0.0 if in_c_list[i] else float(t["v"]) for i, t in enumerate(sl.ep_steps)]
                            w_cmb_list = [float(t["v"]) if in_c_list[i] else 0.0 for i, t in enumerate(sl.ep_steps)]
                            dec_res = compute_decoupled_gae(
                                in_combat=in_c_list,
                                macro_rewards=macro_r_list,
                                combat_rewards=combat_r_list,
                                dones=dones_list,
                                v_macro=v_mac_list,
                                w_combat=w_cmb_list,
                                gamma_macro=1.0,
                                lam_macro=0.96,
                                gamma_combat=0.996,
                                lam_combat=0.95,
                            )
                            if mode == "v9_macro_ladder":
                                p_end_d = sl.state.get("player") or {}
                                end_deck_list = p_end_d.get("deck") or sl.state.get("deck") or getattr(sl.env, "_cached_deck", None) or []
                                end_deck_ids = {str(c.get("id") or "") for c in end_deck_list}
                                is_div = bool(end_deck_ids & DIVERSE_ENGINE_CARDS)
                                ep_seq[0] += 1
                                ep_uid = (worker_id + 1) * 1000000 + ep_seq[0]
                                for t, adv, ret in zip(sl.ep_steps, dec_res.advantages, dec_res.returns):
                                    if t["cid"] >= 0:
                                        continue  # Macro-only mode: combat is frozen & deterministic!
                                    t["adv"] = adv
                                    t["ret"] = ret
                                    t["y_aux"] = y_aux
                                    t["pair_gid"] = ep_pgid
                                    t["ep_ret"] = ep_ret_val
                                    t["ep_id"] = ep_uid
                                    t["ep_win"] = bool(victory)
                                    t["ep_asc"] = int(sl.ascension)
                                    t["ep_diverse"] = is_div
                                    t["is_card_or_shop"] = bool(t["g_num"][30] > 0.5 or t["g_num"][33] > 0.5)
                                    transitions.append(t)
                            else:
                                ep_seq[0] += 1
                                ep_uid_c = (worker_id + 1) * 1000000 + ep_seq[0]
                                ep_uid_summary = ep_uid_c
                                for t, adv, ret in zip(sl.ep_steps, dec_res.advantages, dec_res.returns):
                                    t["adv"] = adv
                                    t["ret"] = ret
                                    t["y_aux"] = y_aux
                                    t["pair_gid"] = ep_pgid
                                    t["ep_ret"] = ep_ret_val
                                    if mode == "v10_ladder":
                                        t["ep_id"] = ep_uid_c
                                transitions.extend(sl.ep_steps)
                        else:
                            ret = 0.0
                            for t in reversed(sl.ep_steps):
                                ret = t["r"] + gamma_v6 * ret
                                t["ret"] = ret
                                t["adv"] = 0.0
                                t["y_aux"] = y_aux
                                t["pair_gid"] = 0
                                t["ep_ret"] = ep_ret_val
                            transitions.extend(sl.ep_steps)
                        if mode == "ppo_train":
                            transitions.extend(sl.ep_steps)

                    if not victory and sl.save_ring and total_fl >= 15:
                        # Boss death -> 2 floors back (before Pre-Boss campfire/prep);
                        # Elite/Hard-Mob death -> 2-3 floors back (at the map routing fork so AI can reroute!)
                        if sl.prev_room_type == "Boss" and len(sl.save_ring) >= 2:
                            chosen_sv = sl.save_ring[-2]
                        else:
                            chosen_sv = sl.save_ring[0]
                        new_fdr_scored.append((sl.ascension, total_fl, chosen_sv))

                    if not sl.restarted_fdr:
                        summaries.append({
                            "seed": sl.seed,
                            "ascension": sl.ascension,
                            "completed": completed,
                            "victory": victory,
                            "a10_boss1_clear": bool(sl.a10_boss1_rewarded or (sl.ascension >= 10 and victory)),
                            "act": act,
                            "floor": floor,
                            "total_floor": total_fl,
                            "steps": sl.steps,
                            "errors": sl.errors,
                            "tel": dict(sl.tel),
                            "card_draft": {k: list(v) for k, v in sl.card_draft.items()},
                            "explore_arch": int(sl.explore_arch),
                            "pair_gid": int(sl.pair_gid),
                            "ep_id": int(ep_uid_summary),
                        })

                    jb = next(job_iter, None)
                    if jb is not None:
                        pgid = int(jb[2]) if len(jb) >= 3 else 0
                        inj = str(jb[3]) if len(jb) >= 4 else ""
                        arch_g = int(jb[4]) if len(jb) >= 5 else 0
                        refill_tasks.append((sl, jb[0], int(jb[1]), pgid, rng.randint(0, 1 << 30), inj, arch_g))
                    else:
                        sl.active = False

                if refill_tasks:
                    list(io_pool.map(_init_one, refill_tasks))

                ready_slots = [sl for sl in slots if sl.active and sl.pending_obs is not None]
                if not ready_slots:
                    if not any(sl.active for sl in slots):
                        break
                    continue

                # Send compact observation batch to main GPU process & await actions
                obs_list = [sl.pending_obs for sl in ready_slots]  # type: ignore[misc]
                arch_rows = [int(sl.explore_arch) for sl in ready_slots] if mode == "v9_macro_ladder" else None
                conn.send(("obs", worker_id, _pack_obs_batch(obs_list, arch_rows), len(obs_list)))
                act_msg = conn.recv()
                _, aids, logps, vals = act_msg

                step_tasks = []
                for sl, obs, aid, logp, val in zip(ready_slots, obs_list, aids, logps, vals):
                    assert obs is not None
                    cmd, act_args = obs["act_payloads"][aid]
                    # Lightweight per-episode behavioral telemetry (zero overhead, catches collapse on Eval 1!)
                    p_now = sl.state.get("player") or {}
                    if "gold" in p_now:
                        sl.tel["last_gold"] = int(p_now.get("gold", 0))
                    dec_now = obs.get("decision")
                    if dec_now == "shop":
                        if cmd == "remove_card":
                            sl.tel["shop_rem"] += 1
                        elif cmd == "buy_relic":
                            sl.tel["shop_rel"] += 1
                        elif cmd == "buy_potion":
                            sl.tel["shop_pot"] += 1
                        elif cmd == "buy_card":
                            sl.tel["shop_card"] += 1
                        elif cmd == "leave_room":
                            sl.tel["shop_leave"] += 1
                    elif dec_now == "rest_site" and cmd == "choose_option" and act_args:
                        oid_map = {int(o["index"]): str(o.get("option_id") or "").upper() for o in (sl.state.get("options") or [])}
                        oid_c = oid_map.get(int(act_args.get("option_index", -1)), "")
                        if oid_c == "SMITH":
                            sl.tel["rest_smith"] += 1
                        elif oid_c == "HEAL":
                            sl.tel["rest_heal"] += 1
                    elif dec_now == "card_reward":
                        is_a23 = int((sl.state.get("context") or {}).get("act", sl.state.get("act", 1))) >= 2
                        reward_cards = sl.state.get("cards") or []
                        deck_ids = {str(c.get("id") or "") for c in (p_now.get("deck") or sl.state.get("deck") or [])}
                        picked_idx = int((act_args or {}).get("card_index", -1)) if cmd == "select_card_reward" else -1
                        for ci_r, rc in enumerate(reward_cards):
                            if not isinstance(rc, dict):
                                continue
                            rc_id = str(rc.get("id") or "")
                            if not rc_id:
                                continue
                            rc_idx = int(rc.get("index", ci_r))
                            is_rep = rc_id in deck_ids
                            slot_d = sl.card_draft.get(rc_id)
                            if slot_d is None:
                                slot_d = [0, 0, 0, 0]  # [first_off, first_pick, repeat_off, repeat_pick]
                                sl.card_draft[rc_id] = slot_d
                            if is_rep:
                                slot_d[2] += 1
                                if rc_idx == picked_idx:
                                    slot_d[3] += 1
                            else:
                                slot_d[0] += 1
                                if rc_idx == picked_idx:
                                    slot_d[1] += 1
                        if cmd == "skip_card_reward":
                            sl.tel["card_skip"] += 1
                            if is_a23:
                                sl.tel["card_skip_a23"] += 1
                        elif cmd == "select_card_reward":
                            sl.tel["card_pick"] += 1
                            if is_a23:
                                sl.tel["card_pick_a23"] += 1
                    elif dec_now == "combat_play" and cmd == "end_turn":
                        sl.tel["end_turns"] += 1
                        if obs["act_feats"][aid][1] > 0.5:
                            sl.tel["wasted_et"] += 1
                    elif dec_now == "combat_play" and cmd == "use_potion":
                        rm_now = str((sl.state.get("context") or {}).get("room_type") or "Monster")
                        if rm_now == "Monster":
                            sl.tel["pot_mob"] += 1
                        else:
                            sl.tel["pot_eb"] += 1
                    if record_transitions:
                        r_step = 0.0
                        # v4.10 Wasted-End-Turn Cure: tiny factual penalty when ending turn with
                        # playable card & energy in hand (unless holding Pael's Eye / Pael's Tears).
                        if cmd == "end_turn" and obs["act_feats"][aid][1] > 0.5:
                            p_rels = {str(r.get("id") or "").upper() for r in ((sl.state.get("player") or {}).get("relics") or [])}
                            if not any(("PAELS_EYE" in rid or "PAELS_TEARS" in rid) for rid in p_rels):
                                r_step = -0.015
                        # Brain v8.04 X-Ray-driven Hallway Potion-Burn + Shop/Bloat Discipline shaping
                        # Disabled in v9_macro_ladder so zero legacy rarity biases interfere with Twin-Seed + ΔV_macro!
                        # v10_ladder keeps hallway potion discipline + v10.3 low-tier attack & duplicate bloat discipline.
                        if mode == "v10_ladder":
                            r_step += compute_a10_step_shaping(
                                sl.state, str(dec_now or ""), cmd, act_args, 0, meta
                            )
                            r_step += compute_v10_draft_shaping(
                                sl.state, str(dec_now or ""), cmd, act_args, meta
                            )
                        elif mode != "v9_macro_ladder":
                            r_step += compute_a10_step_shaping(
                                sl.state, str(dec_now or ""), cmd, act_args, sl.ascension, meta
                            )
                        rec = {k: obs[k] for k in OBS_TENSOR_KEYS}
                        rec["a"] = aid
                        rec["logp"] = logp
                        rec["v"] = val
                        rec["r"] = r_step
                        rec["cid"] = sl.combat_seq if obs["g_num"][22] > 0.5 else -1
                        rec["hp_frac"] = float(min(1.0, max(0.0, obs["g_num"][0])))
                        rec["rem_tgt"] = obs["rem_tgt"]
                        sl.ep_steps.append(rec)
                    step_tasks.append((sl, cmd, act_args))

                def _step_one(t: Any) -> None:
                    sl, cmd, act_args = t
                    try:
                        if cmd == "select_map_node" and act_args and "col" in act_args and "row" in act_args:
                            sl.cur_coord = (int(act_args["col"]), int(act_args["row"]))
                        sl.state = sl.env.step(cmd, act_args)
                        sl.steps += 1
                        _advance(sl)
                    except Exception as exc:
                        _log_worker_exc("_step_one", exc, sl)
                        _respawn(sl)

                list(io_pool.map(_step_one, step_tasks))

            new_fdr = select_stratified_fdr(new_fdr_scored, max_total=24)
            conn.send(("done", worker_id, summaries, _pack_transitions(transitions), new_fdr))
    finally:
        for sl in slots:
            try:
                sl.env.close()
            except Exception:
                pass
            if sl.tmp_save.exists():
                try:
                    sl.tmp_save.unlink()
                except Exception:
                    pass
        io_pool.shutdown(wait=False)
        conn.close()


class MultiProcSts2Pool:
    """True multi-core GIL-free pool driving `num_workers x envs_per_worker` `.NET 9` envs."""

    def __init__(
        self,
        num_workers: int,
        envs_per_worker: int,
        meta: GameMetadata,
        vocab: EntityVocab,
        dll_path: Path | None = None,
        allow_debug: bool = False,
    ) -> None:
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.meta = meta
        self.vocab = vocab
        self.dll_path = dll_path
        self.allow_debug = allow_debug
        self._procs: list[mp.Process] = []
        self._conns: list[Connection] = []

    def __enter__(self) -> "MultiProcSts2Pool":
        ctx = mp.get_context("spawn")
        vocab_dict = self.vocab.to_dict()
        dll_str = str(self.dll_path) if self.dll_path is not None else None
        meta_str = str(self.meta.path)

        for wid in range(self.num_workers):
            parent_c, child_c = ctx.Pipe(duplex=True)
            p = ctx.Process(
                target=_worker_main,
                args=(wid, self.envs_per_worker, meta_str, vocab_dict, dll_str, self.allow_debug, child_c),
                daemon=True,
            )
            p.start()
            child_c.close()
            self._procs.append(p)
            self._conns.append(parent_c)

        for c in self._conns:
            tag, _ = c.recv()
            assert tag == "ready"
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for c in self._conns:
            try:
                c.send(("shutdown",))
                c.close()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
        self._procs.clear()
        self._conns.clear()

    def run_batch(
        self,
        jobs: list[tuple[Any, ...]],
        gpu_batch_fn: Callable[[dict[str, Any]], tuple[list[int], list[float], list[float]]],
        record_transitions: bool = True,
        mode: str = "ppo_train",
        character: str = "Ironclad",
        failure_saves: list[str] | None = None,
        fdr_prob: float = 0.0,
        seed_rng: int = 42,
    ) -> dict[str, Any]:
        """Async double-buffered rollout across all worker processes with unified GPU batching."""
        chunks: list[list[tuple[Any, ...]]] = [[] for _ in range(self.num_workers)]
        for i, jb in enumerate(jobs):
            chunks[i % self.num_workers].append(jb)

        active_conns: list[Connection] = []
        conn_to_wid: dict[Connection, int] = {}
        for wid, c in enumerate(self._conns):
            if chunks[wid]:
                c.send(("run", chunks[wid], record_transitions, mode, character, failure_saves or [], fdr_prob, seed_rng + wid * 131))
                active_conns.append(c)
                conn_to_wid[c] = wid

        all_summaries: list[dict[str, Any]] = []
        packed_parts: list[dict[str, Any]] = []
        all_fdr: list[str] = []
        t0 = time.perf_counter()
        last_log = t0

        while active_conns:
            # Wait for at least 1 worker, then coalesce up to 75% of active workers (<=5ms)
            # so GPU inference runs large saturated batches (B=48..96) instead of tiny B=16 launches!
            ready = list(wait(active_conns))
            target_ready = max(2, (len(active_conns) * 3 + 3) // 4)
            if len(ready) < target_ready:
                t_coal = time.perf_counter() + 0.005
                while len(ready) < target_ready:
                    rem_t = t_coal - time.perf_counter()
                    if rem_t <= 0.0:
                        break
                    extra = wait([c for c in active_conns if c not in ready], timeout=rem_t)
                    if not extra:
                        break
                    ready.extend(extra)

            pending_obs_conns: list[Connection] = []
            pending_obs_dicts: list[dict[str, Any]] = []
            pending_counts: list[int] = []

            for c in ready:
                msg = c.recv()
                tag = msg[0]
                if tag == "obs":
                    _, _wid, obs_packed, cnt = msg
                    pending_obs_conns.append(c)
                    pending_obs_dicts.append(obs_packed)
                    pending_counts.append(cnt)
                elif tag == "done":
                    _, _wid, sums, tr_packed, fdrs = msg
                    all_summaries.extend(sums)
                    if tr_packed:
                        packed_parts.append(tr_packed)
                    all_fdr.extend(fdrs)
                    active_conns.remove(c)

            if pending_obs_dicts:
                if len(pending_obs_dicts) == 1:
                    merged = pending_obs_dicts[0]
                else:
                    merge_keys = list(OBS_TENSOR_KEYS) + [
                        k for k in ("explore_arch",) if all(k in d for d in pending_obs_dicts)
                    ]
                    if np is not None:
                        merged = {k: np.concatenate([d[k] for d in pending_obs_dicts], axis=0) for k in merge_keys}
                    else:
                        merged = {k: [x for d in pending_obs_dicts for x in d[k]] for k in merge_keys}

                aids, logps, vals = gpu_batch_fn(merged)
                off = 0
                for c, cnt in zip(pending_obs_conns, pending_counts):
                    c.send(("act", aids[off : off + cnt], logps[off : off + cnt], vals[off : off + cnt]))
                    off += cnt

            now = time.perf_counter()
            if now - last_log >= 25.0:
                last_log = now
                print(
                    f"  [mp-progress] {len(all_summaries)}/{len(jobs)} finished workers={len(active_conns)}/{self.num_workers} "
                    f"elapsed={now - t0:.1f}s",
                    flush=True,
                )

        # Merge packed transitions across workers
        merged_tr: dict[str, Any] = {}
        if packed_parts:
            all_keys = list(packed_parts[0].keys())
            if np is not None:
                merged_tr = {k: np.concatenate([p[k] for p in packed_parts], axis=0) for k in all_keys}
                # v5.1 Seed-Paired GRPO Variance Reduction (training rollouts only; 0% SL leakage!):
                # For every paired seed (pair_gid > 0), blend standard GAE advantage with within-seed
                # episode return difference so unwinnable trash seeds have ~0 relative gradient while
                # winning macro plays (Smith / Remove / Scaling) on winnable seeds get crisp credit!
                if mode in ("ppo_train", "v7_ppo", "v9_macro_ladder", "v10_ladder") and "pair_gid" in merged_tr and "ep_ret" in merged_tr:
                    pgids = merged_tr["pair_gid"]
                    ep_rets = merged_tr["ep_ret"]
                    adv_arr = merged_tr["adv"].copy()
                    # Group contiguous episode segments by pair_gid (using exact ep_id when present for Best-of-K GRPO!)
                    gid_to_ep_rets: dict[int, list[float]] = {}
                    ep_ids_arr = merged_tr.get("ep_id")
                    n_tot = len(pgids)
                    i_seg = 0
                    while i_seg < n_tot:
                        g_val = int(pgids[i_seg])
                        r_val = float(ep_rets[i_seg])
                        e_val = int(ep_ids_arr[i_seg]) if ep_ids_arr is not None else -1
                        j_seg = i_seg + 1
                        if ep_ids_arr is not None:
                            while j_seg < n_tot and int(ep_ids_arr[j_seg]) == e_val:
                                j_seg += 1
                        else:
                            while j_seg < n_tot and int(pgids[j_seg]) == g_val and float(ep_rets[j_seg]) == r_val:
                                j_seg += 1
                        if g_val > 0:
                            gid_to_ep_rets.setdefault(g_val, []).append(r_val)
                        i_seg = j_seg
                    gid_stats: dict[int, tuple[float, float]] = {}
                    for g_val, r_list in gid_to_ep_rets.items():
                        if len(r_list) >= 2:
                            m_r = float(np.mean(r_list))
                            s_r = max(1.0, float(np.std(r_list)))
                            gid_stats[g_val] = (m_r, s_r)
                    if gid_stats:
                        adv_std = max(1e-6, float(np.std(adv_arr)))
                        tw_w = 0.45 if mode == "v9_macro_ladder" else (0.35 if mode == "v10_ladder" else 0.20)
                        is_macro_step = merged_tr["g_num"][:, 22] < 0.5
                        for g_val, (m_r, s_r) in gid_stats.items():
                            mask = (pgids == g_val) & is_macro_step
                            if np.any(mask):
                                rel = np.clip((ep_rets[mask] - m_r) / s_r, -2.5, 2.5) * adv_std
                                adv_arr[mask] = (1.0 - tw_w) * adv_arr[mask] + tw_w * rel
                        merged_tr["adv"] = adv_arr.astype(np.float32)
            else:
                merged_tr = {k: [x for p in packed_parts for x in p[k]] for k in all_keys}

        return {
            "summaries": all_summaries,
            "packed_transitions": merged_tr,
            "new_failure_saves": all_fdr,
        }
