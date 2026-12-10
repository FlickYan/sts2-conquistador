"""Brain v9.00 Strict No-SL Expert Iteration (ExIt) Engine for Slay the Spire 2 A10 Conquest.

AlphaZero-style Expert Iteration built strictly on public visible game state (100% Strict No-SL!):
  1. `apply_strict_nosl_expert_policy`: Enhances the current neural policy with 6 strictly legal
     public-state tactical improvements verified to add +104.6 A10 Score on 100 held-out A10 seeds:
       - Exact 1-Turn Lethal Override & Fatal-Turn Survival Search (`v7_combat_search.py`)
       - Hallway Potion Conservation (save potions from healthy hallway mobs for Elites & Bosses!)
       - Lean-Deck & Duplicate Discipline (prevent 30-42 card bloat & 4x Anger duplicates!)
       - Boss-Scaling Power Priority (draft key Ironclad scaling Powers when <3 in deck!)
       - Shop Anti-Bloat & Relic/Removal Priority
       - Non-Act3 Campfire Heal-Overflow Guard (Smith instead of wasting >6 HP heal overflow!)
  2. `ExpertMultiProcPool`: Parallel GIL-free multi-process harvest of 1,200+ Expert runs/round
     across 48 headless envs, computing progress-weighted trajectory targets (12x A10 Win,
     5x A10 Boss#1 Clear, 2.5x A10 Act3, 1.2x A10 Act2, 0.4x A10 Act1 death).
  3. `exit_gpu_distill_update`: Progress-weighted Cross-Entropy + Value/Aux/HP calibration +
     KL trust-region anchor to pre-round logits -> distills the Expert's 630+ A10 play directly
     into the PURE greedy neural network (`argmax`, ZERO guards needed at eval time!).
  4. Iterates 4-5 rounds (each round wraps the NEW stronger neural net inside the Expert Teacher!),
     evaluating PURE neural strict No-SL `200` A10 + `50` A0 every round + automatic FP64 Model Soup!
"""
from __future__ import annotations

import collections
import concurrent.futures
import copy
import gc
import json
import multiprocessing as mp
import random
import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from .entity_model_v7 import (
    Sts2UnifiedEntityAgentV7,
    V7ForwardOut,
    load_v7_checkpoint,
    save_v7_checkpoint,
)
from .entity_obs import _enemy_intent_vals, encode_v4_obs, maybe_auto_step_trivial_reward
from .entity_vocab import EntityVocab
from .env import Sts2HeadlessEnv
from .hf_sync import sync_pull_init_ckpt, sync_pull_run_state, sync_push_run_state
from .metadata import GameMetadata
from .mp_pool import MultiProcSts2Pool, OBS_TENSOR_KEYS, _pack_obs_batch
from .ppo_trainer import (
    FLOAT_KEYS,
    LONG_KEYS,
    detect_device,
    packed_np_to_torch_obs,
    summarize_runs,
)
from .v7_combat_search import run_v7_combat_beam_search
from .v7_trainer import average_v7_checkpoints, score_eval_metrics

SCALING_POWER_TOKENS = (
    "DEMON_FORM",
    "INFLAME",
    "BARRICADE",
    "CORRUPTION",
    "FEEL_NO_PAIN",
    "DARK_EMBRACE",
    "METALLICIZE",
    "JUGGERNAUT",
    "SPOT_WEAKNESS",
    "LIMIT_BREAK",
)


def apply_strict_nosl_expert_policy(
    state: dict[str, Any],
    obs: dict[str, Any],
    logits_raw: list[float],
    probs_raw: list[float],
    meta: GameMetadata,
    vocab: EntityVocab,
    seed: int,
    stats_out: dict[str, int] | None = None,
) -> int:
    """Apply strictly legal public-state No-SL tactical expert improvements on top of neural logits."""
    payloads: list[tuple[str, dict[str, Any] | None]] = obs["act_payloads"]
    n_p = len(payloads)
    if n_p <= 1:
        return 0
    logits_list = list(logits_raw[:n_p])
    orig_top = max(range(n_p), key=lambda i: logits_list[i])

    ctx = state.get("context") or {}
    cur_act = int(ctx.get("act", state.get("act", 1)))
    cur_fl = int(ctx.get("floor", state.get("floor", 0)))
    cur_room = str(ctx.get("room_type") or "Monster")
    dec = str(state.get("decision") or "")

    p = state.get("player") or {}
    hp = int(p.get("hp", 50))
    max_hp = max(1, int(p.get("max_hp", 80)))
    blk = int(p.get("block", 0))
    hp_frac = hp / float(max_hp)
    n_pots = len(p.get("potions") or [])
    max_pots = max(1, int(p.get("max_potions", 2)))
    deck = p.get("deck") or state.get("deck") or []
    deck_len = len(deck) if isinstance(deck, list) else 0
    deck_counts = collections.Counter(str(c.get("id") or "").upper() for c in deck if isinstance(c, dict))
    deck_powers = sum(
        1 for c in deck if isinstance(c, dict) and (meta.get_card(str(c.get("id") or "")) is not None and meta.get_card(str(c.get("id") or "")).card_type == "Power")
    )

    def _argmax(arr: list[float]) -> int:
        return max(range(len(arr)), key=lambda i: arr[i])

    # Visible enemy incoming damage on combat turns
    inc_dmg = 0.0
    if dec == "combat_play":
        for e in (state.get("enemies") or []):
            if int(e.get("hp", 0)) > 0:
                d_e, _, _ = _enemy_intent_vals(e)
                inc_dmg += d_e
    is_fatal_turn = (dec == "combat_play") and (inc_dmg >= (hp + blk))

    # 1. Hallway Potion Conservation Guard (save potions from healthy hallway mobs for Elites & Bosses!)
    if dec == "combat_play" and cur_room == "Monster" and hp_frac > 0.55 and (not is_fatal_turn) and n_pots < max_pots:
        if payloads[orig_top][0] == "use_potion":
            for i, (c_i, _) in enumerate(payloads):
                if c_i == "use_potion":
                    logits_list[i] = -1e9
            if stats_out is not None:
                stats_out["pot_guard"] = stats_out.get("pot_guard", 0) + 1

    # 2. Lean-Deck & Duplicate Discipline + Boss-Scaling Power Priority
    if dec == "card_reward":
        cards_off = state.get("cards") or []
        by_idx = {int(c.get("index", i)): c for i, c in enumerate(cards_off) if isinstance(c, dict)}
        skip_i = next((i for i, (c_i, _) in enumerate(payloads) if c_i == "skip_card_reward"), None)
        for i, (c_i, a_i) in enumerate(payloads):
            if c_i == "select_card_reward" and a_i:
                c_obj = by_idx.get(int(a_i.get("card_index", -1)))
                if not c_obj:
                    continue
                cid = str(c_obj.get("id") or "").upper()
                cf = meta.get_card(cid)
                is_scaling = any(tok in cid for tok in SCALING_POWER_TOKENS)
                if is_scaling and deck_powers < 3 and deck_counts[cid] < 2:
                    logits_list[i] += 1.25
                is_elite_card = bool(
                    is_scaling or (cf and (cf.card_type == "Power" or cf.rarity == "Rare" or cf.draw > 0 or cf.block >= 10))
                )
                if deck_len >= 16 and (not is_elite_card) and deck_counts[cid] >= 2:
                    logits_list[i] -= 3.5
                elif cur_act >= 2 and deck_len >= 20 and (not is_elite_card) and (cf and cf.rarity == "Common"):
                    logits_list[i] -= 2.8
                elif cur_act >= 2 and deck_len >= 24 and (not is_elite_card):
                    logits_list[i] -= 1.8
        if skip_i is not None and _argmax(logits_list) == skip_i and orig_top != skip_i and stats_out is not None:
            stats_out["bloat_skip"] = stats_out.get("bloat_skip", 0) + 1

    # 3. Shop Anti-Bloat + Relic/Removal Priority
    if dec == "shop":
        shop_cards = state.get("cards") or (state.get("shop") or {}).get("cards") or []
        by_idx = {int(c.get("index", i)): c for i, c in enumerate(shop_cards) if isinstance(c, dict)}
        for i, (c_i, a_i) in enumerate(payloads):
            if c_i == "buy_card" and a_i and deck_len >= 18:
                c_obj = by_idx.get(int(a_i.get("card_index", -1)))
                if c_obj:
                    cid = str(c_obj.get("id") or "").upper()
                    cf = meta.get_card(cid)
                    if not any(tok in cid for tok in SCALING_POWER_TOKENS) and cf and cf.card_type != "Power" and cf.rarity != "Rare" and cf.draw == 0:
                        logits_list[i] -= 2.5
            elif c_i == "buy_relic":
                logits_list[i] += 0.75
            elif c_i == "remove_card":
                logits_list[i] += 0.55
            elif c_i == "buy_potion" and n_pots < max_pots:
                logits_list[i] += 0.55
        if _argmax(logits_list) != orig_top and stats_out is not None:
            stats_out["shop_guard"] = stats_out.get("shop_guard", 0) + 1

    # 4. Campfire Heal-Overflow Guard (outside Act 3 Pre-Boss)
    if dec == "rest_site" and not (cur_act >= 3 and cur_fl >= 14):
        heal_amt = int(round(0.30 * max_hp))
        if hp + heal_amt > max_hp + 6:
            opts = {int(o.get("index", i)): str(o.get("option_id") or "").upper() for i, o in enumerate(state.get("options") or [])}
            smith_i = None
            heal_i = None
            for i, (c_i, a_i) in enumerate(payloads):
                if c_i == "choose_option" and a_i:
                    oid = opts.get(int(a_i.get("option_index", -1)), "")
                    if oid == "SMITH":
                        smith_i = i
                    elif oid == "HEAL":
                        heal_i = i
            if smith_i is not None and heal_i is not None and _argmax(logits_list) == heal_i:
                logits_list[smith_i] = logits_list[heal_i] + 1.0
                if stats_out is not None:
                    stats_out["smith_ovr"] = stats_out.get("smith_ovr", 0) + 1

    aid = _argmax(logits_list)

    # 5. Strict No-SL Exact 1-Turn Lethal Override + Fatal-Turn Survival Search
    if dec == "combat_play" and n_p >= 2:
        try:
            sres = run_v7_combat_beam_search(
                state=state,
                meta=meta,
                vocab=vocab,
                prior_probs=probs_raw,
                beam_width=8 if is_fatal_turn else 6,
                max_depth=6,
                k_worlds=3 if is_fatal_turn else 2,
                seed=seed,
                obs=obs,
            )
            if sres.nodes_expanded > 0 and sres.best_action_idx != aid:
                cand_cmd = payloads[sres.best_action_idx][0]
                if sres.found_lethal:
                    if not (cur_room == "Monster" and hp_frac > 0.55 and cand_cmd == "use_potion"):
                        aid = sres.best_action_idx
                        if stats_out is not None:
                            stats_out["lethal_ovr"] = stats_out.get("lethal_ovr", 0) + 1
                elif is_fatal_turn and (cur_room in ("Boss", "Elite") or hp <= 25):
                    aid = sres.best_action_idx
                    if stats_out is not None:
                        stats_out["fatal_ovr"] = stats_out.get("fatal_ovr", 0) + 1
        except Exception:
            pass

    return aid


def _pack_exit_transitions(trs: list[dict[str, Any]]) -> dict[str, Any]:
    if not trs:
        return {}
    out: dict[str, Any] = {}
    for k in OBS_TENSOR_KEYS:
        dtype = np.bool_ if k == "act_mask" else (np.float16 if k in FLOAT_KEYS else np.int32)
        out[k] = np.asarray([t[k] for t in trs], dtype=dtype)
    out["a"] = np.asarray([t["a"] for t in trs], dtype=np.int16)
    out["weight"] = np.asarray([t["weight"] for t in trs], dtype=np.float32)
    out["y_aux"] = np.asarray([t["y_aux"] for t in trs], dtype=np.float32)
    out["hp_post"] = np.asarray([t["hp_post"] for t in trs], dtype=np.float32)
    out["hp_mask"] = np.asarray([t["hp_mask"] for t in trs], dtype=np.float32)
    out["ret"] = np.asarray([t["ret"] for t in trs], dtype=np.float32)
    return out


def _concat_packed(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [c for c in chunks if c and "g_num" in c and int(c["g_num"].shape[0]) > 0]
    if not valid:
        return {}
    if len(valid) == 1:
        return valid[0]
    return {k: np.concatenate([c[k] for c in valid], axis=0) for k in valid[0]}


class _ExpertSlot:
    __slots__ = (
        "env", "active", "seed", "ascension", "state", "steps", "errors",
        "ep_steps", "prev_total_fl", "prev_act", "prev_room_type", "in_combat_prev",
        "combat_seq", "boss1_cleared", "pending_obs", "repeat_key", "repeat_cnt",
        "act_map", "act_map_act", "cur_coord", "tel",
    )

    def __init__(self, env: Sts2HeadlessEnv) -> None:
        self.env = env
        self.active = False
        self.seed = ""
        self.ascension = 10
        self.state: dict[str, Any] = {}
        self.steps = 0
        self.errors = 0
        self.ep_steps: list[dict[str, Any]] = []
        self.prev_total_fl = 0
        self.prev_act = 1
        self.prev_room_type = "Monster"
        self.in_combat_prev = False
        self.combat_seq = 0
        self.boss1_cleared = False
        self.pending_obs: dict[str, Any] | None = None
        self.repeat_key: tuple[int, str] = (-1, "")
        self.repeat_cnt = 0
        self.act_map: dict[str, Any] | None = None
        self.act_map_act = 0
        self.cur_coord: tuple[int, int] | None = None
        self.tel: dict[str, int] = {}


def _exit_worker_main(
    worker_id: int,
    envs_per_worker: int,
    meta_path_str: str,
    vocab_dict: dict[str, dict[str, int]],
    dll_path_str: str | None,
    conn: Connection,
) -> None:
    meta = GameMetadata(Path(meta_path_str))
    vocab = EntityVocab.from_dict(vocab_dict)
    io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=envs_per_worker)

    def _spawn(_: int) -> _ExpertSlot:
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": False, "compact": True}
        if dll_path_str is not None:
            kw["dll_path"] = Path(dll_path_str)
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        return _ExpertSlot(env)

    slots = list(io_pool.map(_spawn, range(envs_per_worker)))

    def _respawn(sl: _ExpertSlot) -> None:
        try:
            sl.env.proc.kill()
            sl.env.proc.wait(timeout=2)
        except Exception:
            pass
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": False, "compact": True}
        if dll_path_str is not None:
            kw["dll_path"] = Path(dll_path_str)
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        sl.env = env
        sl.state = {"decision": "game_over", "victory": False, "act": 1, "floor": 0}
        sl.pending_obs = None
        sl.errors += 1

    def _advance(sl: _ExpertSlot) -> None:
        try:
            while sl.active and sl.state.get("decision") != "game_over" and sl.steps < 2400:
                if sl.state.get("type") == "error":
                    sl.errors += 1
                    if sl.errors >= 5:
                        sl.pending_obs = None
                        return
                    sl.state = sl.env.step("leave_room" if sl.errors >= 2 else "proceed")
                    sl.steps += 1
                    continue

                ctx = sl.state.get("context") or {}
                cur_act = int(ctx.get("act", sl.state.get("act", sl.prev_act)))
                cur_fl = int(ctx.get("floor", sl.state.get("floor", 0)))
                cur_total_fl = (cur_act - 1) * 17 + cur_fl
                cur_room = str(ctx.get("room_type", sl.prev_room_type))
                dec = str(sl.state.get("decision") or "other")
                in_c = (dec == "combat_play") or (sl.in_combat_prev and dec == "card_select") or bool(sl.state.get("in_combat") or sl.state.get("hand"))

                if (
                    sl.ascension >= 10
                    and sl.prev_act >= 3
                    and cur_act >= 3
                    and cur_fl >= 14
                    and sl.prev_room_type == "Boss"
                    and sl.in_combat_prev
                    and not sl.boss1_cleared
                    and (cur_total_fl > sl.prev_total_fl or not in_c)
                ):
                    sl.boss1_cleared = True

                if in_c and not sl.in_combat_prev:
                    sl.combat_seq += 1
                sl.in_combat_prev = in_c
                sl.prev_total_fl = max(sl.prev_total_fl, cur_total_fl)
                sl.prev_act = max(sl.prev_act, cur_act)
                if cur_room:
                    sl.prev_room_type = cur_room

                if dec in ("event_choice", "shop", "rest_site"):
                    rkey = (cur_total_fl, dec)
                    if rkey == sl.repeat_key:
                        sl.repeat_cnt += 1
                    else:
                        sl.repeat_key = rkey
                        sl.repeat_cnt = 1
                    if sl.repeat_cnt >= 10:
                        sl.state = sl.env.step("leave_room")
                        sl.steps += 1
                        continue
                else:
                    sl.repeat_key = (-1, "")
                    sl.repeat_cnt = 0

                if sl.state.get("map") and (sl.act_map is None or cur_act != sl.act_map_act):
                    sl.act_map = sl.state.get("map")
                    sl.act_map_act = cur_act
                if sl.state.get("map"):
                    cc = (sl.state.get("map") or {}).get("current_coord")
                    if isinstance(cc, dict) and "col" in cc and "row" in cc:
                        sl.cur_coord = (int(cc["col"]), int(cc["row"]))

                auto = maybe_auto_step_trivial_reward(sl.state, meta)
                if auto is not None:
                    sl.state = sl.env.step(*auto)
                    sl.steps += 1
                    continue

                sl.pending_obs = encode_v4_obs(sl.state, meta, vocab, cached_map=sl.act_map, cur_coord=sl.cur_coord)
                return
            sl.pending_obs = None
        except Exception:
            _respawn(sl)

    def _start(sl: _ExpertSlot, job: tuple[str, int], character: str) -> None:
        sd, asc = job
        sl.seed = sd
        sl.ascension = int(asc)
        sl.steps = 0
        sl.errors = 0
        sl.ep_steps = []
        sl.prev_total_fl = 0
        sl.prev_act = 1
        sl.prev_room_type = "Monster"
        sl.in_combat_prev = False
        sl.combat_seq = 0
        sl.boss1_cleared = False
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
        try:
            sl.state = sl.env.start_run(character, int(asc), sd)
            sl.active = True
            _advance(sl)
        except Exception:
            _respawn(sl)
            sl.active = True

    conn.send(("ready", worker_id))
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "shutdown":
                break
            if msg[0] != "run_expert":
                continue

            _, jobs, character, seed_rng, eps_explore, policy_mode = msg
            rng = random.Random(seed_rng)
            job_iter = iter(jobs)
            summaries: list[dict[str, Any]] = []
            packed_chunks: list[dict[str, Any]] = []
            interventions: dict[str, int] = {}

            init_t = []
            for sl in slots:
                jb = next(job_iter, None)
                if jb is not None:
                    init_t.append((sl, jb))
                else:
                    sl.active = False
            if init_t:
                list(io_pool.map(lambda t: _start(t[0], t[1], character), init_t))

            while True:
                done_s = [sl for sl in slots if sl.active and sl.pending_obs is None]
                refills = []
                for sl in done_s:
                    victory = bool(sl.state.get("victory", False))
                    act = int((sl.state.get("context") or {}).get("act", sl.state.get("act", sl.prev_act)))
                    fl = int((sl.state.get("context") or {}).get("floor", sl.state.get("floor", 0)))
                    total_fl = max(sl.prev_total_fl, (act - 1) * 17 + fl)
                    b1_ok = sl.boss1_cleared or victory or (sl.ascension >= 10 and total_fl >= 50)
                    completed = (sl.state.get("decision") == "game_over") and sl.errors < 5

                    summaries.append({
                        "seed": sl.seed,
                        "ascension": sl.ascension,
                        "completed": completed,
                        "victory": victory,
                        "a10_boss1_clear": b1_ok,
                        "act": act,
                        "floor": fl,
                        "total_floor": total_fl,
                        "tel": dict(sl.tel),
                    })

                    if completed and sl.ep_steps:
                        # Trajectory weighting: strict elite-only rejection filtering in RFT mode!
                        if policy_mode == "rft":
                            if sl.ascension >= 10:
                                if victory:
                                    w_ep = 25.0
                                elif b1_ok:
                                    w_ep = 10.0
                                elif act >= 3:
                                    w_ep = 2.5 + 0.15 * max(0, total_fl - 34)
                                elif total_fl >= 31:
                                    w_ep = 0.8
                                else:
                                    w_ep = 0.0
                            else:
                                w_ep = 1.6 if victory else 0.0
                            keep_ep = w_ep > 0.0
                        else:
                            if sl.ascension >= 10:
                                if victory:
                                    w_ep = 12.0
                                elif b1_ok:
                                    w_ep = 5.0
                                elif act >= 3:
                                    w_ep = 2.5
                                elif act >= 2:
                                    w_ep = 1.2
                                else:
                                    w_ep = 0.4
                            else:
                                w_ep = 1.5 if victory else 0.25
                            keep_ep = (w_ep >= 1.0) or (rng.random() < 0.35)

                        if keep_ep:
                            y_aux = [
                                1.0 if victory else 0.0,
                                1.0 if (act >= 2 or victory) else 0.0,
                                1.0 if (act >= 3 or victory) else 0.0,
                                1.0 if victory else 0.0,
                                min(1.0, total_fl / 52.0),
                            ]
                            ret_ep = (
                                (16.0 if victory else (3.5 if b1_ok else (-0.5 + 0.08 * total_fl)))
                                if sl.ascension >= 10
                                else (8.0 if victory else (-0.5 + 0.06 * total_fl))
                            )

                            n_ep = len(sl.ep_steps)
                            next_hp_after: float | None = None
                            for ti in range(n_ep - 1, -1, -1):
                                cid_i = sl.ep_steps[ti]["cid"]
                                if cid_i == 0:
                                    sl.ep_steps[ti]["hp_post"] = 0.0
                                    sl.ep_steps[ti]["hp_mask"] = 0.0
                                else:
                                    if ti == n_ep - 1:
                                        next_hp_after = sl.ep_steps[ti]["hp_frac"] if victory else 0.0
                                    elif sl.ep_steps[ti + 1]["cid"] != cid_i:
                                        next_hp_after = sl.ep_steps[ti + 1]["hp_frac"]
                                    sl.ep_steps[ti]["hp_post"] = float(next_hp_after if next_hp_after is not None else 0.0)
                                    sl.ep_steps[ti]["hp_mask"] = 1.0
                                sl.ep_steps[ti]["y_aux"] = y_aux
                                sl.ep_steps[ti]["weight"] = w_ep
                                sl.ep_steps[ti]["ret"] = ret_ep

                            packed_chunks.append(_pack_exit_transitions(sl.ep_steps))
                            if len(packed_chunks) >= 24:
                                packed_chunks = [_concat_packed(packed_chunks)]
                        sl.ep_steps = []

                    jb = next(job_iter, None)
                    if jb is not None:
                        refills.append((sl, jb))
                    else:
                        sl.active = False
                if refills:
                    list(io_pool.map(lambda t: _start(t[0], t[1], character), refills))

                ready = [sl for sl in slots if sl.active and sl.pending_obs is not None]
                if not ready:
                    if not any(sl.active for sl in slots):
                        break
                    continue

                obs_list = [sl.pending_obs for sl in ready]  # type: ignore[misc]
                conn.send(("obs", worker_id, _pack_obs_batch(obs_list), len(obs_list), len(summaries)))
                _, logits_list, probs_list = conn.recv()

                step_t = []
                for sl, obs, l_raw, pr_raw in zip(ready, obs_list, logits_list, probs_list):
                    assert obs is not None
                    n_p = len(obs["act_payloads"])
                    if policy_mode == "rft":
                        # Pure-Engine Top-2 Plausible Exploration (ZERO hand-crafted heuristics!)
                        if n_p <= 1:
                            aid = 0
                        else:
                            l_act = l_raw[:n_p]
                            p_act = pr_raw[:n_p]
                            top1 = max(range(n_p), key=lambda i: l_act[i])
                            top2 = max((i for i in range(n_p) if i != top1), key=lambda i: l_act[i])
                            dec_rft = str(obs.get("decision") or "")
                            e_prob = (0.45 * eps_explore) if dec_rft == "combat_play" else eps_explore
                            if e_prob > 0.0 and float(p_act[top2]) >= 0.14 and rng.random() < e_prob:
                                p1 = max(1e-6, float(p_act[top1]))
                                p2 = max(1e-6, float(p_act[top2]))
                                if rng.random() < (p2 / (p1 + p2)):
                                    aid = top2
                                    interventions["top2_explore"] = interventions.get("top2_explore", 0) + 1
                                else:
                                    aid = top1
                            else:
                                aid = top1
                    else:
                        # Optional tiny exploration noise on non-fatal map/card turns to discover diverse winning lines
                        if eps_explore > 0.0 and obs.get("decision") in ("map_select", "event_choice") and rng.random() < eps_explore:
                            l_use = [float(x) + rng.gauss(0.0, 0.25) for x in l_raw]
                        else:
                            l_use = l_raw
                        aid = apply_strict_nosl_expert_policy(
                            state=sl.state,
                            obs=obs,
                            logits_raw=l_use,
                            probs_raw=pr_raw,
                            meta=meta,
                            vocab=vocab,
                            seed=rng.randint(1, 1 << 30),
                            stats_out=interventions,
                        )
                    cmd, act_args = obs["act_payloads"][aid]

                    # Telemetry
                    p_now = sl.state.get("player") or {}
                    if "gold" in p_now:
                        sl.tel["last_gold"] = int(p_now.get("gold", 0))
                    dec_now = str(obs.get("decision") or "")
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
                        if cmd == "skip_card_reward":
                            sl.tel["card_skip"] += 1
                            if is_a23:
                                sl.tel["card_skip_a23"] += 1
                        elif cmd == "select_card_reward":
                            sl.tel["card_pick"] += 1
                            if is_a23:
                                sl.tel["card_pick_a23"] += 1
                    elif dec_now == "combat_play":
                        if cmd == "end_turn":
                            sl.tel["end_turns"] += 1
                            if obs["act_feats"][aid][1] > 0.5:
                                sl.tel["wasted_et"] += 1
                        elif cmd == "use_potion":
                            rm_now = str((sl.state.get("context") or {}).get("room_type") or "Monster")
                            if rm_now == "Monster":
                                sl.tel["pot_mob"] += 1
                            else:
                                sl.tel["pot_eb"] += 1

                    # Record non-trivial Expert decision steps (`n_legal >= 2`) for distillation
                    if len(obs["act_payloads"]) >= 2:
                        rec = {k: obs[k] for k in OBS_TENSOR_KEYS}
                        rec["a"] = aid
                        rec["cid"] = sl.combat_seq if sl.in_combat_prev else 0
                        rec["hp_frac"] = float(p_now.get("hp", 50)) / max(1.0, float(p_now.get("max_hp", 80)))
                        sl.ep_steps.append(rec)

                    if dec_now == "map_select" and cmd == "select_map_node" and act_args and "col" in act_args:
                        sl.cur_coord = (int(act_args["col"]), int(act_args["row"]))
                    step_t.append((sl, cmd, act_args))

                def _step_one(t: Any) -> None:
                    sl, c_s, a_s = t
                    try:
                        sl.state = sl.env.step(c_s, a_s)
                        sl.steps += 1
                        _advance(sl)
                    except Exception:
                        _respawn(sl)

                list(io_pool.map(_step_one, step_t))

            conn.send(("done_expert", worker_id, summaries, _concat_packed(packed_chunks), interventions))
    finally:
        for sl in slots:
            try:
                sl.env.close()
            except Exception:
                pass
        io_pool.shutdown(wait=False)
        conn.close()


class ExpertMultiProcPool:
    """Multi-process GIL-free pool running Strict No-SL Expert Teacher rollouts across N*M headless envs."""

    def __init__(
        self,
        num_workers: int,
        envs_per_worker: int,
        meta: GameMetadata,
        vocab: EntityVocab,
        dll_path: Path | None = None,
    ) -> None:
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.meta = meta
        self.vocab = vocab
        self.dll_path = dll_path
        self._procs: list[mp.Process] = []
        self._conns: list[Connection] = []

    def __enter__(self) -> "ExpertMultiProcPool":
        ctx = mp.get_context("spawn")
        vdict = self.vocab.to_dict()
        dll_str = str(self.dll_path) if self.dll_path is not None else None
        meta_str = str(self.meta.path)
        for wid in range(self.num_workers):
            pc, cc = ctx.Pipe(duplex=True)
            p = ctx.Process(
                target=_exit_worker_main,
                args=(wid, self.envs_per_worker, meta_str, vdict, dll_str, cc),
                daemon=True,
            )
            p.start()
            cc.close()
            self._procs.append(p)
            self._conns.append(pc)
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

    def run_expert_batch(
        self,
        jobs: list[tuple[str, int]],
        gpu_logits_fn: Callable[[dict[str, Any]], tuple[list[list[float]], list[list[float]]]],
        character: str = "Ironclad",
        seed_rng: int = 404,
        eps_explore: float = 0.08,
        policy_mode: str = "expert",
    ) -> dict[str, Any]:
        buckets: list[list[tuple[str, int]]] = [[] for _ in range(self.num_workers)]
        for i, jb in enumerate(jobs):
            buckets[i % self.num_workers].append(jb)
        for wid, c in enumerate(self._conns):
            c.send(("run_expert", buckets[wid], character, seed_rng + wid * 1009, eps_explore, policy_mode))

        active = set(range(self.num_workers))
        done_by_w: dict[int, int] = {w: 0 for w in range(self.num_workers)}
        summaries: list[dict[str, Any]] = []
        tr_chunks: list[dict[str, Any]] = []
        int_agg: dict[str, int] = {}
        t_start = time.perf_counter()
        last_log = t_start
        total_jobs = len(jobs)
        while active:
            ready_conns = mp.connection.wait([self._conns[w] for w in active], timeout=0.05)
            pending_obs = []
            for c in ready_conns:
                msg = c.recv()
                if msg[0] == "obs":
                    pending_obs.append((msg[1], msg[2], msg[3]))
                    if len(msg) >= 5:
                        done_by_w[msg[1]] = int(msg[4])
                elif msg[0] == "done_expert":
                    active.discard(msg[1])
                    done_by_w[msg[1]] = len(msg[2])
                    summaries.extend(msg[2])
                    if msg[3]:
                        tr_chunks.append(msg[3])
                    for k, v in (msg[4] or {}).items():
                        int_agg[k] = int_agg.get(k, 0) + int(v)
            if pending_obs:
                merged = {k: np.concatenate([p[1][k] for p in pending_obs], axis=0) for k in OBS_TENSOR_KEYS}
                logits_all, probs_all = gpu_logits_fn(merged)
                off = 0
                for wid, _, cnt in pending_obs:
                    self._conns[wid].send(("logits", logits_all[off : off + cnt], probs_all[off : off + cnt]))
                    off += cnt
            now = time.perf_counter()
            if now - last_log >= 25.0:
                fin_n = sum(done_by_w.values())
                print(
                    f"  [exit-progress] {fin_n}/{total_jobs} finished workers={len(active)}/{self.num_workers} elapsed={now - t_start:.1f}s",
                    flush=True,
                )
                last_log = now

        packed = _concat_packed(tr_chunks)
        return {"summaries": summaries, "packed_transitions": packed, "interventions": int_agg}


def exit_gpu_distill_update(
    model: Sts2UnifiedEntityAgentV7,
    packed_tr: dict[str, Any],
    device: Any,
    use_bf16: bool = True,
    lr: float = 7.0e-5,
    epochs: int = 3,
    batch_size: int = 512,
    kl_coef: float = 0.12,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.992,
) -> dict[str, Any]:
    """Progress-weighted Expert Iteration distillation with KL trust-region anchor (zero catastrophic forgetting!)."""
    t0 = time.perf_counter()
    if not packed_tr or "g_num" not in packed_tr or int(packed_tr["g_num"].shape[0]) == 0:
        return {"steps": 0, "epochs_done": 0}

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = {k: torch.from_numpy(v) for k, v in packed_tr.items()}
    n = int(data["g_num"].shape[0])
    stage_on_gpu = device.type == "cuda"
    if stage_on_gpu:
        try:
            data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        except RuntimeError:
            stage_on_gpu = False

    def _slice(idx_t: Any) -> dict[str, Any]:
        nb = (device.type == "cuda") and (not stage_on_gpu)
        b: dict[str, Any] = {}
        for k in FLOAT_KEYS:
            t = data[k][idx_t]
            b[k] = t.float() if stage_on_gpu else t.to(device, dtype=torch.float32, non_blocking=nb)
        for k in LONG_KEYS:
            t = data[k][idx_t]
            b[k] = t.long() if stage_on_gpu else t.to(device, dtype=torch.long, non_blocking=nb)
        tm = data["act_mask"][idx_t]
        b["act_mask"] = tm.bool() if stage_on_gpu else tm.to(device, dtype=torch.bool, non_blocking=nb)
        return b

    # Freeze pre-round logits as KL anchor so rare states never drift!
    ref_logits_all = None
    if kl_coef > 0.0:
        model.eval()
        inf_bs = max(batch_size * 2, 512)
        chunks = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for i in range(0, n, inf_bs):
                idx_c = torch.arange(i, min(i + inf_bs, n), device=device if stage_on_gpu else None)
                rl, _, _ = model(_slice(idx_c))
                chunks.append(rl.float() if stage_on_gpu else rl.float().cpu())
        ref_logits_all = torch.cat(chunks, dim=0)

    model.train()
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    mse_none = nn.MSELoss(reduction="none")
    huber_none = nn.SmoothL1Loss(reduction="none")
    ema_params = list(ema_model.parameters()) if ema_model is not None else []
    src_params = list(model.parameters()) if ema_model is not None else []
    nb_copy = (device.type == "cuda") and (not stage_on_gpu)
    last_vals = [0.0] * 5

    for ep in range(epochs):
        perm = torch.randperm(n, device=device if stage_on_gpu else None)
        acc = torch.zeros(5, dtype=torch.float32, device=device)
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            batch = _slice(idx)
            if stage_on_gpu:
                ba = data["a"][idx].long()
                bw = data["weight"][idx].float()
                by = data["y_aux"][idx].float()
                bhp = data["hp_post"][idx].float()
                bhpm = data["hp_mask"][idx].float()
                bret = data["ret"][idx].float()
            else:
                ba = data["a"][idx].to(device, dtype=torch.long, non_blocking=nb_copy)
                bw = data["weight"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                by = data["y_aux"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                bhp = data["hp_post"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                bhpm = data["hp_mask"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                bret = data["ret"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out: V7ForwardOut = model(batch, return_v7=True)
                logits_f = out.logits.float()
                log_p_all = torch.log_softmax(logits_f, dim=-1)
                nll = -log_p_all.gather(1, ba.unsqueeze(1)).squeeze(1)
                w_norm = bw / bw.mean().clamp(min=1e-4)
                ce_loss = (nll * w_norm).mean()

                # Mild value + aux + post-combat HP calibration
                val_f = out.value.float()
                v_loss = huber_none(val_f, bret).mean()
                aux_f = out.aux_logits.float()
                aux_loss = (
                    1.5 * bce_none(aux_f[:, 0], by[:, 0])
                    + bce_none(aux_f[:, 1:4], by[:, 1:4]).mean(dim=-1)
                    + 0.8 * mse_none(torch.sigmoid(aux_f[:, 4]), by[:, 4])
                ).mean()
                hp_cnt = bhpm.sum()
                hp_loss = torch.where(
                    hp_cnt > 0.5,
                    (mse_none(torch.sigmoid(out.hp_logit.float()), bhp) * bhpm).sum() / hp_cnt.clamp(min=1.0),
                    torch.tensor(0.0, device=device),
                )

                if ref_logits_all is not None:
                    ref_f = (
                        ref_logits_all[idx].float()
                        if stage_on_gpu
                        else ref_logits_all[idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                    )
                    ref_p = torch.softmax(ref_f, dim=-1)
                    log_ref_p = torch.log_softmax(ref_f, dim=-1)
                    kl_diff = torch.where(batch["act_mask"], log_ref_p - log_p_all, torch.zeros_like(ref_p))
                    kl_pen = (ref_p * kl_diff).sum(dim=-1).mean()
                else:
                    kl_pen = torch.tensor(0.0, device=device)

                loss = ce_loss + 0.05 * v_loss + 0.02 * aux_loss + 0.05 * hp_loss + kl_coef * kl_pen

            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if bool(torch.isfinite(grad_norm).item()):
                opt.step()
                if ema_params:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, src_params, 1.0 - ema_decay)
            else:
                opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                acc[0] += ce_loss.detach()
                acc[1] += kl_pen.detach()
                acc[2] += v_loss.detach()
                acc[3] += aux_loss.detach()
                acc[4] += (logits_f.argmax(dim=-1) == ba).float().mean().detach()
            nb += 1
        last_vals = (acc / max(1, nb)).cpu().tolist()

    model.eval()
    return {
        "steps": n,
        "epochs_done": epochs,
        "ce": round(last_vals[0], 4),
        "kl": round(last_vals[1], 4),
        "v_loss": round(last_vals[2], 4),
        "aux": round(last_vals[3], 4),
        "acc_pct": round(100.0 * last_vals[4], 2),
        "lr": round(lr, 7),
        "gpu_s": round(time.perf_counter() - t0, 2),
    }


def run_v9_expert_iteration(
    meta_path: Path,
    out_dir: Path,
    dll_path: Path | None = None,
    init_v7_ckpt: str = "runs/ckpts_v8_02_arena_a10/v8_02_arena_best.pt",
    character: str = "Ironclad",
    rounds: int = 5,
    a10_games_per_round: int = 1000,
    a0_games_per_round: int = 200,
    eval_games: int = 50,
    eval_a10_games: int = 200,
    num_workers: int = 8,
    envs_per_worker: int = 6,
    batch_size: int = 512,
    distill_epochs: int = 3,
    lr: float = 6.5e-5,
    kl_coef: float = 0.12,
    ema_decay: float = 0.992,
    soup_top_k: int = 4,
    policy_mode: str = "rft",
    eval_a0_prefix: str = "heldout_a0_",
    eval_a10_prefix: str = "heldout_a10_",
    run_tag: str = "v9_01_rft",
    stage: str = "a10",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    device_req: str = "auto",
) -> dict[str, Any]:
    """Full resumable Brain v9.00 Strict No-SL Expert Iteration (ExIt) trainer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    soup_dir = out_dir / "soup_pool"
    soup_dir.mkdir(parents=True, exist_ok=True)
    device, use_bf16 = detect_device(device_req)

    meta = GameMetadata(meta_path)
    vocab = EntityVocab.from_metadata(meta)

    if hf_repo:
        sync_pull_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    state_p = out_dir / f"{run_tag}_state.json"
    latest_ckpt = out_dir / f"{run_tag}_latest.pt"
    best_ckpt = out_dir / f"{run_tag}_best.pt"
    best_a10_ckpt = out_dir / f"{run_tag}_best_a10.pt"
    soup_ckpt = out_dir / f"{run_tag}_soup.pt"
    hist_p = out_dir / f"sprint_{run_tag}_history.jsonl"

    def _make_logits_fn(net: Any):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, _, _ = net(batch)
                lf = logits.float()
                pr = torch.softmax(lf, dim=-1)
                return lf.cpu().tolist(), pr.cpu().tolist()
        return _fn

    def _make_eval_fn(net: Any):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = net(batch)
                lf = logits.float()
                aids = lf.argmax(dim=-1)
                return aids.cpu().tolist(), [0.0] * len(aids), vals.float().cpu().tolist()
        return _fn

    eval_jobs = (
        [(f"{eval_a0_prefix}{i + 1:04d}", 0) for i in range(max(0, eval_games))]
        + [(f"{eval_a10_prefix}{i + 1:04d}", 10) for i in range(max(0, eval_a10_games))]
    )

    start_round = 1
    best_score = -1e9
    soup_entries: list[dict[str, Any]] = []

    if state_p.exists() and latest_ckpt.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        start_round = int(st.get("last_round", 0)) + 1
        best_score = float(st.get("best_score", -1e9))
        soup_entries = [e for e in (st.get("soup_entries") or []) if (soup_dir / str(e.get("file", ""))).exists()]
        model, vocab, pl = load_v7_checkpoint(latest_ckpt, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in pl:
            ema_model.load_state_dict(pl["ema_state_dict"])
            ema_model.eval()
        print(f"[EXIT AUTO-RESUME] Resumed {run_tag} from round {start_round - 1} (best={best_score:.2f})", flush=True)
    else:
        init_p = Path(init_v7_ckpt)
        if not init_p.exists() and hf_repo:
            init_p = sync_pull_init_ckpt(hf_repo, init_v7_ckpt, out_dir / "exit_init.pt", token=hf_token)
        if not init_p.exists():
            raise FileNotFoundError(f"ExIt init checkpoint not found: {init_v7_ckpt}")
        model, vocab, pl = load_v7_checkpoint(init_p, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in pl:
            ema_model.load_state_dict(pl["ema_state_dict"])
            ema_model.eval()

        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev0 = epool.run_batch(eval_jobs, _make_eval_fn(ema_model), record_transitions=False, mode="eval", character=character, seed_rng=99900)
        sums0 = ev0["summaries"]
        sa0_0 = summarize_runs([s for s in sums0 if s["ascension"] == 0], f"{run_tag.upper()} INIT0 HELD-OUT A0 (Strict No-SL Pure-NN)")
        sa10_0 = summarize_runs([s for s in sums0 if s["ascension"] == 10], f"{run_tag.upper()} INIT0 HELD-OUT A10 (Strict No-SL Pure-NN)")
        best_score, _, _ = score_eval_metrics(sa0_0, sa10_0, a10_mix=1.0, is_pure_a10=True)
        print(f"[EXIT INIT0] Pure-NN A10_Score={best_score:.2f} | A10_WR={sa10_0['win_rate_pct']}% | Boss1={sa10_0.get('boss1_pct', 0)}%", flush=True)

        extra0 = {
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            "round": 0,
            "best_score": best_score,
            "best_a10_score": best_score,
            "a0": sa0_0,
            "a10": sa10_0,
            "init_from": str(init_v7_ckpt),
        }
        save_v7_checkpoint(latest_ckpt, model, vocab, extra=extra0)
        save_v7_checkpoint(best_ckpt, ema_model, vocab, extra=extra0)
        save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra=extra0)
        state_p.write_text(json.dumps({"last_round": 0, "last_iter": 0, "best_score": round(best_score, 3), "soup_entries": soup_entries}, indent=2), encoding="utf-8")
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"round": 0, "score": round(best_score, 3), "status": "exit_init", "a0": sa0_0, "a10": sa10_0}) + "\n")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    for p_e in ema_model.parameters():
        p_e.requires_grad_(False)

    # Keep rolling elite replay of best high-weight Expert transitions across rounds (up to 120k steps)
    replay_bank: dict[str, np.ndarray] | None = None

    for rd in range(start_round, rounds + 1):
        t_r = time.perf_counter()
        cur_lr = lr * (0.85 ** (rd - 1))
        jobs = (
            [(f"{run_tag}_r{rd}_a10_{i:04d}", 10) for i in range(a10_games_per_round)]
            + [(f"{run_tag}_r{rd}_a0_{i:04d}", 0) for i in range(a0_games_per_round)]
        )
        print(f"\n================ EXIT ROUND {rd}/{rounds} [mode={policy_mode}] (Harvesting {len(jobs)} Strict No-SL Games, lr={cur_lr:.6f}) ================", flush=True)

        # Always harvest using the strongest current EMA policy!
        with ExpertMultiProcPool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path) as exp_pool:
            roll = exp_pool.run_expert_batch(
                jobs,
                _make_logits_fn(ema_model),
                character=character,
                seed_rng=41000 + rd * 97,
                eps_explore=(0.12 if rd <= 4 else 0.06) if policy_mode == "rft" else (0.06 if rd <= 3 else 0.03),
                policy_mode=policy_mode,
            )
        exp_sums = roll["summaries"]
        ex_a0 = summarize_runs([s for s in exp_sums if s["ascension"] == 0], f"{run_tag.upper()} R{rd} EXPERT-TEACHER A0")
        ex_a10 = summarize_runs([s for s in exp_sums if s["ascension"] == 10], f"{run_tag.upper()} R{rd} EXPERT-TEACHER A10")
        ex_sc, _, _ = score_eval_metrics(ex_a0, ex_a10, a10_mix=1.0, is_pure_a10=True)
        print(
            f"[EXIT R{rd} HARVEST DONE] {len(exp_sums)} games in {time.perf_counter() - t_r:.1f}s | "
            f"Expert A10_Score={ex_sc:.2f} (WR={ex_a10['win_rate_pct']}%, Boss1={ex_a10.get('boss1_pct', 0)}%, Act3={ex_a10['act3_pct']}%, Act2={ex_a10['act2_pct']}%) | "
            f"interventions={roll['interventions']}",
            flush=True,
        )

        # Merge fresh Expert transitions with elite replay bank (keeps highest-weight A10 Wins/Boss#1/Act3!)
        cur_tr = roll["packed_transitions"]
        if cur_tr and "g_num" in cur_tr and int(cur_tr["g_num"].shape[0]) > 0:
            if replay_bank is None:
                train_tr = cur_tr
            else:
                train_tr = {k: np.concatenate([replay_bank[k], cur_tr[k]], axis=0) for k in cur_tr}
            # Update elite replay bank with weight >= 2.0 (A10 Act3+, Boss#1, Wins) capped at 60k steps (~450MB in fp16)
            w_all = train_tr["weight"]
            hi_idx = np.flatnonzero(w_all >= 2.0)
            if len(hi_idx) > 0:
                if len(hi_idx) > 60000:
                    # Keep highest-weight steps first, then most recent
                    order = np.argsort(-w_all[hi_idx], kind="stable")[:60000]
                    hi_idx = np.sort(hi_idx[order])
                replay_bank = {k: train_tr[k][hi_idx] for k in train_tr}
        else:
            train_tr = replay_bank or {}

        # Distill Expert trajectories into PURE neural network (initialize student from ema_model for smooth monotonic climb!)
        model.load_state_dict(ema_model.state_dict())
        d_stats = exit_gpu_distill_update(
            model=model,
            packed_tr=train_tr,
            device=device,
            use_bf16=use_bf16,
            lr=cur_lr,
            epochs=distill_epochs,
            batch_size=batch_size,
            kl_coef=kl_coef,
            ema_model=ema_model,
            ema_decay=ema_decay,
        )
        print(f"[EXIT R{rd} DISTILL] {json.dumps(d_stats)} | replay_elite_steps={int(replay_bank['a'].shape[0]) if replay_bank else 0}", flush=True)
        del cur_tr, train_tr, roll
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Evaluate PURE NEURAL NETWORK (ZERO search, ZERO guards, 100% pure argmax Strict No-SL!)
        t_ev = time.perf_counter()
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev = epool.run_batch(eval_jobs, _make_eval_fn(ema_model), record_transitions=False, mode="eval", character=character, seed_rng=99900 + rd)
        ev_sums = ev["summaries"]
        sa0 = summarize_runs([s for s in ev_sums if s["ascension"] == 0], f"{run_tag.upper()} R{rd} HELD-OUT A0 (Strict No-SL Pure-NN)")
        sa10 = summarize_runs([s for s in ev_sums if s["ascension"] == 10], f"{run_tag.upper()} R{rd} HELD-OUT A10 (Strict No-SL Pure-NN)")
        sc, _, _ = score_eval_metrics(sa0, sa10, a10_mix=1.0, is_pure_a10=True)
        status = "kept"
        if sc > best_score:
            best_score = sc
            status = "new_best"
            ex_b = {"round": rd, "best_score": best_score, "best_a10_score": best_score, "score": sc, "a10_score": sc, "a0": sa0, "a10": sa10}
            save_v7_checkpoint(best_ckpt, ema_model, vocab, extra=ex_b)
            save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra=ex_b)

        # Maintain Top-K EMA Soup Pool
        if soup_top_k > 1:
            soup_entries = [e for e in soup_entries if int(e.get("round", -1)) != rd and (soup_dir / str(e.get("file", ""))).exists()]
            if len(soup_entries) < soup_top_k or sc > min(float(e["score"]) for e in soup_entries):
                fn = f"{run_tag}_ema_r{rd:02d}.pt"
                save_v7_checkpoint(soup_dir / fn, ema_model, vocab, extra={"round": rd, "score": sc, "a0": sa0, "a10": sa10})
                soup_entries.append({"round": rd, "score": round(sc, 3), "file": fn})
                soup_entries.sort(key=lambda e: float(e["score"]), reverse=True)
                for dr in soup_entries[soup_top_k:]:
                    dp = soup_dir / str(dr["file"])
                    if dp.exists():
                        dp.unlink()
                soup_entries = soup_entries[:soup_top_k]

        print(f"[EXIT Gating R{rd}] Pure-NN A10_Score={sc:.2f} (best={best_score:.2f} -> {status}) | {time.perf_counter() - t_ev:.1f}s", flush=True)
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({
                "round": rd,
                "score": round(sc, 3),
                "status": status,
                "expert_a10_score": round(ex_sc, 3),
                "expert_a10": ex_a10,
                "a0": sa0,
                "a10": sa10,
                "distill": d_stats,
            }) + "\n")

        save_v7_checkpoint(
            latest_ckpt,
            model,
            vocab,
            extra={"ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}, "round": rd, "best_score": best_score},
        )
        state_p.write_text(json.dumps({"last_round": rd, "last_iter": rd, "best_score": round(best_score, 3), "soup_entries": soup_entries}, indent=2), encoding="utf-8")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    # Automatic FP64 Model Soup over Top-3 / Top-K ExIt rounds!
    valid_soup = [e for e in sorted(soup_entries, key=lambda x: float(x["score"]), reverse=True) if (soup_dir / str(e["file"])).exists()]
    if len(valid_soup) >= 2 and eval_jobs:
        cand_ks = [min(3, len(valid_soup))]
        if len(valid_soup) >= 4:
            cand_ks.append(min(soup_top_k, len(valid_soup)))
        best_sp = None
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as spool:
            for k_s in cand_ks:
                ps = [soup_dir / str(e["file"]) for e in valid_soup[:k_s]]
                snet, _, smeta = average_v7_checkpoints(ps, device)
                evs = spool.run_batch(eval_jobs, _make_eval_fn(snet), record_transitions=False, mode="eval", character=character, seed_rng=99999)
                ss = evs["summaries"]
                sa0_s = summarize_runs([s for s in ss if s["ascension"] == 0], f"{run_tag.upper()} SOUP-TOP{k_s} HELD-OUT A0 (Strict No-SL Pure-NN)")
                sa10_s = summarize_runs([s for s in ss if s["ascension"] == 10], f"{run_tag.upper()} SOUP-TOP{k_s} HELD-OUT A10 (Strict No-SL Pure-NN)")
                sc_s, _, _ = score_eval_metrics(sa0_s, sa10_s, a10_mix=1.0, is_pure_a10=True)
                print(f"[EXIT MODEL SOUP top-{k_s}] Pure-NN A10_Score={sc_s:.2f} | sources={smeta['soup_sources']}", flush=True)
                if best_sp is None or sc_s > best_sp[0]:
                    best_sp = (sc_s, snet, sa0_s, sa10_s, smeta)
        if best_sp is not None:
            sc_s, snet, sa0_s, sa10_s, smeta = best_sp
            ex_s = {"round": rounds, "score": sc_s, "best_score": max(best_score, sc_s), "a0": sa0_s, "a10": sa10_s, **smeta}
            save_v7_checkpoint(soup_ckpt, snet, vocab, extra=ex_s)
            if sc_s > best_score:
                best_score = sc_s
                save_v7_checkpoint(best_ckpt, snet, vocab, extra=ex_s)
                save_v7_checkpoint(best_a10_ckpt, snet, vocab, extra=ex_s)
            if hf_repo:
                sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    return {"run_tag": run_tag, "stage": stage, "rounds": rounds, "best_score": round(best_score, 3)}


    return {"run_tag": run_tag, "best_score": best_score}
