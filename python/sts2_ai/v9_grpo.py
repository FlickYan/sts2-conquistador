"""Brain v9.02 Same-Seed Head-Only GRPO (DeepSeek-R1 Group Relative Policy Optimization).

Solves every failure mode discovered across v8.03-v9.01:
  1. Zero Seed-Luck Variance: Runs K=4 Strict No-SL rollouts on each exact same seed using
     surgical Top-2 Plausible Exploration, then computes exact same-seed group advantage:
         A_i = clamp((R_i - mean(R_seed)) / (std(R_seed) + 1.0), -2.0, +3.0)
     Seeds where all K rollouts achieve identical outcomes (std < 1.5) contribute 0 gradient!
  2. Zero Shared-Trunk Catastrophic Forgetting: `freeze_trunk=True` freezes 100% of the
     6-layer Entity Transformer backbone, embeddings, projections, and critics (0.0e+00 drift!),
     updating ONLY the physically decoupled `combat_actor` and `macro_actor` heads (~2.0M params).
  3. Critic-Free & Zero Aux Corruption: Pure GRPO clipped surrogate (decoupled combat + 1.2x macro)
     + KL trust-region anchor directly to the frozen `init_model` (`v8_02_arena_best.pt`).
     ZERO v_loss, ZERO aux_loss, ZERO hp_loss, ZERO hand-crafted heuristic bias!
  4. Strict No-SL Evaluation: Every round gates the 100% pure greedy `argmax` neural network
     on 200 unseen A10 + 50 unseen A0 seeds (`allow_debug=False`) + automatic FP64 Model Soup.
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
from .entity_obs import encode_v4_obs, maybe_auto_step_trivial_reward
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
from .v7_trainer import average_v7_checkpoints, score_eval_metrics


def _pack_grpo_transitions(trs: list[dict[str, Any]]) -> dict[str, Any]:
    if not trs:
        return {}
    out: dict[str, Any] = {}
    for k in OBS_TENSOR_KEYS:
        dtype = np.bool_ if k == "act_mask" else (np.float16 if k in FLOAT_KEYS else np.int32)
        out[k] = np.asarray([t[k] for t in trs], dtype=dtype)
    out["a"] = np.asarray([t["a"] for t in trs], dtype=np.int16)
    out["adv"] = np.asarray([t["adv"] for t in trs], dtype=np.float32)
    return out


def _concat_grpo(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [c for c in chunks if c and "g_num" in c and int(c["g_num"].shape[0]) > 0]
    if not valid:
        return {}
    if len(valid) == 1:
        return valid[0]
    return {k: np.concatenate([c[k] for c in valid], axis=0) for k in valid[0]}


def _run_reward(ascension: int, total_fl: int, act: int, boss1: bool, victory: bool) -> float:
    if ascension >= 10:
        return (
            float(total_fl)
            + (20.0 if act >= 2 else 0.0)
            + (45.0 if act >= 3 else 0.0)
            + (90.0 if boss1 else 0.0)
            + (250.0 if victory else 0.0)
        )
    return (
        float(total_fl)
        + (15.0 if act >= 2 else 0.0)
        + (30.0 if act >= 3 else 0.0)
        + (120.0 if victory else 0.0)
    )


class _GrpoSlot:
    __slots__ = (
        "env", "active", "seed", "ascension", "group_key", "is_greedy_anchor", "state", "steps", "errors",
        "ep_steps", "prev_total_fl", "prev_act", "prev_room_type", "in_combat_prev",
        "boss1_cleared", "pending_obs", "repeat_key", "repeat_cnt",
        "act_map", "act_map_act", "cur_coord", "tel",
    )

    def __init__(self, env: Sts2HeadlessEnv) -> None:
        self.env = env
        self.active = False
        self.seed = ""
        self.ascension = 10
        self.group_key = ""
        self.is_greedy_anchor = False
        self.state: dict[str, Any] = {}
        self.steps = 0
        self.errors = 0
        self.ep_steps: list[dict[str, Any]] = []
        self.prev_total_fl = 0
        self.prev_act = 1
        self.prev_room_type = "Monster"
        self.in_combat_prev = False
        self.boss1_cleared = False
        self.pending_obs: dict[str, Any] | None = None
        self.repeat_key: tuple[int, str] = (-1, "")
        self.repeat_cnt = 0
        self.act_map: dict[str, Any] | None = None
        self.act_map_act = 0
        self.cur_coord: tuple[int, int] | None = None
        self.tel: dict[str, int] = {}


def _grpo_worker_main(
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

    def _spawn(_: int) -> _GrpoSlot:
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": False, "compact": True}
        if dll_path_str is not None:
            kw["dll_path"] = Path(dll_path_str)
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        return _GrpoSlot(env)

    slots = list(io_pool.map(_spawn, range(envs_per_worker)))

    def _respawn(sl: _GrpoSlot) -> None:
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

    def _advance(sl: _GrpoSlot) -> None:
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
                cur_room = str(ctx.get("room_type") or "")
                cur_total_fl = (cur_act - 1) * 17 + cur_fl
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

    def _start(sl: _GrpoSlot, job: tuple[str, int, str, bool], character: str) -> None:
        sd, asc, gkey, is_anchor = job
        sl.seed = sd
        sl.ascension = int(asc)
        sl.group_key = gkey
        sl.is_greedy_anchor = bool(is_anchor)
        sl.steps = 0
        sl.errors = 0
        sl.ep_steps = []
        sl.prev_total_fl = 0
        sl.prev_act = 1
        sl.prev_room_type = "Monster"
        sl.in_combat_prev = False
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
            if msg[0] != "run_grpo":
                continue

            _, seed_groups, group_k, character, seed_rng, eps_macro, eps_combat = msg
            rng = random.Random(seed_rng)
            # Expand each (seed, asc) into K consecutive rollouts (k=0 is pure greedy anchor; k=1..K-1 explore counterfactuals!)
            jobs: list[tuple[str, int, str, bool]] = []
            for sd, asc in seed_groups:
                gkey = f"{asc}:{sd}"
                for k_i in range(group_k):
                    jobs.append((sd, int(asc), gkey, k_i == 0))
            job_iter = iter(jobs)

            summaries: list[dict[str, Any]] = []
            packed_chunks: list[dict[str, Any]] = []
            # Hold completed trajectories per group until all K rollouts for that seed finish
            pending_groups: dict[str, list[tuple[float, list[dict[str, Any]]]]] = collections.defaultdict(list)
            group_counts_done: dict[str, int] = collections.defaultdict(int)
            stats_w = {"groups_total": 0, "groups_active": 0, "top2_macro": 0, "top2_combat": 0}

            def _flush_group(gkey: str) -> None:
                entries = pending_groups.pop(gkey, [])
                stats_w["groups_total"] += 1
                if len(entries) < 2:
                    return
                rews = [e[0] for e in entries]
                mu = sum(rews) / len(rews)
                var = sum((r - mu) ** 2 for r in rews) / len(rews)
                sd_r = var ** 0.5
                if sd_r < 1.5:
                    return
                stats_w["groups_active"] += 1
                denom = sd_r + 1.0
                for r_ep, ep_trs in entries:
                    adv = max(-2.0, min(3.0, (r_ep - mu) / denom))
                    if abs(adv) < 0.15 or not ep_trs:
                        continue
                    for st_d in ep_trs:
                        st_d["adv"] = adv
                    packed_chunks.append(_pack_grpo_transitions(ep_trs))
                    if len(packed_chunks) >= 24:
                        packed_chunks[:] = [_concat_grpo(packed_chunks)]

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
                    gkey = sl.group_key
                    group_counts_done[gkey] += 1
                    if completed and sl.ep_steps:
                        r_ep = _run_reward(sl.ascension, total_fl, act, b1_ok, victory)
                        pending_groups[gkey].append((r_ep, sl.ep_steps))
                    sl.ep_steps = []
                    if group_counts_done[gkey] >= group_k:
                        _flush_group(gkey)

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
                    dec_now = str(obs.get("decision") or "")
                    if n_p <= 1:
                        aid = 0
                    else:
                        l_act = l_raw[:n_p]
                        p_act = pr_raw[:n_p]
                        top1 = max(range(n_p), key=lambda i: l_act[i])
                        if sl.is_greedy_anchor:
                            aid = top1
                        else:
                            top2 = max((i for i in range(n_p) if i != top1), key=lambda i: l_act[i])
                            e_prob = eps_combat if dec_now == "combat_play" else eps_macro
                            if e_prob > 0.0 and float(p_act[top2]) >= 0.08 and rng.random() < e_prob:
                                p1 = max(1e-6, float(p_act[top1]))
                                p2 = max(1e-6, float(p_act[top2]))
                                if rng.random() < (p2 / (p1 + p2)):
                                    aid = top2
                                    if dec_now == "combat_play":
                                        stats_w["top2_combat"] += 1
                                    else:
                                        stats_w["top2_macro"] += 1
                                else:
                                    aid = top1
                            else:
                                aid = top1

                    cmd, act_args = obs["act_payloads"][aid]
                    p_now = sl.state.get("player") or {}
                    if "gold" in p_now:
                        sl.tel["last_gold"] = int(p_now.get("gold", 0))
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

                    if n_p >= 2:
                        rec = {k: obs[k] for k in OBS_TENSOR_KEYS}
                        rec["a"] = aid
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

            for rem_k in list(pending_groups.keys()):
                _flush_group(rem_k)
            conn.send(("done_grpo", worker_id, summaries, _concat_grpo(packed_chunks), stats_w))
    finally:
        for sl in slots:
            try:
                sl.env.close()
            except Exception:
                pass
        io_pool.shutdown(wait=False)
        conn.close()


class GrpoMultiProcPool:
    """Multi-process pool executing K paired rollouts per seed for exact Same-Seed GRPO."""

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

    def __enter__(self) -> "GrpoMultiProcPool":
        ctx = mp.get_context("spawn")
        vdict = self.vocab.to_dict()
        dll_str = str(self.dll_path) if self.dll_path is not None else None
        meta_str = str(self.meta.path)
        for wid in range(self.num_workers):
            pc, cc = ctx.Pipe(duplex=True)
            p = ctx.Process(
                target=_grpo_worker_main,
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

    def run_grpo_batch(
        self,
        seed_groups: list[tuple[str, int]],
        gpu_logits_fn: Callable[[dict[str, Any]], tuple[list[list[float]], list[list[float]]]],
        group_k: int = 4,
        character: str = "Ironclad",
        seed_rng: int = 505,
        eps_macro: float = 0.14,
        eps_combat: float = 0.06,
    ) -> dict[str, Any]:
        buckets: list[list[tuple[str, int]]] = [[] for _ in range(self.num_workers)]
        for i, sg in enumerate(seed_groups):
            buckets[i % self.num_workers].append(sg)
        for wid, c in enumerate(self._conns):
            c.send(("run_grpo", buckets[wid], group_k, character, seed_rng + wid * 1009, eps_macro, eps_combat))

        active = set(range(self.num_workers))
        done_by_w: dict[int, int] = {w: 0 for w in range(self.num_workers)}
        summaries: list[dict[str, Any]] = []
        tr_chunks: list[dict[str, Any]] = []
        stats_agg: dict[str, int] = {}
        t_start = time.perf_counter()
        last_log = t_start
        total_games = len(seed_groups) * group_k
        while active:
            ready_conns = mp.connection.wait([self._conns[w] for w in active], timeout=0.05)
            pending_obs = []
            for c in ready_conns:
                msg = c.recv()
                if msg[0] == "obs":
                    pending_obs.append((msg[1], msg[2], msg[3]))
                    if len(msg) >= 5:
                        done_by_w[msg[1]] = int(msg[4])
                elif msg[0] == "done_grpo":
                    active.discard(msg[1])
                    done_by_w[msg[1]] = len(msg[2])
                    summaries.extend(msg[2])
                    if msg[3]:
                        tr_chunks.append(msg[3])
                    for k, v in (msg[4] or {}).items():
                        stats_agg[k] = stats_agg.get(k, 0) + int(v)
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
                    f"  [grpo-progress] {fin_n}/{total_games} finished workers={len(active)}/{self.num_workers} elapsed={now - t_start:.1f}s",
                    flush=True,
                )
                last_log = now

        return {"summaries": summaries, "packed_transitions": _concat_grpo(tr_chunks), "stats": stats_agg}


def grpo_head_only_update(
    model: Sts2UnifiedEntityAgentV7,
    init_model: Sts2UnifiedEntityAgentV7,
    packed_tr: dict[str, Any],
    device: Any,
    use_bf16: bool = True,
    lr: float = 4.0e-5,
    epochs: int = 3,
    batch_size: int = 512,
    clip_eps: float = 0.15,
    kl_coef: float = 0.18,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.990,
) -> dict[str, Any]:
    """Critic-free Head-Only GRPO update (`freeze_trunk=True`, 0.0e+00 shared-trunk drift!)."""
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

    # Compute frozen old_logp (from pre-round model) & init_logits (from v8.02 anchor)
    model.eval()
    init_model.eval()
    inf_bs = max(batch_size * 2, 512)
    old_lp_chunks = []
    init_l_chunks = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for i in range(0, n, inf_bs):
            idx_c = torch.arange(i, min(i + inf_bs, n), device=device if stage_on_gpu else None)
            bc = _slice(idx_c)
            ba_c = data["a"][idx_c].long() if stage_on_gpu else data["a"][idx_c].to(device, dtype=torch.long)
            ol, _, _ = model(bc)
            olp = torch.log_softmax(ol.float(), dim=-1).gather(1, ba_c.unsqueeze(1)).squeeze(1)
            il, _, _ = init_model(bc)
            old_lp_chunks.append(olp if stage_on_gpu else olp.cpu())
            init_l_chunks.append(il.float() if stage_on_gpu else il.float().cpu())
    old_logp_all = torch.cat(old_lp_chunks, dim=0)
    init_logits_all = torch.cat(init_l_chunks, dim=0)

    # Strictly freeze shared trunk, embeddings, projections, and critics! Train ONLY combat_actor + macro_actor!
    trainable_params = []
    for pname, p in model.named_parameters():
        is_head = pname.startswith("combat_actor.") or pname.startswith("macro_actor.")
        p.requires_grad_(is_head)
        if is_head:
            trainable_params.append(p)

    # Keep frozen trunk in eval() (zero dropout noise on shared representations), train ONLY action heads!
    model.eval()
    model.combat_actor.train()
    model.macro_actor.train()

    try:
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    ema_params = list(ema_model.parameters()) if ema_model is not None else []
    src_params = list(model.parameters()) if ema_model is not None else []
    nb_copy = (device.type == "cuda") and (not stage_on_gpu)
    zero_t = torch.tensor(0.0, device=device)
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
                badv = data["adv"][idx].float()
                bold = old_logp_all[idx].float()
                init_f = init_logits_all[idx].float()
            else:
                ba = data["a"][idx].to(device, dtype=torch.long, non_blocking=nb_copy)
                badv = data["adv"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                bold = old_logp_all[idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                init_f = init_logits_all[idx].to(device, dtype=torch.float32, non_blocking=nb_copy)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out: V7ForwardOut = model(batch, return_v7=True)
                logits_f = out.logits.float()
                log_p_all = torch.log_softmax(logits_f, dim=-1)
                new_lp = log_p_all.gather(1, ba.unsqueeze(1)).squeeze(1)

                log_ratio = (new_lp - bold).clamp(-6.0, 6.0)
                ratio = torch.exp(log_ratio)
                surr = -torch.min(ratio * badv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv)

                in_c_f = out.in_combat.float()
                is_m_f = (~out.in_combat).float()
                c_cnt = in_c_f.sum()
                m_cnt = is_m_f.sum()
                pi_c = torch.where(c_cnt > 0.5, (surr * in_c_f).sum() / c_cnt.clamp(min=1.0), zero_t)
                pi_m = torch.where(m_cnt > 0.5, (surr * is_m_f).sum() / m_cnt.clamp(min=1.0), zero_t)
                pi_loss = pi_c + 1.25 * pi_m

                init_p = torch.softmax(init_f, dim=-1)
                log_init_p = torch.log_softmax(init_f, dim=-1)
                kl_diff = torch.where(batch["act_mask"], log_init_p - log_p_all, torch.zeros_like(init_p))
                kl_init = (init_p * kl_diff).sum(dim=-1).mean()

                loss = pi_loss + kl_coef * kl_init

            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(trainable_params, 1.0)
            if bool(torch.isfinite(grad_norm).item()):
                opt.step()
                if ema_params:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, src_params, 1.0 - ema_decay)
            else:
                opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                acc[0] += pi_c.detach()
                acc[1] += pi_m.detach()
                acc[2] += kl_init.detach()
                acc[3] += ((ratio - 1.0).abs() > clip_eps).float().mean().detach()
                acc[4] += badv.mean().detach()
            nb += 1
        last_vals = (acc / max(1, nb)).cpu().tolist()

    model.eval()
    return {
        "steps": n,
        "epochs_done": epochs,
        "pi_c": round(last_vals[0], 4),
        "pi_m": round(last_vals[1], 4),
        "kl_init": round(last_vals[2], 4),
        "clip_frac": round(last_vals[3], 4),
        "adv_mean": round(last_vals[4], 4),
        "lr": round(lr, 7),
        "gpu_s": round(time.perf_counter() - t0, 2),
    }


def run_v9_grpo(
    meta_path: Path,
    out_dir: Path,
    dll_path: Path | None = None,
    init_v7_ckpt: str = "runs/ckpts_v8_02_arena_a10/v8_02_arena_best.pt",
    character: str = "Ironclad",
    rounds: int = 8,
    a10_seeds_per_round: int = 150,
    a0_seeds_per_round: int = 25,
    group_k: int = 4,
    eval_games: int = 50,
    eval_a10_games: int = 200,
    num_workers: int = 3,
    envs_per_worker: int = 4,
    batch_size: int = 512,
    grpo_epochs: int = 3,
    lr: float = 4.0e-5,
    clip_eps: float = 0.15,
    kl_coef: float = 0.18,
    ema_decay: float = 0.990,
    soup_top_k: int = 4,
    run_tag: str = "v9_02_grpo",
    stage: str = "a10",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    device_req: str = "auto",
) -> dict[str, Any]:
    """Full resumable Brain v9.02 Same-Seed Head-Only GRPO trainer."""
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
        [(f"heldout_a0_{i + 1:04d}", 0) for i in range(max(0, eval_games))]
        + [(f"heldout_a10_{i + 1:04d}", 10) for i in range(max(0, eval_a10_games))]
    )

    init_p = Path(init_v7_ckpt)
    if not init_p.exists() and hf_repo:
        init_p = sync_pull_init_ckpt(hf_repo, init_v7_ckpt, out_dir / "grpo_init.pt", token=hf_token)
    if not init_p.exists():
        raise FileNotFoundError(f"GRPO init checkpoint not found: {init_v7_ckpt}")

    init_model, vocab, init_pl = load_v7_checkpoint(init_p, device)
    if "ema_state_dict" in init_pl:
        init_model.load_state_dict(init_pl["ema_state_dict"])
    init_model.eval()
    for p_i in init_model.parameters():
        p_i.requires_grad_(False)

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
        print(f"[GRPO AUTO-RESUME] Resumed {run_tag} from round {start_round - 1} (best={best_score:.2f})", flush=True)
    else:
        model = copy.deepcopy(init_model).eval()
        ema_model = copy.deepcopy(init_model).eval()
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev0 = epool.run_batch(eval_jobs, _make_eval_fn(ema_model), record_transitions=False, mode="eval", character=character, seed_rng=99900)
        sums0 = ev0["summaries"]
        sa0_0 = summarize_runs([s for s in sums0 if s["ascension"] == 0], f"{run_tag.upper()} INIT0 HELD-OUT A0 (Strict No-SL Pure-NN)")
        sa10_0 = summarize_runs([s for s in sums0 if s["ascension"] == 10], f"{run_tag.upper()} INIT0 HELD-OUT A10 (Strict No-SL Pure-NN)")
        best_score, _, _ = score_eval_metrics(sa0_0, sa10_0, a10_mix=1.0, is_pure_a10=True)
        print(f"[GRPO INIT0] Pure-NN A10_Score={best_score:.2f} | A10_WR={sa10_0['win_rate_pct']}% | Boss1={sa10_0.get('boss1_pct', 0)}%", flush=True)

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
            hf.write(json.dumps({"round": 0, "score": round(best_score, 3), "status": "grpo_init", "a0": sa0_0, "a10": sa10_0}) + "\n")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    for p_e in ema_model.parameters():
        p_e.requires_grad_(False)

    # Snapshot trunk weights once to prove 0.0e+00 shared-trunk drift every round!
    trunk_ref = {
        k: v.detach().cpu().clone()
        for k, v in init_model.state_dict().items()
        if not (k.startswith("combat_actor.") or k.startswith("macro_actor."))
    }

    for rd in range(start_round, rounds + 1):
        t_r = time.perf_counter()
        cur_lr = lr * (0.90 ** (rd - 1))
        seed_groups = (
            [(f"{run_tag}_r{rd}_a10_{i:04d}", 10) for i in range(a10_seeds_per_round)]
            + [(f"{run_tag}_r{rd}_a0_{i:04d}", 0) for i in range(a0_seeds_per_round)]
        )
        print(
            f"\n================ GRPO ROUND {rd}/{rounds} ({len(seed_groups)} seeds x K={group_k} = {len(seed_groups)*group_k} Strict No-SL Games, lr={cur_lr:.6f}) ================",
            flush=True,
        )

        with GrpoMultiProcPool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path) as gpool:
            roll = gpool.run_grpo_batch(
                seed_groups,
                _make_logits_fn(ema_model),
                group_k=group_k,
                character=character,
                seed_rng=51000 + rd * 131,
                eps_macro=0.24 if rd <= 5 else 0.14,
                eps_combat=0.08 if rd <= 5 else 0.04,
            )
        r_sums = roll["summaries"]
        ra0 = summarize_runs([s for s in r_sums if s["ascension"] == 0], f"{run_tag.upper()} R{rd} GRPO-ROLLOUT A0")
        ra10 = summarize_runs([s for s in r_sums if s["ascension"] == 10], f"{run_tag.upper()} R{rd} GRPO-ROLLOUT A10")
        rsc, _, _ = score_eval_metrics(ra0, ra10, a10_mix=1.0, is_pure_a10=True)
        print(
            f"[GRPO R{rd} HARVEST DONE] {len(r_sums)} games in {time.perf_counter() - t_r:.1f}s | "
            f"Rollout A10_Score={rsc:.2f} (WR={ra10['win_rate_pct']}%, Boss1={ra10.get('boss1_pct', 0)}%, Act3={ra10['act3_pct']}%, Act2={ra10['act2_pct']}%) | "
            f"stats={roll['stats']}",
            flush=True,
        )

        model.load_state_dict(ema_model.state_dict())
        u_stats = grpo_head_only_update(
            model=model,
            init_model=init_model,
            packed_tr=roll["packed_transitions"],
            device=device,
            use_bf16=use_bf16,
            lr=cur_lr,
            epochs=grpo_epochs,
            batch_size=batch_size,
            clip_eps=clip_eps,
            kl_coef=kl_coef,
            ema_model=ema_model,
            ema_decay=ema_decay,
        )
        max_trunk_drift = max(
            float((v.detach().cpu() - trunk_ref[k]).abs().max().item())
            for k, v in ema_model.state_dict().items()
            if k in trunk_ref
        )
        print(f"[GRPO R{rd} UPDATE] {json.dumps(u_stats)} | trunk_drift={max_trunk_drift:.2e}", flush=True)
        del roll
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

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

        print(f"[GRPO Gating R{rd}] Pure-NN A10_Score={sc:.2f} (best={best_score:.2f} -> {status}) | {time.perf_counter() - t_ev:.1f}s", flush=True)
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"round": rd, "score": round(sc, 3), "status": status, "a0": sa0, "a10": sa10, "grpo": u_stats}) + "\n")

        save_v7_checkpoint(
            latest_ckpt,
            model,
            vocab,
            extra={"ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}, "round": rd, "best_score": best_score},
        )
        state_p.write_text(json.dumps({"last_round": rd, "last_iter": rd, "best_score": round(best_score, 3), "soup_entries": soup_entries}, indent=2), encoding="utf-8")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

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
                print(f"[GRPO MODEL SOUP top-{k_s}] Pure-NN A10_Score={sc_s:.2f} | sources={smeta['soup_sources']}", flush=True)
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
