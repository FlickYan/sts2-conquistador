"""Brain v8.02 Stage-1 Combat Arena + Strict No-SL Search Distillation Engine.

Inspired by StS-Apotheosis (Stage-1 single-combat training with frozen V_macro terminal bootstrap)
and AlphaZero-style search-to-greedy distillation, engineered cleanly for native `.NET 9` `Sts2Headless`:

  1. Stratified A10 Pre-Combat Snapshot Bank (`A10ArenaBank`):
     - Harvests real `map_select` `SerializableRun` saves right before entering high-pressure A10 rooms
       along with `(next_col, next_row)` so `load_save` -> `select_map_node` enters any fight with 0% bugs.
     - 5 laser-focused A10 buckets:
         `a10_act1_elite_boss` (15%), `a10_act2_hard_mob` (15%), `a10_act2_elite_boss` (30%),
         `a10_act3_combat` (15%), `a10_act3_boss` (25% — runs Act 3 Boss #1 -> Boss #2 Double Boss!).
  2. Fresh-Shuffle Twin-Snapshot Arena Rollouts (`ArenaMultiProcPool`):
     - Randomizes `rng.rngs.{shuffle, monster_ai, combat_card_generation, combat_targets}` per episode
       so the agent NEVER memorizes fixed shuffles, while giving Twin Pairs (`pair_gid > 0`) the EXACT
       same fresh combat shuffle to cancel RNG variance (100% pure combat skill gradient!).
     - Terminates immediately after the combat ends (or after Act 3 Boss #2 on A10 Double Boss!),
       evaluating frozen `V_macro(post_combat)` as the exact terminal bootstrap target for `W_combat`!
     - Optionally runs strict No-SL 1-turn Beam Search (`search_combat_turn_v7`) on `search_prob` of
       Boss/Elite turns in parallel across CPU workers to generate `search_probs` for KL distillation.
  3. Combat-Only PPO + Search Distillation (`arena_gpu_ppo_update` + `run_v8_combat_arena`):
     - Freezes `macro_actor` & `macro_critic` (`requires_grad=False`) -> guaranteed ZERO macro forgetting!
     - Updates `combat_actor` & `combat_critic` (plus gentle `0.25x` LR on shared entity trunk) via
       Hybrid `Muon + AdamW`, non-finite grad guard, step-level EMA (`0.996`), 200-game full-run A10
       strict No-SL gating (`best.pt` / `best_a10.pt`), Top-5 EMA FP64 Model Soup, and HF sync.
"""
from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .entity_model_v7 import (
    Sts2UnifiedEntityAgentV7,
    V7ForwardOut,
    load_v7_checkpoint,
    save_v7_checkpoint,
)
from .entity_obs import MAX_ACTIONS, encode_v4_obs, maybe_auto_step_trivial_reward
from .entity_vocab import EntityVocab
from .env import Sts2HeadlessEnv
from .hf_sync import sync_pull_init_ckpt, sync_pull_run_state, sync_push_run_state
from .metadata import GameMetadata
from .mp_pool import MultiProcSts2Pool, OBS_TENSOR_KEYS, _pack_obs_batch
from .muon import MuonOptimizer, select_muon_params
from .ppo_trainer import (
    FLOAT_KEYS,
    LONG_KEYS,
    detect_device,
    packed_np_to_torch_obs,
    summarize_runs,
)
from .v7_combat_search import run_v7_combat_beam_search
from .v7_trainer import average_v7_checkpoints, score_eval_metrics
from .v9_archetype_synth import (
    CORE_ENGINE_POWERS,
    compute_boss_explorer_bias,
    synthesize_archetype_boss_save,
)

A10_ARENA_BUCKETS = (
    "a10_act1_mob",
    "a10_act1_elite_boss",
    "a10_act2_hard_mob",
    "a10_act2_elite_boss",
    "a10_act3_combat",
    "a10_act3_boss",
)

DEFAULT_A10_ARENA_WEIGHTS: dict[str, float] = {
    "a10_act1_mob": 0.15,
    "a10_act1_elite_boss": 0.15,
    "a10_act2_hard_mob": 0.20,
    "a10_act2_elite_boss": 0.25,
    "a10_act3_combat": 0.15,
    "a10_act3_boss": 0.10,
}

DOUBLE_BOSS_A10_ARENA_WEIGHTS: dict[str, float] = {
    "a10_act1_mob": 0.05,
    "a10_act1_elite_boss": 0.05,
    "a10_act2_hard_mob": 0.10,
    "a10_act2_elite_boss": 0.25,
    "a10_act3_combat": 0.20,
    "a10_act3_boss": 0.35,
}

_FRESH_RNG_KEYS = (
    "shuffle",
    "monster_ai",
    "combat_card_generation",
    "combat_card_selection",
    "combat_targets",
    "combat_potion_generation",
)


def classify_a10_arena_bucket(act: int, row: int, room_type: str) -> str | None:
    """Map an A10 combat room entry `(act, map_row, room_type)` to its Arena bucket (or None if skipped)."""
    rt = str(room_type or "").lower()
    is_boss = "boss" in rt
    is_elite = "elite" in rt
    is_mon = "monster" in rt
    if act >= 3:
        if is_boss:
            return "a10_act3_boss"
        if is_elite or is_mon:
            return "a10_act3_combat"
        return None
    if act == 2:
        if is_boss or is_elite:
            return "a10_act2_elite_boss"
        if is_mon and row >= 4:
            return "a10_act2_hard_mob"
        return None
    if act == 1:
        if is_boss or is_elite:
            return "a10_act1_elite_boss"
        if is_mon:
            return "a10_act1_mob"
    return None


def randomize_save_combat_rng(save_json: str, seed_int: int) -> str:
    """Inject fresh xoshiro256** combat RNG state into a `SerializableRun` save (training-only anti-memorization)."""
    try:
        data = json.loads(save_json)
        rngs = (data.get("rng") or {}).get("rngs")
        if not isinstance(rngs, dict):
            return save_json
        r = random.Random(seed_int)
        for k in _FRESH_RNG_KEYS:
            slot = rngs.get(k)
            if isinstance(slot, dict) and "s0" in slot:
                slot["s0"] = r.getrandbits(63) | 1
                slot["s1"] = r.getrandbits(63) | 1
                slot["s2"] = r.getrandbits(63) | 1
                slot["s3"] = r.getrandbits(63) | 1
                slot["counter"] = 0
        return json.dumps(data, separators=(",", ":"))
    except Exception:
        return save_json


@dataclass
class ArenaSnapMeta:
    snap_id: str
    character: str
    ascension: int
    act: int
    row: int
    col: int
    room_type: str
    bucket: str
    hp_frac: float


class A10ArenaBank:
    """Stratified pool of pre-combat `(map_select save_json, next_col, next_row)` A10 snapshots."""

    def __init__(self, max_per_bucket: int = 800) -> None:
        self.max_per_bucket = int(max_per_bucket)
        self._buckets: dict[str, list[tuple[ArenaSnapMeta, str]]] = {b: [] for b in A10_ARENA_BUCKETS}
        self._seen: set[str] = set()

    def total_count(self) -> int:
        return sum(len(v) for v in self._buckets.values())

    def bucket_counts(self) -> dict[str, int]:
        return {b: len(self._buckets[b]) for b in A10_ARENA_BUCKETS}

    def add(
        self,
        save_json: str,
        character: str,
        ascension: int,
        act: int,
        col: int,
        row: int,
        room_type: str,
        hp_frac: float = 1.0,
    ) -> bool:
        bucket = classify_a10_arena_bucket(act, row, room_type)
        if bucket is None or not save_json or len(save_json) < 20:
            return False
        key_src = f"{save_json}|{col}|{row}".encode("utf-8")
        sid = hashlib.sha1(key_src).hexdigest()[:16]
        if sid in self._seen:
            return False
        meta = ArenaSnapMeta(
            snap_id=sid,
            character=str(character).upper(),
            ascension=int(ascension),
            act=int(act),
            row=int(row),
            col=int(col),
            room_type=str(room_type),
            bucket=bucket,
            hp_frac=round(float(hp_frac), 3),
        )
        arr = self._buckets[bucket]
        if len(arr) >= self.max_per_bucket:
            old_m, _ = arr.pop(0)
            self._seen.discard(old_m.snap_id)
        arr.append((meta, save_json))
        self._seen.add(sid)
        return True

    def sample(
        self,
        rng: random.Random,
        weights: dict[str, float] | None = None,
    ) -> tuple[ArenaSnapMeta, str] | None:
        wmap = weights or DEFAULT_A10_ARENA_WEIGHTS
        avail_b: list[str] = []
        avail_w: list[float] = []
        for b in A10_ARENA_BUCKETS:
            if self._buckets[b]:
                avail_b.append(b)
                avail_w.append(float(wmap.get(b, 0.1)))
        if not avail_b:
            return None
        if sum(avail_w) <= 0.0:
            avail_w = [1.0] * len(avail_b)
        chosen = rng.choices(avail_b, weights=avail_w, k=1)[0]
        return rng.choice(self._buckets[chosen])

    def save_archive(self, path: str | Path) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        with tarfile.open(p, "w:gz") as tf:
            for b in A10_ARENA_BUCKETS:
                for m, sv in self._buckets[b]:
                    rows.append(asdict(m))
                    raw = sv.encode("utf-8")
                    ti = tarfile.TarInfo(name=f"snaps/{m.snap_id}.json")
                    ti.size = len(raw)
                    tf.addfile(ti, io.BytesIO(raw))
            idx_raw = json.dumps(rows, ensure_ascii=True).encode("utf-8")
            ti_idx = tarfile.TarInfo(name="index.json")
            ti_idx.size = len(idx_raw)
            tf.addfile(ti_idx, io.BytesIO(idx_raw))
        return len(rows)

    @classmethod
    def load_archive(cls, path: str | Path, max_per_bucket: int = 800) -> "A10ArenaBank":
        bank = cls(max_per_bucket=max_per_bucket)
        p = Path(path)
        if not p.exists():
            return bank
        with tarfile.open(p, "r:gz") as tf:
            idx_f = tf.extractfile("index.json")
            if idx_f is None:
                return bank
            rows = json.loads(idx_f.read().decode("utf-8"))
            for row in rows:
                sf = tf.extractfile(f"snaps/{row['snap_id']}.json")
                if sf is None:
                    continue
                bank.add(
                    save_json=sf.read().decode("utf-8"),
                    character=row.get("character", "IRONCLAD"),
                    ascension=int(row.get("ascension", 10)),
                    act=int(row.get("act", 1)),
                    col=int(row.get("col", 0)),
                    row=int(row.get("row", 0)),
                    room_type=row.get("room_type", "Monster"),
                    hp_frac=float(row.get("hp_frac", 1.0)),
                )
        return bank


def _pack_arena_transitions(trs: list[dict[str, Any]]) -> dict[str, Any]:
    if not trs:
        return {}
    out: dict[str, Any] = {}
    for k in OBS_TENSOR_KEYS:
        dtype = np.bool_ if k == "act_mask" else (np.float32 if k in FLOAT_KEYS else np.int64)
        out[k] = np.asarray([t[k] for t in trs], dtype=dtype)
    out["a"] = np.asarray([t["a"] for t in trs], dtype=np.int64)
    out["logp"] = np.asarray([t["logp"] for t in trs], dtype=np.float32)
    out["adv"] = np.asarray([t["adv"] for t in trs], dtype=np.float32)
    out["ret"] = np.asarray([t["ret"] for t in trs], dtype=np.float32)
    out["hp_post"] = np.asarray([t["hp_post"] for t in trs], dtype=np.float32)
    out["hp_mask"] = np.asarray([t["hp_mask"] for t in trs], dtype=np.float32)
    out["search_probs"] = np.asarray([t["search_probs"] for t in trs], dtype=np.float32)
    out["search_mask"] = np.asarray([t["search_mask"] for t in trs], dtype=np.bool_)
    out["pair_gid"] = np.asarray([t["pair_gid"] for t in trs], dtype=np.int64)
    out["ep_ret"] = np.asarray([t["ep_ret"] for t in trs], dtype=np.float32)
    return out


def _pack_macro_cal(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    out: dict[str, Any] = {}
    for k in OBS_TENSOR_KEYS:
        dtype = np.bool_ if k == "act_mask" else (np.float32 if k in FLOAT_KEYS else np.int64)
        out[k] = np.asarray([r[k] for r in rows], dtype=dtype)
    out["y_win"] = np.asarray([r["y_win"] for r in rows], dtype=np.float32)
    out["ret_m"] = np.asarray([r["ret_m"] for r in rows], dtype=np.float32)
    return out


def _pack_rft_wins(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    out: dict[str, Any] = {}
    for k in OBS_TENSOR_KEYS:
        dtype = np.bool_ if k == "act_mask" else (np.float32 if k in FLOAT_KEYS else np.int64)
        out[k] = np.asarray([r[k] for r in rows], dtype=dtype)
    out["a"] = np.asarray([r["a"] for r in rows], dtype=np.int64)
    out["w"] = np.asarray([r["w"] for r in rows], dtype=np.float32)
    return out


class _ArenaSlot:
    __slots__ = (
        "env", "active", "mode", "job", "state", "steps", "errors",
        "entered_combat", "prev_total_fl", "prev_act", "prev_room_type", "boss1_cleared", "pots_used_b1",
        "ep_steps", "pending_obs", "need_post_v_eval", "post_macro_obs", "post_v_macro", "pre_macro_obs",
        "act_map", "act_map_act", "cur_coord", "tmp_save", "last_map_save", "last_map_fl",
        "harvested", "init_hp_frac", "init_potions", "repeat_key", "repeat_cnt",
    )

    def __init__(self, env: Sts2HeadlessEnv, worker_id: int, slot_id: int) -> None:
        self.env = env
        self.active = False
        self.mode = "arena"
        self.job: dict[str, Any] = {}
        self.state: dict[str, Any] = {}
        self.steps = 0
        self.errors = 0
        self.entered_combat = False
        self.prev_total_fl = 0
        self.prev_act = 1
        self.prev_room_type = "Monster"
        self.boss1_cleared = False
        self.pots_used_b1 = 0
        self.ep_steps: list[dict[str, Any]] = []
        self.pending_obs: dict[str, Any] | None = None
        self.need_post_v_eval = False
        self.post_macro_obs: dict[str, Any] | None = None
        self.post_v_macro: float | None = None
        self.pre_macro_obs: dict[str, Any] | None = None
        self.act_map: dict[str, Any] | None = None
        self.act_map_act = 0
        self.cur_coord: tuple[int, int] | None = None
        self.tmp_save = Path(tempfile.gettempdir()) / f"sts2_arena_{os.getpid()}_w{worker_id}_s{slot_id}.json"
        self.last_map_save: str | None = None
        self.last_map_fl = -1
        self.harvested: list[dict[str, Any]] = []
        self.init_hp_frac = 1.0
        self.init_potions = 0
        self.repeat_key: tuple[int, str] = (-1, "")
        self.repeat_cnt = 0


def _arena_worker_main(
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

    def _spawn(sid: int) -> _ArenaSlot:
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": True, "compact": True}
        if dll_path_str is not None:
            kw["dll_path"] = Path(dll_path_str)
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        return _ArenaSlot(env, worker_id, sid)

    slots = list(io_pool.map(_spawn, range(envs_per_worker)))

    def _respawn(sl: _ArenaSlot) -> None:
        try:
            sl.env.proc.kill()
            sl.env.proc.wait(timeout=2)
        except Exception:
            pass
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": True, "compact": True}
        if dll_path_str is not None:
            kw["dll_path"] = Path(dll_path_str)
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        sl.env = env
        sl.state = {"decision": "game_over", "victory": False, "act": 1, "floor": 0}
        sl.pending_obs = None
        sl.need_post_v_eval = False
        sl.errors += 1

    def _advance_harvest(sl: _ArenaSlot) -> None:
        try:
            while sl.active and sl.state.get("decision") != "game_over" and sl.steps < 2200:
                if sl.state.get("type") == "error":
                    sl.errors += 1
                    if sl.errors >= 5:
                        sl.pending_obs = None
                        return
                    sl.state = sl.env.step("leave_room" if sl.errors >= 2 else "proceed")
                    sl.steps += 1
                    continue
                ctx = sl.state.get("context") or {}
                cur_act = int(ctx.get("act", sl.state.get("act", 1)))
                cur_fl = int(ctx.get("floor", sl.state.get("floor", 0)))
                dec = str(sl.state.get("decision") or "other")

                if dec in ("event_choice", "shop", "rest_site"):
                    rkey = ((cur_act - 1) * 17 + cur_fl, dec)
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

                # Snapshot at map_select whenever any legal choice enters a target A10 Arena bucket!
                if dec == "map_select":
                    choices = sl.state.get("choices") or []
                    has_target = any(
                        classify_a10_arena_bucket(cur_act, int(ch.get("row", 0)), str(ch.get("type", ""))) is not None
                        for ch in choices
                    )
                    tfl = (cur_act - 1) * 17 + cur_fl
                    if has_target and tfl != sl.last_map_fl:
                        sl.last_map_fl = tfl
                        sv = sl.env.send({"cmd": "write_continue_save", "path": str(sl.tmp_save)})
                        if sv.get("success") and sl.tmp_save.exists():
                            try:
                                sv_txt = sl.tmp_save.read_text(encoding="utf-8")
                                p_st = sl.state.get("player") or {}
                                hpf = float(p_st.get("hp", 50)) / max(1.0, float(p_st.get("max_hp", 80)))
                                for ch in choices:
                                    r_i, c_i = int(ch.get("row", 0)), int(ch.get("col", 0))
                                    rt_i = str(ch.get("type", "Monster"))
                                    if classify_a10_arena_bucket(cur_act, r_i, rt_i) is not None:
                                        sl.harvested.append({
                                            "save_json": sv_txt,
                                            "character": sl.job["character"],
                                            "ascension": int(sl.job["ascension"]),
                                            "act": cur_act,
                                            "col": c_i,
                                            "row": r_i,
                                            "room_type": rt_i,
                                            "hp_frac": hpf,
                                        })
                            except Exception:
                                pass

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

    def _advance_arena(sl: _ArenaSlot) -> None:
        try:
            while sl.active and sl.state.get("decision") != "game_over" and sl.steps < 320:
                if sl.state.get("type") == "error":
                    sl.errors += 1
                    if sl.errors >= 4:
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
                # In Sts2Headless, `card_select` triggered inside combat (Armaments / Headbutt / Burning Pact / True Grit+
                # OR Turn-1 Gambling Chip right after `select_map_node`) omits `hand` and `in_combat`, so treat
                # `card_select` while `sl.entered_combat` OR right on room entry (`sl.steps == 1`) as STILL in combat!
                in_combat_now = (
                    (dec == "combat_play")
                    or ((sl.entered_combat or sl.steps == 1) and dec == "card_select")
                    or bool(sl.state.get("in_combat") or sl.state.get("hand"))
                )

                if sl.state.get("map"):
                    sl.act_map = sl.state.get("map")
                    sl.act_map_act = cur_act

                # Detect A10 Act-3 Boss #1 clear -> seamless Boss #2 continuation!
                if (
                    sl.entered_combat
                    and sl.job.get("ascension", 10) >= 10
                    and sl.prev_act >= 3
                    and cur_act >= 3
                    and cur_fl >= 14
                    and sl.prev_room_type == "Boss"
                    and not sl.boss1_cleared
                    and (cur_total_fl > sl.prev_total_fl or not in_combat_now)
                ):
                    sl.boss1_cleared = True
                    if sl.ep_steps:
                        # Boss #1 HP damage-control + counter-potion budgeting for Boss #2!
                        p_b1 = sl.state.get("player") or {}
                        hp_b1 = float(p_b1.get("hp", 0)) / max(1.0, float(p_b1.get("max_hp", 80)))
                        pots_b1 = len(p_b1.get("potions") or [])
                        sl.ep_steps[-1]["r"] += 4.0 + 4.0 * hp_b1 + 1.5 * min(pots_b1, 3)

                sl.prev_total_fl = max(sl.prev_total_fl, cur_total_fl)
                sl.prev_act = max(sl.prev_act, cur_act)

                if in_combat_now:
                    sl.entered_combat = True
                    sl.prev_room_type = cur_room
                    sl.pending_obs = encode_v4_obs(sl.state, meta, vocab, cached_map=sl.act_map, cur_coord=sl.cur_coord)
                    return

                # Exited combat ALIVE! Encode post-combat macro state for frozen V_macro bootstrap, then END episode!
                if sl.entered_combat:
                    sl.post_macro_obs = encode_v4_obs(sl.state, meta, vocab, cached_map=sl.act_map, cur_coord=sl.cur_coord)
                    sl.need_post_v_eval = True
                    sl.pending_obs = None
                    return

                # Haven't entered combat yet (unexpected non-combat node) -> abort cleanly
                sl.pending_obs = None
                return

            sl.pending_obs = None
        except Exception:
            _respawn(sl)

    def _start_slot(sl: _ArenaSlot, mode: str, job: dict[str, Any], diag: dict[str, Any] | None = None) -> None:
        sl.mode = mode
        sl.job = job
        sl.steps = 0
        sl.errors = 0
        sl.entered_combat = False
        sl.boss1_cleared = False
        sl.pots_used_b1 = 0
        sl.ep_steps = []
        sl.pending_obs = None
        sl.need_post_v_eval = False
        sl.post_macro_obs = None
        sl.post_v_macro = None
        sl.pre_macro_obs = None
        sl.act_map = None
        sl.act_map_act = 0
        sl.cur_coord = None
        sl.last_map_fl = -1
        sl.repeat_key = (-1, "")
        sl.repeat_cnt = 0
        try:
            if mode == "harvest":
                sl.state = sl.env.start_run(job["character"], int(job["ascension"]), job["seed"])
                sl.active = True
                _advance_harvest(sl)
            else:
                sv_json = randomize_save_combat_rng(job["save_json"], int(job["rng_seed"]))
                # Write save to RAM tmpfs file and pass `path` (avoids 64KB Linux stdin pipe stalls on Act 2/3 saves!)
                sl.tmp_save.write_text(sv_json, encoding="utf-8")
                st = sl.env.send({"cmd": "load_save", "path": str(sl.tmp_save), "lang": "en"}, timeout_s=45.0)
                if st.get("type") == "error":
                    if diag is not None:
                        diag["load_err"] = diag.get("load_err", 0) + 1
                        if "sample_err" not in diag:
                            diag["sample_err"] = f"load_err: {str(st.get('message'))[:140]}"
                    sl.state = {"decision": "game_over", "victory": False}
                    sl.active = True
                    sl.pending_obs = None
                    return
                p_st = st.get("player") or {}
                sl.init_hp_frac = float(p_st.get("hp", 50)) / max(1.0, float(p_st.get("max_hp", 80)))
                sl.init_potions = len(p_st.get("potions") or [])
                ctx = st.get("context") or {}
                sl.prev_act = int(ctx.get("act", job.get("act", 1)))
                sl.prev_total_fl = (sl.prev_act - 1) * 17 + int(ctx.get("floor", 0))
                sl.prev_room_type = str(job.get("room_type", "Monster"))
                sl.cur_coord = (int(job["col"]), int(job["row"]))
                if job.get("bucket") == "a10_act3_boss":
                    try:
                        sl.pre_macro_obs = encode_v4_obs(st, meta, vocab, cached_map=st.get("map"), cur_coord=sl.cur_coord)
                    except Exception:
                        sl.pre_macro_obs = None
                sl.state = sl.env.send(
                    {"cmd": "action", "action": "select_map_node", "args": {"col": int(job["col"]), "row": int(job["row"])}},
                    timeout_s=30.0,
                )
                if sl.state.get("type") == "error" and diag is not None:
                    diag["select_err"] = diag.get("select_err", 0) + 1
                    if "sample_err" not in diag:
                        diag["sample_err"] = f"select_err({job.get('bucket')}): {str(sl.state.get('message'))[:140]}"
                sl.steps += 1
                sl.active = True
                _advance_arena(sl)
                if not sl.entered_combat and diag is not None and sl.state.get("type") != "error":
                    diag["not_combat"] = diag.get("not_combat", 0) + 1
                    if "sample_err" not in diag:
                        diag["sample_err"] = f"not_combat({job.get('bucket')}): dec={sl.state.get('decision')}"
        except Exception as exc:
            if diag is not None:
                diag["exc_respawn"] = diag.get("exc_respawn", 0) + 1
                if "sample_err" not in diag:
                    diag["sample_err"] = f"exc({type(exc).__name__}): {str(exc)[:140]}"
            _respawn(sl)
            sl.active = True

    conn.send(("ready", worker_id))

    try:
        while True:
            msg = conn.recv()
            cmd_type = msg[0]
            if cmd_type == "shutdown":
                break
            if cmd_type not in ("harvest", "arena"):
                continue

            if cmd_type == "harvest":
                _, jobs, seed_rng = msg
                job_iter = iter(jobs)
                for sl in slots:
                    sl.harvested = []
                init_t = []
                for sl in slots:
                    jb = next(job_iter, None)
                    if jb is not None:
                        init_t.append((sl, jb))
                    else:
                        sl.active = False
                if init_t:
                    list(io_pool.map(lambda t: _start_slot(t[0], "harvest", t[1]), init_t))

                while True:
                    done_s = [sl for sl in slots if sl.active and sl.pending_obs is None]
                    refills = []
                    for sl in done_s:
                        jb = next(job_iter, None)
                        if jb is not None:
                            refills.append((sl, jb))
                        else:
                            sl.active = False
                    if refills:
                        list(io_pool.map(lambda t: _start_slot(t[0], "harvest", t[1]), refills))
                    ready = [sl for sl in slots if sl.active and sl.pending_obs is not None]
                    if not ready:
                        if not any(sl.active for sl in slots):
                            break
                        continue
                    obs_list = [sl.pending_obs for sl in ready]  # type: ignore[misc]
                    conn.send(("obs", worker_id, _pack_obs_batch(obs_list), len(obs_list)))
                    _, aids, _, _ = conn.recv()
                    step_t = []
                    for sl, obs, aid in zip(ready, obs_list, aids):
                        assert obs is not None
                        c_s, a_s = obs["act_payloads"][aid]
                        step_t.append((sl, c_s, a_s))

                    def _sh(t: Any) -> None:
                        sl, c_s, a_s = t
                        try:
                            if c_s == "select_map_node" and a_s and "col" in a_s:
                                sl.cur_coord = (int(a_s["col"]), int(a_s["row"]))
                            sl.state = sl.env.step(c_s, a_s)
                            sl.steps += 1
                            _advance_harvest(sl)
                        except Exception:
                            _respawn(sl)

                    list(io_pool.map(_sh, step_t))

                all_snaps = [x for sl in slots for x in sl.harvested]
                conn.send(("done_harvest", worker_id, all_snaps))
                continue

            # --- Arena Single-Combat Rollout Mode ---
            _, jobs, search_prob, search_beam, search_k_worlds, seed_rng = msg
            rng = random.Random(seed_rng)
            job_iter = iter(jobs)
            summaries: list[dict[str, Any]] = []
            transitions: list[dict[str, Any]] = []
            macro_cal_rows: list[dict[str, Any]] = []
            rft_win_rows: list[dict[str, Any]] = []
            diag: dict[str, Any] = {"jobs": len(jobs), "load_err": 0, "select_err": 0, "not_combat": 0, "exc_respawn": 0}

            init_t = []
            for sl in slots:
                jb = next(job_iter, None)
                if jb is not None:
                    init_t.append((sl, jb))
                else:
                    sl.active = False
            if init_t:
                list(io_pool.map(lambda t: _start_slot(t[0], "arena", t[1], diag), init_t))

            while True:
                # 1. Batch-evaluate frozen V_macro(post_combat) for any slot that just survived a fight!
                v_slots = [sl for sl in slots if sl.active and sl.need_post_v_eval and sl.post_macro_obs is not None]
                if v_slots:
                    v_obs = [sl.post_macro_obs for sl in v_slots]  # type: ignore[misc]
                    conn.send(("v_macro", worker_id, _pack_obs_batch(v_obs), len(v_obs)))
                    _, v_vals = conn.recv()
                    for sl, vv in zip(v_slots, v_vals):
                        sl.post_v_macro = float(vv)
                        sl.need_post_v_eval = False

                # 2. Finalize finished Arena fights and compute exact Combat GAE bootstrapped to V_macro(post_combat)
                done_s = [sl for sl in slots if sl.active and sl.pending_obs is None and not sl.need_post_v_eval]
                refills = []
                for sl in done_s:
                    dec_end = str(sl.state.get("decision") or "")
                    victory_run = bool(sl.state.get("victory", False))
                    died = (dec_end == "game_over") and (not victory_run)
                    survived = sl.entered_combat and (not died)
                    p_end = sl.state.get("player") or {}
                    end_hp_frac = 0.0 if died else float(p_end.get("hp", 0)) / max(1.0, float(p_end.get("max_hp", 80)))
                    hp_lost_frac = max(0.0, sl.init_hp_frac - end_hp_frac)

                    if sl.entered_combat and sl.ep_steps:
                        n_ep = len(sl.ep_steps)
                        rt_low = str(sl.job.get("room_type", "")).lower()
                        is_boss = "boss" in rt_low
                        is_elite = "elite" in rt_low
                        if victory_run:
                            sl.ep_steps[-1]["r"] += 20.0
                            v_boot = 0.0
                        elif died:
                            if sl.boss1_cleared:
                                # Already rewarded on Boss #1 exit for HP + saved potions; small Boss #2 death penalty pushes toward +20 Win!
                                sl.ep_steps[-1]["r"] += -1.0
                            else:
                                sl.ep_steps[-1]["r"] += -2.0 if is_boss else -1.5
                            v_boot = 0.0
                        else:
                            # Survived single combat! Bootstrap directly to frozen V_macro(post_combat)
                            # + clear milestone credit + HP preservation + non-Boss potion conservation penalty!
                            clear_bonus = 2.0 if is_boss else (1.0 if is_elite else 0.6)
                            end_pots = len(p_end.get("potions") or [])
                            pots_used = max(0, int(sl.init_potions) - end_pots)
                            pot_pen = 0.0 if (is_boss and sl.prev_act >= 3) else (0.35 * pots_used)
                            sl.ep_steps[-1]["r"] += clear_bonus - 1.5 * hp_lost_frac - pot_pen
                            v_boot = float(sl.post_v_macro if sl.post_v_macro is not None else 0.0)

                        # Standard bounded single-combat GAE (gamma=0.996, lam=0.95) with terminal bootstrap `v_boot`
                        gamma_c, lam_c = 0.996, 0.95
                        gae = 0.0
                        advs = [0.0] * n_ep
                        rets = [0.0] * n_ep
                        for ti in range(n_ep - 1, -1, -1):
                            nv = v_boot if ti == n_ep - 1 else float(sl.ep_steps[ti + 1]["v"])
                            delta = float(sl.ep_steps[ti]["r"]) + gamma_c * nv - float(sl.ep_steps[ti]["v"])
                            gae = delta + gamma_c * lam_c * gae
                            advs[ti] = gae
                            rets[ti] = gae + float(sl.ep_steps[ti]["v"])

                        ep_ret_total = float(sum(t["r"] for t in sl.ep_steps)) + v_boot
                        pgid = int(sl.job.get("pair_gid", 0))
                        for t, adv, ret in zip(sl.ep_steps, advs, rets):
                            t["adv"] = adv
                            t["ret"] = ret
                            t["hp_post"] = end_hp_frac
                            t["hp_mask"] = 1.0
                            t["pair_gid"] = pgid
                            t["ep_ret"] = ep_ret_total
                        is_exp_job = bool(sl.job.get("is_explorer", False))
                        if not is_exp_job:
                            transitions.extend(sl.ep_steps)

                        # Positive-Outcome Winning-Boss RFT Buffer (from BOTH Explorer & On-Policy!):
                        # ONLY verified engine victories (Double-Boss WIN or healthy Boss #1 clear with >=1 potion)
                        # teach combat_actor to play high-cost scaling Powers & budget potions!
                        end_pots_cnt = len(p_end.get("potions") or [])
                        if sl.job.get("bucket") == "a10_act3_boss" and (
                            victory_run or (sl.boss1_cleared and end_hp_frac >= 0.45 and end_pots_cnt >= 1)
                        ):
                            for st_r in sl.ep_steps:
                                if float(st_r["g_num"][22]) < 0.5:
                                    continue
                                tag_r = st_r.get("rft_tag", "")
                                if victory_run:
                                    w_r = 3.5 if tag_r == "power" else (2.5 if tag_r == "bodyslam" else (2.0 if tag_r == "pot_b2" else 1.5))
                                else:
                                    w_r = 1.5 if tag_r == "power" else 0.5
                                rrec = {k: st_r[k] for k in OBS_TENSOR_KEYS}
                                rrec["a"] = st_r["a"]
                                rrec["w"] = w_r
                                rft_win_rows.append(rrec)

                        if sl.pre_macro_obs is not None and sl.job.get("bucket") == "a10_act3_boss":
                            mrec = {k: sl.pre_macro_obs[k] for k in OBS_TENSOR_KEYS}
                            mrec["y_win"] = 1.0 if victory_run else (0.25 if sl.boss1_cleared else 0.0)
                            mrec["ret_m"] = 12.0 if victory_run else (3.0 if sl.boss1_cleared else -2.0)
                            macro_cal_rows.append(mrec)

                        summaries.append({
                            "bucket": sl.job.get("bucket", "other"),
                            "is_synth": bool(sl.job.get("is_synth", False)),
                            "is_explorer": is_exp_job,
                            "survived": survived,
                            "victory_run": victory_run,
                            "boss1_cleared": sl.boss1_cleared,
                            "hp_lost_frac": round(hp_lost_frac, 4),
                            "end_hp_frac": round(end_hp_frac, 4),
                            "steps": n_ep,
                        })

                    jb = next(job_iter, None)
                    if jb is not None:
                        refills.append((sl, jb))
                    else:
                        sl.active = False

                if refills:
                    list(io_pool.map(lambda t: _start_slot(t[0], "arena", t[1], diag), refills))

                ready = [sl for sl in slots if sl.active and sl.pending_obs is not None]
                if not ready:
                    if not any(sl.active for sl in slots):
                        break
                    continue

                obs_list = [sl.pending_obs for sl in ready]  # type: ignore[misc]
                exp_biases = np.zeros((len(ready), MAX_ACTIONS), dtype=np.float32)
                for ri, (sl, obs) in enumerate(zip(ready, obs_list)):
                    if sl.job.get("is_explorer") and obs is not None:
                        exp_biases[ri] = compute_boss_explorer_bias(
                            sl.state, obs["act_payloads"], sl.boss1_cleared, sl.pots_used_b1, max_actions=MAX_ACTIONS
                        )
                conn.send(("obs", worker_id, _pack_obs_batch(obs_list), len(obs_list), exp_biases))
                _, aids, logps, vals, probs_list = conn.recv()

                step_t = []
                for sl, obs, aid, logp, val, pi_probs in zip(ready, obs_list, aids, logps, vals, probs_list):
                    assert obs is not None
                    cmd, act_args = obs["act_payloads"][aid]
                    rft_tag = ""
                    if obs.get("decision") == "combat_play":
                        if cmd == "use_potion":
                            if not sl.boss1_cleared:
                                sl.pots_used_b1 += 1
                            else:
                                rft_tag = "pot_b2"
                        elif cmd == "play_card":
                            hand_now = sl.state.get("hand") or []
                            ci_now = int((act_args or {}).get("card_index", -1))
                            if 0 <= ci_now < len(hand_now):
                                cid_now = str(hand_now[ci_now].get("id", ""))
                                if cid_now in CORE_ENGINE_POWERS or cid_now == "CARD.CORRUPTION":
                                    rft_tag = "power"
                                elif cid_now == "CARD.BODY_SLAM":
                                    rft_tag = "bodyslam"
                    r_step = 0.0
                    if cmd == "end_turn" and obs["act_feats"][aid][1] > 0.5:
                        p_rels = {str(r.get("id") or "").upper() for r in ((sl.state.get("player") or {}).get("relics") or [])}
                        if not any(("PAELS_EYE" in rid or "PAELS_TEARS" in rid) for rid in p_rels):
                            r_step = -0.015

                    # Strict Lethal-Only No-SL Combat Beam Search Distillation Teacher (parallel on CPU workers!):
                    # ONLY distill 100% mathematically verified missed exact lethals so shallow 1-turn heuristics
                    # NEVER overwrite multi-turn scaling / Demon Form / Barricade / Exhaust / Boss-2 lines!
                    s_probs = [0.0] * MAX_ACTIONS
                    s_mask = False
                    if (
                        search_prob > 0.0
                        and obs.get("decision") == "combat_play"
                        and len(obs["act_payloads"]) >= 2
                        and rng.random() < search_prob
                    ):
                        try:
                            sres = run_v7_combat_beam_search(
                                state=sl.state,
                                meta=meta,
                                vocab=vocab,
                                prior_probs=pi_probs,
                                beam_width=search_beam,
                                max_depth=6,
                                k_worlds=search_k_worlds,
                                seed=rng.randint(0, 1 << 30),
                                obs=obs,
                            )
                            if sres.nodes_expanded > 0 and sres.found_lethal and sres.best_action_idx != aid:
                                n_leg = len(obs["act_payloads"])
                                eps_m = 0.05 / max(1, n_leg)
                                for li in range(min(n_leg, MAX_ACTIONS)):
                                    s_probs[li] = eps_m
                                if 0 <= sres.best_action_idx < MAX_ACTIONS:
                                    s_probs[sres.best_action_idx] += 0.95
                                s_mask = True
                        except Exception:
                            pass

                    rec = {k: obs[k] for k in OBS_TENSOR_KEYS}
                    rec["a"] = aid
                    rec["logp"] = logp
                    rec["v"] = val
                    rec["r"] = r_step
                    rec["rft_tag"] = rft_tag
                    rec["search_probs"] = s_probs
                    rec["search_mask"] = s_mask
                    sl.ep_steps.append(rec)
                    step_t.append((sl, cmd, act_args))

                def _sa(t: Any) -> None:
                    sl, c_s, a_s = t
                    try:
                        sl.state = sl.env.step(c_s, a_s)
                        sl.steps += 1
                        _advance_arena(sl)
                    except Exception:
                        _respawn(sl)

                list(io_pool.map(_sa, step_t))

            conn.send((
                "done_arena",
                worker_id,
                summaries,
                _pack_arena_transitions(transitions),
                diag,
                _pack_macro_cal(macro_cal_rows),
                _pack_rft_wins(rft_win_rows),
            ))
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


class ArenaMultiProcPool:
    """Multi-process GIL-free pool dedicated to A10 Snapshot Harvesting & Single-Combat Arena Rollouts."""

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

    def __enter__(self) -> "ArenaMultiProcPool":
        ctx = mp.get_context("spawn")
        vdict = self.vocab.to_dict()
        dll_str = str(self.dll_path) if self.dll_path is not None else None
        meta_str = str(self.meta.path)
        for wid in range(self.num_workers):
            pc, cc = ctx.Pipe(duplex=True)
            p = ctx.Process(
                target=_arena_worker_main,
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

    def harvest_snapshots(
        self,
        jobs: list[dict[str, Any]],
        gpu_act_fn: Callable[[dict[str, Any]], tuple[list[int], list[float], list[float], list[list[float]]]],
        seed_rng: int = 101,
    ) -> list[dict[str, Any]]:
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(self.num_workers)]
        for i, jb in enumerate(jobs):
            buckets[i % self.num_workers].append(jb)
        for wid, c in enumerate(self._conns):
            c.send(("harvest", buckets[wid], seed_rng + wid * 1009))

        active = set(range(self.num_workers))
        snaps: list[dict[str, Any]] = []
        while active:
            ready_conns = mp.connection.wait([self._conns[w] for w in active], timeout=0.05)
            pending_obs = []
            for c in ready_conns:
                msg = c.recv()
                if msg[0] == "obs":
                    pending_obs.append((msg[1], msg[2], msg[3]))
                elif msg[0] == "done_harvest":
                    active.discard(msg[1])
                    snaps.extend(msg[2])
            if pending_obs:
                merged = {k: np.concatenate([p[1][k] for p in pending_obs], axis=0) for k in OBS_TENSOR_KEYS}
                aids, logps, vals, _ = gpu_act_fn(merged)
                off = 0
                for wid, _, cnt in pending_obs:
                    self._conns[wid].send(("act", aids[off : off + cnt], logps[off : off + cnt], vals[off : off + cnt]))
                    off += cnt
        return snaps

    def run_arena_batch(
        self,
        jobs: list[dict[str, Any]],
        gpu_act_fn: Callable[[dict[str, Any]], tuple[list[int], list[float], list[float], list[list[float]]]],
        gpu_vmacro_fn: Callable[[dict[str, Any]], list[float]],
        search_prob: float = 0.20,
        search_beam: int = 6,
        search_k_worlds: int = 4,
        seed_rng: int = 202,
    ) -> dict[str, Any]:
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(self.num_workers)]
        for i, jb in enumerate(jobs):
            buckets[i % self.num_workers].append(jb)
        for wid, c in enumerate(self._conns):
            c.send(("arena", buckets[wid], search_prob, search_beam, search_k_worlds, seed_rng + wid * 1009))

        active = set(range(self.num_workers))
        summaries: list[dict[str, Any]] = []
        tr_chunks: list[dict[str, Any]] = []
        mcal_chunks: list[dict[str, Any]] = []
        rft_chunks: list[dict[str, Any]] = []
        diag_agg: dict[str, Any] = {"jobs": 0, "load_err": 0, "select_err": 0, "not_combat": 0, "exc_respawn": 0}
        while active:
            ready_conns = mp.connection.wait([self._conns[w] for w in active], timeout=0.05)
            pending_obs = []
            pending_vm = []
            for c in ready_conns:
                msg = c.recv()
                if msg[0] == "obs":
                    eb = msg[4] if len(msg) >= 5 else None
                    pending_obs.append((msg[1], msg[2], msg[3], eb))
                elif msg[0] == "v_macro":
                    pending_vm.append((msg[1], msg[2], msg[3]))
                elif msg[0] == "done_arena":
                    active.discard(msg[1])
                    summaries.extend(msg[2])
                    if msg[3]:
                        tr_chunks.append(msg[3])
                    if len(msg) >= 5 and isinstance(msg[4], dict):
                        wd = msg[4]
                        for dk in ("jobs", "load_err", "select_err", "not_combat", "exc_respawn"):
                            diag_agg[dk] += int(wd.get(dk, 0))
                        if "sample_err" in wd and "sample_err" not in diag_agg:
                            diag_agg["sample_err"] = wd["sample_err"]
                    if len(msg) >= 6 and msg[5]:
                        mcal_chunks.append(msg[5])
                    if len(msg) >= 7 and msg[6]:
                        rft_chunks.append(msg[6])
            if pending_vm:
                merged_v = {k: np.concatenate([p[1][k] for p in pending_vm], axis=0) for k in OBS_TENSOR_KEYS}
                v_all = gpu_vmacro_fn(merged_v)
                off = 0
                for wid, _, cnt in pending_vm:
                    self._conns[wid].send(("vm", v_all[off : off + cnt]))
                    off += cnt
            if pending_obs:
                merged = {k: np.concatenate([p[1][k] for p in pending_obs], axis=0) for k in OBS_TENSOR_KEYS}
                if any(p[3] is not None for p in pending_obs):
                    merged["exp_bias"] = np.concatenate(
                        [p[3] if p[3] is not None else np.zeros((p[2], MAX_ACTIONS), dtype=np.float32) for p in pending_obs],
                        axis=0,
                    )
                aids, logps, vals, probs = gpu_act_fn(merged)
                off = 0
                for wid, _, cnt, _ in pending_obs:
                    self._conns[wid].send(
                        ("act", aids[off : off + cnt], logps[off : off + cnt], vals[off : off + cnt], probs[off : off + cnt])
                    )
                    off += cnt

        packed: dict[str, Any] = {}
        if tr_chunks:
            for k in tr_chunks[0]:
                packed[k] = np.concatenate([c[k] for c in tr_chunks], axis=0)
            # Twin-Snapshot GRPO Advantage Blending (pure combat skill signal!)
            if "pair_gid" in packed and "ep_ret" in packed:
                pgids = packed["pair_gid"]
                erets = packed["ep_ret"]
                gid_vals: dict[int, list[float]] = {}
                for i in range(len(pgids)):
                    g = int(pgids[i])
                    if g > 0:
                        gid_vals.setdefault(g, []).append(float(erets[i]))
                # Compute distinct twin episode means (2 episodes per pair_gid)
                gid_mean: dict[int, float] = {}
                for g, vs in gid_vals.items():
                    uniq = sorted(set(vs))
                    if len(uniq) >= 2:
                        gid_mean[g] = 0.5 * (uniq[0] + uniq[-1])
                if gid_mean:
                    adv = packed["adv"].copy()
                    for i in range(len(pgids)):
                        g = int(pgids[i])
                        if g in gid_mean:
                            adv[i] = 0.70 * adv[i] + 0.30 * (float(erets[i]) - gid_mean[g])
                    packed["adv"] = adv

        packed_mcal: dict[str, Any] = {}
        if mcal_chunks:
            for k in mcal_chunks[0]:
                packed_mcal[k] = np.concatenate([c[k] for c in mcal_chunks], axis=0)
        packed_rft: dict[str, Any] = {}
        if rft_chunks:
            for k in rft_chunks[0]:
                packed_rft[k] = np.concatenate([c[k] for c in rft_chunks], axis=0)
        return {
            "summaries": summaries,
            "packed_transitions": packed,
            "packed_macro_cal": packed_mcal,
            "packed_rft": packed_rft,
            "diag": diag_agg,
        }


def freeze_macro_heads(
    model: Sts2UnifiedEntityAgentV7,
    freeze_trunk: bool = True,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Freeze `macro_actor`, `macro_critic`, and (by default) the shared entity trunk so macro outputs are 100% bit-exact invariant!"""
    combat_params: list[nn.Parameter] = []
    trunk_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if name.startswith("combat_actor.") or name.startswith("combat_critic.") or name.startswith("aux_hp_head."):
            p.requires_grad_(True)
            combat_params.append(p)
        elif freeze_trunk or name.startswith("macro_actor.") or name.startswith("macro_critic.") or name.startswith("aux_head."):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            trunk_params.append(p)
    return combat_params, trunk_params


def unfreeze_all_params(model: Sts2UnifiedEntityAgentV7) -> None:
    for p in model.parameters():
        p.requires_grad_(True)


def arena_gpu_ppo_update(
    model: Sts2UnifiedEntityAgentV7,
    packed_tr: dict[str, Any],
    device: Any,
    use_bf16: bool = True,
    lr: float = 2.0e-5,
    trunk_lr_scale: float = 0.10,
    epochs: int = 2,
    batch_size: int = 512,
    clip_eps: float = 0.16,
    target_kl: float = 0.025,
    combat_target_ent: float = 0.35,
    combat_ent_weight: float = 0.04,
    kl_coef: float = 0.05,
    search_kl_coef: float = 0.10,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.996,
    optimizer_type: str = "muon",
) -> dict[str, Any]:
    """Combat-Only Decoupled PPO + Strict No-SL Search KL Distillation (macro heads strictly frozen!)."""
    t0 = time.perf_counter()
    if not packed_tr or "g_num" not in packed_tr or int(packed_tr["g_num"].shape[0]) == 0:
        return {"steps": 0, "epochs_done": 0, "kl_stopped": False}

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    combat_params, trunk_params = freeze_macro_heads(model)
    try:
        data = {k: torch.from_numpy(v) for k, v in packed_tr.items()}
        n = int(data["g_num"].shape[0])
        adv = data["adv"].float().clone()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        data["adv"] = adv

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

        # Precompute frozen ref_logits in float32 once (zero fp16 -inf NaN risk)
        ref_logits_all = None
        if kl_coef > 0.0:
            model.eval()
            inf_bs = max(batch_size * 2, 512)
            chunks = []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                for i in range(0, n, inf_bs):
                    idx_c = torch.arange(i, min(i + inf_bs, n), device=device if stage_on_gpu else None)
                    rl, _, _ = model(_slice(idx_c))
                    chunks.append(rl.float())
            ref_logits_all = torch.cat(chunks, dim=0)

        model.train()
        muon_opt: MuonOptimizer | None = None
        muon_ids: set[int] = set()
        if optimizer_type == "muon":
            # Apply Muon strictly to combat-exclusive 2D hidden weights (NEVER overwrite shared trunk or macro heads!)
            combat_ids = {id(p) for p in combat_params}
            muon_items = [(nm, p, k) for nm, p, k in select_muon_params(model) if p.requires_grad and id(p) in combat_ids]
            if muon_items:
                muon_opt = MuonOptimizer(muon_items, lr=lr, momentum=0.95, nesterov=True, ns_steps=5, rms=0.2, weight_decay=1e-4)
                muon_ids = muon_opt.param_ids

        adam_groups = []
        c_adam = [p for p in combat_params if id(p) not in muon_ids]
        t_adam = [p for p in trunk_params if id(p) not in muon_ids]
        if c_adam:
            adam_groups.append({"params": c_adam, "lr": lr})
        if t_adam:
            adam_groups.append({"params": t_adam, "lr": lr * trunk_lr_scale})
        if not adam_groups:
            adam_groups.append({"params": [p for p in model.parameters() if p.requires_grad], "lr": lr})
        try:
            opt = torch.optim.AdamW(adam_groups, weight_decay=1e-4, fused=(device.type == "cuda"))
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(adam_groups, weight_decay=1e-4)

        huber_none = nn.SmoothL1Loss(reduction="none")
        mse_none = nn.MSELoss(reduction="none")
        zero_t = torch.tensor(0.0, device=device)
        tgt_ent_t = torch.tensor(combat_target_ent, device=device)
        ema_params = list(ema_model.parameters()) if ema_model is not None else []
        src_params = list(model.parameters()) if ema_model is not None else []
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        last_vals = [0.0] * 7
        ep_done = 0
        kl_stopped = False
        nb_copy = (device.type == "cuda") and (not stage_on_gpu)
        n_search_total = int(data["search_mask"].sum().item()) if "search_mask" in data else 0

        for ep in range(epochs):
            perm = torch.randperm(n, device=device if stage_on_gpu else None)
            acc = torch.zeros(7, dtype=torch.float32, device=device)
            nb = 0
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                batch = _slice(idx)
                if stage_on_gpu:
                    ba = data["a"][idx].long()
                    bold = data["logp"][idx].float()
                    badv = data["adv"][idx].float()
                    bret = data["ret"][idx].float()
                    bhp = data["hp_post"][idx].float()
                    bs_probs = data["search_probs"][idx].float()
                    bs_mask = data["search_mask"][idx].float()
                else:
                    ba = data["a"][idx].to(device, dtype=torch.long, non_blocking=nb_copy)
                    bold = data["logp"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                    badv = data["adv"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                    bret = data["ret"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                    bhp = data["hp_post"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                    bs_probs = data["search_probs"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)
                    bs_mask = data["search_mask"][idx].to(device, dtype=torch.float32, non_blocking=nb_copy)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out: V7ForwardOut = model(batch, return_v7=True)
                    logits_f = out.logits.float()
                    w_c_f = out.w_combat.float()
                    hp_f = out.hp_logit.float()

                    dist = Categorical(logits=logits_f)
                    new_logp = dist.log_prob(ba)
                    log_ratio = (new_logp - bold).clamp(-8.0, 8.0)
                    ratio = torch.exp(log_ratio)
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    surr = -torch.min(ratio * badv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv)
                    pi_loss = surr.mean()
                    v_loss = huber_none(w_c_f, bret).mean()
                    hp_loss = mse_none(torch.sigmoid(hp_f), bhp).mean()

                    n_legal = batch["act_mask"].float().sum(dim=-1)
                    has_ch = (n_legal > 1.5).float()
                    ch_cnt = has_ch.sum()
                    c_ent = torch.where(ch_cnt > 0.5, (dist.entropy() * has_ch).sum() / ch_cnt.clamp(min=1.0), tgt_ent_t)
                    ent_pen = combat_ent_weight * ((c_ent - combat_target_ent) ** 2)

                    log_p_all = torch.log_softmax(logits_f, dim=-1)
                    if ref_logits_all is not None:
                        ref_f = ref_logits_all[idx].float()
                        ref_p = torch.softmax(ref_f, dim=-1)
                        kl_terms = torch.where(
                            batch["act_mask"],
                            ref_p * (torch.log_softmax(ref_f, dim=-1) - log_p_all),
                            torch.zeros_like(ref_p),
                        )
                        kl_pen = kl_terms.sum(dim=-1).mean()
                    else:
                        kl_pen = zero_t

                    # Strict Lethal-Only No-SL Search-to-Greedy KL Distillation (normalized by batch size so 2 rare
                    # search samples in a 512-step minibatch never get 256x amplified over PPO!)
                    if search_kl_coef > 0.0:
                        s_ce = -torch.where(batch["act_mask"], bs_probs * log_p_all, torch.zeros_like(bs_probs)).sum(dim=-1)
                        search_loss = (s_ce * bs_mask).sum() / float(max(1, len(ba)))
                    else:
                        search_loss = zero_t

                    loss = (
                        pi_loss
                        + 0.5 * v_loss
                        + 0.15 * hp_loss
                        + ent_pen
                        + kl_coef * kl_pen
                        + search_kl_coef * search_loss
                    )

                opt.zero_grad(set_to_none=True)
                if muon_opt is not None:
                    for _nm, mp_p, _k in muon_opt.items:
                        mp_p.grad = None
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, 1.0)
                ok = torch.isfinite(grad_norm)
                if muon_opt is not None:
                    muon_opt.step(ok)
                if bool(ok.item()):
                    opt.step()
                    if ema_params:
                        with torch.no_grad():
                            torch._foreach_lerp_(ema_params, src_params, 1.0 - ema_decay)
                else:
                    opt.zero_grad(set_to_none=True)

                with torch.no_grad():
                    acc[0] += pi_loss.detach()
                    acc[1] += v_loss.detach()
                    acc[2] += hp_loss.detach()
                    acc[3] += c_ent.detach()
                    acc[4] += kl_pen.detach()
                    acc[5] += approx_kl.detach()
                    acc[6] += search_loss.detach()
                nb += 1

                if nb >= 10 and (nb % 8 == 0) and (float(acc[5].item()) / nb) > 1.5 * target_kl:
                    kl_stopped = True
                    break

            ep_done = ep + 1
            last_vals = (acc / max(1, nb)).cpu().tolist()
            if kl_stopped or last_vals[5] > 1.2 * target_kl:
                kl_stopped = True
                break

        model.eval()
        return {
            "steps": n,
            "search_steps": n_search_total,
            "epochs_done": ep_done,
            "kl_stopped": kl_stopped,
            "pi_c": round(last_vals[0], 4),
            "v_c": round(last_vals[1], 4),
            "hp_loss": round(last_vals[2], 4),
            "combat_ent": round(last_vals[3], 4),
            "approx_kl": round(last_vals[5], 4),
            "search_kl": round(last_vals[6], 4),
            "lr": round(lr, 7),
            "gpu_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        unfreeze_all_params(model)


def calibrate_vmacro_preboss(
    model: Sts2UnifiedEntityAgentV7,
    packed_mcal: dict[str, Any],
    device: Any,
    use_bf16: bool = True,
    lr: float = 8.0e-5,
    epochs: int = 3,
    batch_size: int = 128,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.96,
) -> dict[str, Any]:
    """Calibrate ONLY `macro_critic` & `aux_head` on pre-Boss (deck/relic/potion) -> Double-Boss outcomes.

    Strictly freezes `state_encoder` (shared trunk), `macro_actor`, and `combat_actor` (0.0e+00 drift!).
    """
    if not packed_mcal or "g_num" not in packed_mcal or int(packed_mcal["g_num"].shape[0]) == 0:
        return {"mcal_n": 0}
    m_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        is_mc = name.startswith("macro_critic.") or name.startswith("aux_head.")
        p.requires_grad_(is_mc)
        if is_mc:
            m_params.append(p)
    try:
        data = {k: torch.from_numpy(v) for k, v in packed_mcal.items()}
        n = int(data["g_num"].shape[0])
        opt = torch.optim.AdamW(m_params, lr=lr, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss()
        huber = nn.SmoothL1Loss()
        model.eval()
        model.macro_critic.train()
        model.aux_head.train()
        ema_mc = [p for nm, p in (ema_model.named_parameters() if ema_model is not None else []) if nm.startswith("macro_critic.") or nm.startswith("aux_head.")]
        v_acc = w_acc = 0.0
        nb = 0
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                b: dict[str, Any] = {}
                for k in FLOAT_KEYS:
                    b[k] = data[k][idx].to(device, dtype=torch.float32)
                for k in LONG_KEYS:
                    b[k] = data[k][idx].to(device, dtype=torch.long)
                b["act_mask"] = data["act_mask"][idx].to(device, dtype=torch.bool)
                byw = data["y_win"][idx].to(device, dtype=torch.float32)
                brm = data["ret_m"][idx].to(device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out: V7ForwardOut = model(b, return_v7=True)
                    vl = huber(out.v_macro.float(), brm)
                    wl = bce(out.aux_logits.float()[:, 0], byw)
                    loss = vl + 1.5 * wl
                if not loss.requires_grad:
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(m_params, 1.0)
                if bool(torch.isfinite(gn).item()):
                    opt.step()
                    if ema_mc:
                        with torch.no_grad():
                            torch._foreach_lerp_(ema_mc, m_params, 1.0 - ema_decay)
                v_acc += float(vl.detach().item())
                w_acc += float(wl.detach().item())
                nb += 1
        model.eval()
        return {"mcal_n": n, "mcal_v": round(v_acc / max(1, nb), 4), "mcal_win_bce": round(w_acc / max(1, nb), 4)}
    finally:
        unfreeze_all_params(model)


def rft_boss_wins_update(
    model: Sts2UnifiedEntityAgentV7,
    packed_rft: dict[str, Any],
    device: Any,
    ref_model: Sts2UnifiedEntityAgentV7 | None = None,
    use_bf16: bool = True,
    lr: float = 2.0e-5,
    epochs: int = 2,
    batch_size: int = 256,
    kl_coef: float = 0.08,
    ema_model: Sts2UnifiedEntityAgentV7 | None = None,
    ema_decay: float = 0.992,
) -> dict[str, Any]:
    """Positive-Outcome Winning-Boss RFT on ONLY `combat_actor` (0.0e+00 drift on trunk & macro heads!).

    Distills verified engine Double-Boss victories (e.g. Barricade+BodySlam, Unmovable, Demon Form,
    Pyre, Feel No Pain, Dark Embrace, Corruption + Boss#2 potion saves) into pure-NN `combat_actor`
    with KL anchoring to `ref_model` so normal Act 1-3 play stays rock-solid.
    """
    if not packed_rft or "g_num" not in packed_rft or int(packed_rft["g_num"].shape[0]) == 0:
        return {"rft_n": 0}
    c_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        is_ca = name.startswith("combat_actor.")
        p.requires_grad_(is_ca)
        if is_ca:
            c_params.append(p)
    try:
        data = {k: torch.from_numpy(v) for k, v in packed_rft.items()}
        n = int(data["g_num"].shape[0])
        opt = torch.optim.AdamW(c_params, lr=lr, weight_decay=1e-4)
        model.eval()
        model.combat_actor.train()
        ema_ca = [p for nm, p in (ema_model.named_parameters() if ema_model is not None else []) if nm.startswith("combat_actor.")]
        ce_acc = kl_acc = 0.0
        nb = 0
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                b: dict[str, Any] = {}
                for k in FLOAT_KEYS:
                    b[k] = data[k][idx].to(device, dtype=torch.float32)
                for k in LONG_KEYS:
                    b[k] = data[k][idx].to(device, dtype=torch.long)
                b["act_mask"] = data["act_mask"][idx].to(device, dtype=torch.bool)
                ba = data["a"][idx].to(device, dtype=torch.long)
                bw = data["w"][idx].to(device, dtype=torch.float32)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out: V7ForwardOut = model(b, return_v7=True)
                    logits_f = out.logits.float()
                    log_p = torch.log_softmax(logits_f, dim=-1)
                    nll = -log_p.gather(-1, ba.unsqueeze(-1)).squeeze(-1)
                    ce_loss = (nll * bw).sum() / bw.sum().clamp(min=1.0)
                    if ref_model is not None and kl_coef > 0.0:
                        with torch.no_grad():
                            ref_out: V7ForwardOut = ref_model(b, return_v7=True)
                            ref_f = ref_out.logits.float()
                            ref_p = torch.softmax(ref_f, dim=-1)
                            ref_lp = torch.log_softmax(ref_f, dim=-1)
                        kl_terms = torch.where(b["act_mask"], ref_p * (ref_lp - log_p), torch.zeros_like(ref_p))
                        kl_loss = kl_terms.sum(dim=-1).mean()
                    else:
                        kl_loss = torch.zeros((), dtype=torch.float32, device=device)
                    loss = ce_loss + kl_coef * kl_loss

                if not loss.requires_grad:
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(c_params, 1.0)
                if bool(torch.isfinite(gn).item()):
                    opt.step()
                    if ema_ca:
                        with torch.no_grad():
                            torch._foreach_lerp_(ema_ca, c_params, 1.0 - ema_decay)
                ce_acc += float(ce_loss.detach().item())
                kl_acc += float(kl_loss.detach().item())
                nb += 1
        model.eval()
        return {"rft_n": n, "rft_ce": round(ce_acc / max(1, nb), 4), "rft_kl": round(kl_acc / max(1, nb), 4)}
    finally:
        unfreeze_all_params(model)


def run_v8_combat_arena(
    meta_path: Path,
    out_dir: Path,
    dll_path: Path | None = None,
    init_v7_ckpt: str = "runs/ckpts_v8_01_a10/v8_01_best.pt",
    character: str = "Ironclad",
    iters: int = 32,
    fights_per_iter: int = 1200,
    harvest_games: int = 720,
    eval_every: int = 6,
    eval_games: int = 50,
    eval_a10_games: int = 200,
    num_workers: int = 8,
    envs_per_worker: int = 6,
    batch_size: int = 512,
    search_prob: float = 0.20,
    search_kl_coef: float = 0.10,
    ppo_epochs: int = 2,
    ema_decay: float = 0.996,
    optimizer_type: str = "muon",
    soup_top_k: int = 5,
    boss_focus: bool = False,
    synth_boss_ratio: float = 0.0,
    boss_explorer_ratio: float = 0.0,
    calibrate_vmacro: bool = False,
    eval_a0_prefix: str = "heldout_a0_",
    eval_a10_prefix: str = "heldout_a10_",
    run_tag: str = "v8_02_arena",
    stage: str = "a10",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    device_req: str = "auto",
) -> dict[str, Any]:
    """Full resumable Brain v8.02 Stage-1 Combat Arena + Strict No-SL Search Distillation trainer."""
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
    bank_path = out_dir / f"{run_tag}_arena_bank.tar.gz"
    hist_p = out_dir / f"sprint_{run_tag}_history.jsonl"

    def _make_act_fn(net: Any, deterministic: bool):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float], list[list[float]]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                exp_bias_np = packed_obs.get("exp_bias")
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = net(batch)
                logits_f = logits.float()
                probs_t = torch.softmax(logits_f, dim=-1)
                if deterministic:
                    aids_t = logits_f.argmax(dim=-1)
                else:
                    if exp_bias_np is not None:
                        eb_t = torch.from_numpy(exp_bias_np).to(device, dtype=torch.float32)
                        sample_logits = torch.where(batch["act_mask"], logits_f + eb_t, logits_f)
                        aids_t = Categorical(logits=sample_logits).sample()
                    else:
                        aids_t = Categorical(probs=probs_t).sample()
                logps_t = Categorical(logits=logits_f).log_prob(aids_t)
                packed_out = torch.stack([aids_t.float(), logps_t, vals.float()], dim=0).cpu().tolist()
                probs_list = probs_t.cpu().tolist()
            return [int(x) for x in packed_out[0]], packed_out[1], packed_out[2], probs_list
        return _fn

    def _make_eval_fn(net: Any):
        def _fn(packed_obs: dict[str, Any]) -> tuple[list[int], list[float], list[float]]:
            aids, logps, vals, _ = _make_act_fn(net, deterministic=True)(packed_obs)
            return aids, logps, vals
        return _fn

    def _make_vmacro_fn(frozen_net: Sts2UnifiedEntityAgentV7):
        def _fn(packed_obs: dict[str, Any]) -> list[float]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                out: V7ForwardOut = frozen_net(batch, return_v7=True)
                return out.v_macro.float().cpu().tolist()
        return _fn

    eval_jobs = (
        [(f"{eval_a0_prefix}{i + 1:04d}", 0) for i in range(max(0, eval_games))]
        + [(f"{eval_a10_prefix}{i + 1:04d}", 10) for i in range(max(0, eval_a10_games))]
    )
    bucket_weights = DOUBLE_BOSS_A10_ARENA_WEIGHTS if boss_focus else DEFAULT_A10_ARENA_WEIGHTS

    start_iter = 1
    best_score = -1e9
    soup_entries: list[dict[str, Any]] = []

    if state_p.exists() and latest_ckpt.exists():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        start_iter = int(st.get("last_iter", 0)) + 1
        best_score = float(st.get("best_score", -1e9))
        soup_entries = [e for e in (st.get("soup_entries") or []) if (soup_dir / str(e.get("file", ""))).exists()]
        model, vocab, pl = load_v7_checkpoint(latest_ckpt, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in pl:
            ema_model.load_state_dict(pl["ema_state_dict"])
            ema_model.eval()
            model.load_state_dict(ema_model.state_dict())
            model.eval()
        print(f"[ARENA AUTO-RESUME] Resumed {run_tag} from iter {start_iter - 1} (best={best_score:.2f})", flush=True)
    else:
        init_p = Path(init_v7_ckpt)
        if not init_p.exists() and hf_repo:
            init_p = sync_pull_init_ckpt(hf_repo, init_v7_ckpt, out_dir / "arena_init.pt", token=hf_token)
        if not init_p.exists():
            raise FileNotFoundError(f"Arena init checkpoint not found: {init_v7_ckpt}")
        model, vocab, pl = load_v7_checkpoint(init_p, device)
        model.eval()
        ema_model = copy.deepcopy(model).eval()
        if "ema_state_dict" in pl:
            ema_model.load_state_dict(pl["ema_state_dict"])
            ema_model.eval()
            model.load_state_dict(ema_model.state_dict())
            model.eval()

        # Run Iter-0 full-run strict No-SL baseline!
        with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
            ev0 = epool.run_batch(eval_jobs, _make_eval_fn(ema_model), record_transitions=False, mode="eval", character=character, seed_rng=99900)
        sums0 = ev0["summaries"]
        sa0_0 = summarize_runs([s for s in sums0 if s["ascension"] == 0], f"{run_tag.upper()} INIT0 HELD-OUT A0 (Strict No-SL)")
        sa10_0 = summarize_runs([s for s in sums0 if s["ascension"] == 10], f"{run_tag.upper()} INIT0 HELD-OUT A10 (Strict No-SL)")
        best_score, _, _ = score_eval_metrics(sa0_0, sa10_0, a10_mix=1.0, is_pure_a10=True)
        print(f"[ARENA INIT0] Full-run A10_Score={best_score:.2f} | A10_WR={sa10_0['win_rate_pct']}% | Boss1={sa10_0.get('boss1_pct', 0)}%", flush=True)

        extra0 = {
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            "iter": 0,
            "best_score": best_score,
            "best_a10_score": best_score,
            "a0": sa0_0,
            "a10": sa10_0,
            "init_from": str(init_v7_ckpt),
        }
        save_v7_checkpoint(latest_ckpt, model, vocab, extra=extra0)
        save_v7_checkpoint(best_ckpt, ema_model, vocab, extra=extra0)
        save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra=extra0)
        state_p.write_text(json.dumps({"last_iter": 0, "best_score": round(best_score, 3), "soup_entries": soup_entries}, indent=2), encoding="utf-8")
        with hist_p.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"iter": 0, "score": round(best_score, 3), "status": "arena_init", "a0": sa0_0, "a10": sa10_0}) + "\n")
        if hf_repo:
            sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    # Frozen V_macro reference model for rock-solid post-combat terminal bootstrap!
    frozen_v_model = copy.deepcopy(ema_model).eval()
    for p in frozen_v_model.parameters():
        p.requires_grad_(False)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Step 1: Load or Harvest the Stratified High-Pressure A10 Combat Snapshot Bank
    bank = A10ArenaBank.load_archive(bank_path, max_per_bucket=800) if bank_path.exists() else A10ArenaBank(max_per_bucket=800)
    if bank.total_count() < 200:
        t_h = time.perf_counter()
        print(f"[ARENA HARVEST] Harvesting A10 pre-combat snapshots from {harvest_games} games...", flush=True)
        h_jobs = [{"seed": f"{run_tag}_harv_{i:04d}", "ascension": 10, "character": character} for i in range(harvest_games)]
        with ArenaMultiProcPool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path) as hpool:
            raw_snaps = hpool.harvest_snapshots(h_jobs, _make_act_fn(ema_model, deterministic=True), seed_rng=88001)
        for s in raw_snaps:
            bank.add(**s)
        n_saved = bank.save_archive(bank_path)
        print(f"[ARENA HARVEST DONE] Saved {n_saved} snaps in {time.perf_counter() - t_h:.1f}s | buckets={bank.bucket_counts()}", flush=True)

    # Step 2: High-Density Single-Combat Arena PPO + Strict No-SL Search Distillation Loop
    arena_pool = ArenaMultiProcPool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path)
    arena_pool.__enter__()
    try:
        for it in range(start_iter, iters + 1):
            frac = float(it) / max(1.0, float(iters))
            cur_lr = 1.6e-5 if frac <= 0.50 else (1.2e-5 if frac <= 0.80 else 0.8e-5)
            rng = random.Random(91000 + it * 997)
            n_pairs = max(1, fights_per_iter // 2)
            jobs: list[dict[str, Any]] = []
            for k in range(n_pairs):
                sample = bank.sample(rng, weights=bucket_weights)
                if sample is None:
                    break
                sm, sv = sample
                is_synth = False
                is_explorer = False
                if sm.bucket == "a10_act3_boss":
                    if synth_boss_ratio > 0.0 and rng.random() < synth_boss_ratio:
                        tier = "full" if rng.random() < 0.65 else "mid"
                        sv, _ = synthesize_archetype_boss_save(sv, rng, tier=tier)
                        is_synth = True
                    if boss_explorer_ratio > 0.0 and rng.random() < boss_explorer_ratio:
                        is_explorer = True
                fresh_seed = rng.randint(1, 1 << 30)
                base_j = {
                    "save_json": sv,
                    "col": sm.col,
                    "row": sm.row,
                    "act": sm.act,
                    "ascension": sm.ascension,
                    "room_type": sm.room_type,
                    "bucket": sm.bucket,
                    "is_synth": is_synth,
                    "is_explorer": is_explorer,
                    "rng_seed": fresh_seed,
                    "pair_gid": k + 1,
                }
                jobs.append(dict(base_j))
                jobs.append(dict(base_j))

            t_r = time.perf_counter()
            roll = arena_pool.run_arena_batch(
                jobs,
                _make_act_fn(model, deterministic=False),
                _make_vmacro_fn(frozen_v_model),
                search_prob=search_prob,
                search_beam=6,
                search_k_worlds=4,
                seed_rng=61000 + it * 17,
            )
            sums = roll["summaries"]
            surv_pct = sum(1 for s in sums if s["survived"]) / max(1, len(sums)) * 100.0
            b_stats = {}
            for b in A10_ARENA_BUCKETS:
                bs = [s for s in sums if s["bucket"] == b]
                if bs:
                    if b == "a10_act3_boss":
                        bs_real = [x for x in bs if (not x.get("is_synth")) and (not x.get("is_explorer"))]
                        bs_syn = [x for x in bs if x.get("is_synth") and (not x.get("is_explorer"))]
                        bs_exp = [x for x in bs if x.get("is_explorer")]
                        if bs_real:
                            w_r = sum(1 for x in bs_real if x.get("victory_run")) / len(bs_real) * 100.0
                            b1_r = sum(1 for x in bs_real if x.get("boss1_cleared") or x.get("victory_run")) / len(bs_real) * 100.0
                            b_stats["a10_act3_boss_real"] = f"{w_r:.1f}%win/{b1_r:.1f}%b1({len(bs_real)})"
                        if bs_syn:
                            w_s = sum(1 for x in bs_syn if x.get("victory_run")) / len(bs_syn) * 100.0
                            b1_s = sum(1 for x in bs_syn if x.get("boss1_cleared") or x.get("victory_run")) / len(bs_syn) * 100.0
                            b_stats["a10_act3_boss_synth"] = f"{w_s:.1f}%win/{b1_s:.1f}%b1({len(bs_syn)})"
                        if bs_exp:
                            w_e = sum(1 for x in bs_exp if x.get("victory_run")) / len(bs_exp) * 100.0
                            b1_e = sum(1 for x in bs_exp if x.get("boss1_cleared") or x.get("victory_run")) / len(bs_exp) * 100.0
                            b_stats["a10_act3_boss_exp"] = f"{w_e:.1f}%win/{b1_e:.1f}%b1({len(bs_exp)})"
                    else:
                        b_stats[b] = f"{sum(1 for x in bs if x['survived'])/len(bs)*100:.1f}%({len(bs)})"

            ppo_stats = arena_gpu_ppo_update(
                model=model,
                packed_tr=roll["packed_transitions"],
                device=device,
                use_bf16=use_bf16,
                lr=cur_lr,
                epochs=ppo_epochs,
                batch_size=batch_size,
                search_kl_coef=search_kl_coef,
                ema_model=ema_model,
                ema_decay=ema_decay,
                optimizer_type=optimizer_type,
            )
            if roll.get("packed_rft"):
                rft_stats = rft_boss_wins_update(
                    model=model,
                    packed_rft=roll["packed_rft"],
                    device=device,
                    ref_model=frozen_v_model,
                    use_bf16=use_bf16,
                    lr=2.0e-5,
                    epochs=2,
                    ema_model=ema_model,
                )
                ppo_stats.update(rft_stats)
            if calibrate_vmacro and roll.get("packed_macro_cal"):
                mc_stats = calibrate_vmacro_preboss(
                    model=model,
                    packed_mcal=roll["packed_macro_cal"],
                    device=device,
                    use_bf16=use_bf16,
                    ema_model=ema_model,
                )
                ppo_stats.update(mc_stats)
            print(
                f"[ARENA ITER {it:02d}/{iters}] fights={len(sums)}/{len(jobs)} ({time.perf_counter() - t_r:.1f}s) "
                f"surv={surv_pct:.1f}% | buckets={b_stats} | diag={roll.get('diag')} | ppo={json.dumps(ppo_stats)}",
                flush=True,
            )

            is_eval = (it % eval_every == 0) or (it == iters)
            if is_eval:
                arena_pool.__exit__(None, None, None)
                t_ev = time.perf_counter()
                with MultiProcSts2Pool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as epool:
                    ev = epool.run_batch(eval_jobs, _make_eval_fn(ema_model), record_transitions=False, mode="eval", character=character, seed_rng=99900 + it)
                ev_sums = ev["summaries"]
                sa0 = summarize_runs([s for s in ev_sums if s["ascension"] == 0], f"{run_tag.upper()} ARENA{it} HELD-OUT A0 (Strict No-SL)")
                sa10 = summarize_runs([s for s in ev_sums if s["ascension"] == 10], f"{run_tag.upper()} ARENA{it} HELD-OUT A10 (Strict No-SL)")
                sc, _, _ = score_eval_metrics(sa0, sa10, a10_mix=1.0, is_pure_a10=True)
                status = "kept"
                if sc > best_score:
                    best_score = sc
                    status = "new_best"
                    ex_b = {"iter": it, "best_score": best_score, "best_a10_score": best_score, "score": sc, "a10_score": sc, "a0": sa0, "a10": sa10}
                    save_v7_checkpoint(best_ckpt, ema_model, vocab, extra=ex_b)
                    save_v7_checkpoint(best_a10_ckpt, ema_model, vocab, extra=ex_b)

                # Maintain Top-K EMA Soup Pool
                if soup_top_k > 1:
                    soup_entries = [e for e in soup_entries if int(e.get("iter", -1)) != it and (soup_dir / str(e.get("file", ""))).exists()]
                    if len(soup_entries) < soup_top_k or sc > min(float(e["score"]) for e in soup_entries):
                        fn = f"{run_tag}_ema_it{it:02d}.pt"
                        save_v7_checkpoint(soup_dir / fn, ema_model, vocab, extra={"iter": it, "score": sc, "a0": sa0, "a10": sa10})
                        soup_entries.append({"iter": it, "score": round(sc, 3), "file": fn})
                        soup_entries.sort(key=lambda e: float(e["score"]), reverse=True)
                        for dr in soup_entries[soup_top_k:]:
                            dp = soup_dir / str(dr["file"])
                            if dp.exists():
                                dp.unlink()
                        soup_entries = soup_entries[:soup_top_k]

                print(f"[ARENA Gating Iter {it}] A10_Score={sc:.2f} (best={best_score:.2f} -> {status}) | {time.perf_counter() - t_ev:.1f}s", flush=True)
                with hist_p.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps({"iter": it, "score": round(sc, 3), "status": status, "fights": len(sums), "diag": roll.get("diag"), "a0": sa0, "a10": sa10, "ppo": ppo_stats}) + "\n")
                if it < iters:
                    arena_pool = ArenaMultiProcPool(num_workers, envs_per_worker, meta, vocab, dll_path=dll_path)
                    arena_pool.__enter__()

            if (it % 2 == 0) or is_eval:
                save_v7_checkpoint(
                    latest_ckpt,
                    model,
                    vocab,
                    extra={"ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}, "iter": it, "best_score": best_score},
                )
                state_p.write_text(json.dumps({"last_iter": it, "best_score": round(best_score, 3), "soup_entries": soup_entries}, indent=2), encoding="utf-8")
                if hf_repo:
                    sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)
    finally:
        try:
            arena_pool.__exit__(None, None, None)
        except Exception:
            pass

    # Phase 3: Automatic FP64 Model Soup over Top-3 / Top-5 EMA checkpoints!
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
                sa0_s = summarize_runs([s for s in ss if s["ascension"] == 0], f"{run_tag.upper()} SOUP-TOP{k_s} HELD-OUT A0 (Strict No-SL)")
                sa10_s = summarize_runs([s for s in ss if s["ascension"] == 10], f"{run_tag.upper()} SOUP-TOP{k_s} HELD-OUT A10 (Strict No-SL)")
                sc_s, _, _ = score_eval_metrics(sa0_s, sa10_s, a10_mix=1.0, is_pure_a10=True)
                print(f"[ARENA MODEL SOUP top-{k_s}] A10_Score={sc_s:.2f} | sources={smeta['soup_sources']}", flush=True)
                if best_sp is None or sc_s > best_sp[0]:
                    best_sp = (sc_s, snet, sa0_s, sa10_s, smeta)
        if best_sp is not None:
            sc_s, snet, sa0_s, sa10_s, smeta = best_sp
            ex_s = {"iter": iters, "score": sc_s, "best_score": max(best_score, sc_s), "a0": sa0_s, "a10": sa10_s, **smeta}
            save_v7_checkpoint(soup_ckpt, snet, vocab, extra=ex_s)
            if sc_s > best_score:
                best_score = sc_s
                save_v7_checkpoint(best_ckpt, snet, vocab, extra=ex_s)
                save_v7_checkpoint(best_a10_ckpt, snet, vocab, extra=ex_s)
            if hf_repo:
                sync_push_run_state(hf_repo, run_tag, stage, out_dir, token=hf_token)

    return {"run_tag": run_tag, "best_score": best_score, "bank_buckets": bank.bucket_counts()}
