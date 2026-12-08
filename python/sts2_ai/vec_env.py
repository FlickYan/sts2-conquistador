"""Vectorized Multi-Process Sts2Headless Pool for Batched GPU Inference (Strict No-SL).

Runs `num_envs` persistent `.NET 9` Sts2Headless subprocesses in parallel (using a
ThreadPoolExecutor for concurrent stdio JSON I/O + v4 observation encoding) so a
single A10G GPU main thread can execute batched `model(batch)` forward passes
across all active environments simultaneously — eliminating CPU batch=1 bottlenecks
and multi-container Modal idle billing.
"""
from __future__ import annotations

import concurrent.futures
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Callable

from .env import Sts2HeadlessEnv
from .metadata import GameMetadata
from .entity_obs import encode_v4_obs, maybe_auto_step_trivial_reward
from .entity_vocab import EntityVocab


def compute_gae(
    rewards: list[float],
    values: list[float],
    gamma: float = 0.997,
    lam: float = 0.96,
) -> tuple[list[float], list[float]]:
    n = len(rewards)
    adv = [0.0] * n
    last_gae = 0.0
    for t in reversed(range(n)):
        next_v = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last_gae = delta + gamma * lam * last_gae
        adv[t] = last_gae
    returns = [adv[t] + values[t] for t in range(n)]
    return adv, returns


def compute_macro_micro_gae(
    rewards: list[float],
    values: list[float],
    combat_ids: list[int],
    gamma: float = 0.9995,
    lam_micro: float = 0.96,
    lam_macro: float = 0.99,
) -> tuple[list[float], list[float]]:
    """v6.0 Dual-Stream Macro/Micro GAE:
      - Micro (combat_id >= 0): GAE trace cuts at combat exit (`cid[t+1] != cid[t]`) so combat
        decisions get pure local fight+HP credit without noise from dying 20 floors later.
      - Macro (combat_id < 0): GAE jumps directly from macro step to macro step, collapsing
        intermediate combat rewards into `s_acc` so Floor 3 drafts/shops get direct Boss credit!
    """
    n = len(rewards)
    adv = [0.0] * n
    a_mu = 0.0
    s_acc = 0.0
    dist = 0.0
    hv = 0.0
    ha = 0.0
    hm = False
    k_mu = gamma * lam_micro

    for t in reversed(range(n)):
        cid = combat_ids[t]
        is_micro = cid >= 0
        next_v = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        cont = is_micro and (t + 1 < n) and (combat_ids[t + 1] == cid)
        a_mu = delta + (k_mu * a_mu if cont else 0.0)

        if not is_micro:
            k = 1.0 + dist
            disc = gamma ** k
            a_mac = rewards[t] + gamma * s_acc + disc * hv - values[t] + (disc * lam_macro * ha if hm else 0.0)
            adv[t] = a_mac
            s_acc = 0.0
            dist = 0.0
            hv = values[t]
            ha = a_mac
            hm = True
        else:
            adv[t] = a_mu
            s_acc = rewards[t] + gamma * s_acc
            dist += 1.0

    returns = [adv[t] + values[t] for t in range(n)]
    return adv, returns


class _SlotState:
    __slots__ = (
        "env", "active", "seed", "ascension", "restarted_fdr", "state",
        "steps", "errors", "ep_steps", "prev_total_fl", "prev_room_type",
        "in_combat_prev", "last_saved_floor", "latest_save_json", "tmp_save",
        "pending_obs", "noncombat_repeat_key", "noncombat_repeat_cnt",
    )

    def __init__(self, env: Sts2HeadlessEnv, slot_id: int) -> None:
        self.env = env
        self.active = False
        self.seed = ""
        self.ascension = 0
        self.restarted_fdr = False
        self.state: dict[str, Any] = {}
        self.steps = 0
        self.errors = 0
        self.ep_steps: list[dict[str, Any]] = []
        self.prev_total_fl = 0
        self.prev_room_type = "Monster"
        self.in_combat_prev = False
        self.last_saved_floor = -1
        self.latest_save_json: str | None = None
        self.tmp_save = Path(tempfile.gettempdir()) / f"sts2_v4_slot_{os.getpid()}_{slot_id}.json"
        self.pending_obs: dict[str, Any] | None = None
        self.noncombat_repeat_key: tuple[int, str] = (-1, "")
        self.noncombat_repeat_cnt = 0


class VectorSts2Pool:
    """Persistent pool of N parallel `.NET 9` Sts2Headless processes."""

    def __init__(
        self,
        num_envs: int,
        meta: GameMetadata,
        vocab: EntityVocab,
        dll_path: Path | None = None,
        allow_debug: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.meta = meta
        self.vocab = vocab
        self.dll_path = dll_path
        self.allow_debug = allow_debug
        self._slots: list[_SlotState] = []
        self._io_pool: concurrent.futures.ThreadPoolExecutor | None = None

    def __enter__(self) -> "VectorSts2Pool":
        self._io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_envs)

        def _spawn(sid: int) -> _SlotState:
            kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": self.allow_debug}
            if self.dll_path is not None:
                kw["dll_path"] = self.dll_path
            env = Sts2HeadlessEnv(**kw)
            env.__enter__()
            return _SlotState(env, sid)

        self._slots = list(self._io_pool.map(_spawn, range(self.num_envs)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for sl in self._slots:
            try:
                sl.env.close()
            except Exception:
                pass
            if sl.tmp_save.exists():
                try:
                    sl.tmp_save.unlink()
                except Exception:
                    pass
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=False)
            self._io_pool = None

    def _respawn_slot(self, sl: _SlotState) -> None:
        try:
            sl.env.proc.kill()
            sl.env.proc.wait(timeout=2)
        except Exception:
            pass
        kw: dict[str, Any] = {"quiet": True, "lang": "en", "allow_debug": self.allow_debug}
        if self.dll_path is not None:
            kw["dll_path"] = self.dll_path
        env = Sts2HeadlessEnv(**kw)
        env.__enter__()
        sl.env = env
        sl.state = {"decision": "game_over", "victory": False, "act": 1, "floor": 0}
        sl.pending_obs = None
        sl.errors += 1

    def _start_job_on_slot(
        self,
        sl: _SlotState,
        seed: str,
        ascension: int,
        character: str,
        failure_saves: list[str],
        fdr_prob: float,
        rng: random.Random,
    ) -> None:
        sl.seed = seed
        sl.ascension = ascension
        sl.steps = 0
        sl.errors = 0
        sl.ep_steps = []
        sl.prev_total_fl = 0
        sl.prev_room_type = "Monster"
        sl.in_combat_prev = False
        sl.last_saved_floor = -1
        sl.latest_save_json = None
        sl.restarted_fdr = False
        sl.pending_obs = None
        sl.noncombat_repeat_key = (-1, "")
        sl.noncombat_repeat_cnt = 0

        try:
            if self.allow_debug and failure_saves and rng.random() < fdr_prob:
                sv = rng.choice(failure_saves)
                st = sl.env.send({"cmd": "load_save", "json": sv, "lang": "en"})
                if st.get("type") == "error":
                    st = sl.env.start_run(character, ascension, seed)
                else:
                    sl.restarted_fdr = True
            else:
                st = sl.env.start_run(character, ascension, seed)

            sl.state = st
            sl.active = True
            self._advance_until_decision(sl)
        except Exception as ex:
            print(f"  [WARN] slot start timeout/crash on {seed}: {ex}; respawning", flush=True)
            self._respawn_slot(sl)
            sl.active = True

    def _advance_until_decision(self, sl: _SlotState) -> None:
        """Fast-forward errors & strictly dominant trivial reward_screen clicks until a real decision or game_over."""
        try:
            while sl.active and sl.state.get("decision") != "game_over" and sl.steps < 1600:
                if sl.state.get("type") == "error":
                    sl.errors += 1
                    if sl.errors >= 5:
                        sl.pending_obs = None
                        return
                    sl.state = sl.env.step("proceed")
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

                # Anti-loop guard for repeatable STS2 events / shops (prevents 1,800-step single-slot stragglers!)
                if dec in ("event_choice", "shop", "rest_site"):
                    rkey = (cur_total_fl, dec)
                    if rkey == sl.noncombat_repeat_key:
                        sl.noncombat_repeat_cnt += 1
                    else:
                        sl.noncombat_repeat_key = rkey
                        sl.noncombat_repeat_cnt = 1
                    if sl.noncombat_repeat_cnt >= 10:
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
                    sl.noncombat_repeat_key = (-1, "")
                    sl.noncombat_repeat_cnt = 0

                # Snapshot Act 1 Boss / Act 2 / Act 3 map points for Failure-Driven Restarts
                if (
                    self.allow_debug
                    and dec == "map_select"
                    and cur_total_fl >= 15
                    and cur_total_fl != sl.last_saved_floor
                ):
                    sl.last_saved_floor = cur_total_fl
                    sv = sl.env.send({"cmd": "write_continue_save", "path": str(sl.tmp_save)})
                    if sv.get("success") and sl.tmp_save.exists():
                        try:
                            sl.latest_save_json = sl.tmp_save.read_text(encoding="utf-8")
                        except Exception:
                            pass

                # Clean floor / act clear progress rewards
                if cur_total_fl > sl.prev_total_fl and sl.ep_steps:
                    r_prog = 0.30 + (0.15 if sl.prev_room_type == "Elite" else 0.0)
                    prev_act = (sl.prev_total_fl // 17) + 1
                    if cur_act > prev_act:
                        r_prog += 4.0 if cur_act == 2 else 6.0
                    sl.ep_steps[-1]["r"] += r_prog
                sl.prev_total_fl = cur_total_fl

                # End-of-combat clean HP preservation shaping (once per combat!)
                if dec == "combat_play":
                    sl.in_combat_prev = True
                    sl.prev_room_type = cur_room
                elif sl.in_combat_prev:
                    sl.in_combat_prev = False
                    if sl.ep_steps:
                        sl.ep_steps[-1]["r"] += 0.45 * (cur_hp / max_hp)

                # Fast-forward strictly dominant reward_screen actions (free Gold / free Relic / open Card Reward)
                auto = maybe_auto_step_trivial_reward(sl.state, self.meta)
                if auto is not None:
                    sl.state = sl.env.step(*auto)
                    sl.steps += 1
                    continue

                sl.pending_obs = encode_v4_obs(sl.state, self.meta, self.vocab)
                return

            sl.pending_obs = None
        except Exception as ex:
            print(f"  [WARN] slot advance timeout/crash on {sl.seed} step {sl.steps}: {ex}; respawning", flush=True)
            self._respawn_slot(sl)

    def run_batch(
        self,
        jobs: list[tuple[str, int]],
        batch_policy_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], tuple[list[int], list[float], list[float]]],
        record_transitions: bool = True,
        mode: str = "ppo_train",  # "bc" | "ppo_train" | "eval"
        character: str = "Ironclad",
        failure_saves: list[str] | None = None,
        fdr_prob: float = 0.0,
        seed_rng: int = 42,
    ) -> dict[str, Any]:
        """Execute `jobs` across all `num_envs` parallel `.NET` processes using batched GPU policy inference."""
        assert self._io_pool is not None
        rng = random.Random(seed_rng)
        f_saves = failure_saves or []
        job_iter = iter(jobs)

        summaries: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        new_fdr: list[str] = []

        # Seed initial slots in parallel
        init_tasks: list[tuple[_SlotState, str, int, int]] = []
        for idx, sl in enumerate(self._slots):
            jb = next(job_iter, None)
            if jb is not None:
                init_tasks.append((sl, jb[0], jb[1], rng.randint(0, 1 << 30)))
            else:
                sl.active = False

        def _init_one(t: tuple[_SlotState, str, int, int]) -> None:
            sl, sd, asc, rseed = t
            self._start_job_on_slot(sl, sd, asc, character, f_saves, fdr_prob, random.Random(rseed))

        list(self._io_pool.map(_init_one, init_tasks))

        while True:
            ready_slots = [sl for sl in self._slots if sl.active and sl.pending_obs is not None]
            done_slots = [sl for sl in self._slots if sl.active and sl.pending_obs is None]

            # Finalize completed episodes & assign next jobs
            refill_tasks: list[tuple[_SlotState, str, int, int]] = []
            for sl in done_slots:
                ctx = sl.state.get("context") or {}
                act = int(ctx.get("act", sl.state.get("act", 1)))
                floor = int(ctx.get("floor", sl.state.get("floor", 0)))
                victory = bool(sl.state.get("victory", False))
                completed = sl.state.get("decision") == "game_over"
                total_fl = (act - 1) * 17 + floor

                if record_transitions and sl.ep_steps:
                    sl.ep_steps[-1]["r"] += 25.0 if victory else -2.0
                    y_aux = [
                        1.0 if victory else 0.0,
                        1.0 if (act >= 2 or victory) else 0.0,
                        1.0 if (act >= 3 or victory) else 0.0,
                        1.0 if victory else 0.0,
                        min(1.0, total_fl / 52.0),
                    ]
                    if mode == "ppo_train":
                        advs, rets = compute_gae(
                            [t["r"] for t in sl.ep_steps], [t["v"] for t in sl.ep_steps],
                            gamma=0.997, lam=0.96,
                        )
                        for t, adv, ret in zip(sl.ep_steps, advs, rets):
                            t["adv"] = adv
                            t["ret"] = ret
                            t["y_aux"] = y_aux
                    else:
                        ret = 0.0
                        for t in reversed(sl.ep_steps):
                            ret = t["r"] + 0.997 * ret
                            t["ret"] = ret
                            t["adv"] = 0.0
                            t["y_aux"] = y_aux
                    transitions.extend(sl.ep_steps)

                if not victory and sl.latest_save_json and total_fl >= 15 and len(new_fdr) < 160:
                    new_fdr.append(sl.latest_save_json)

                if not sl.restarted_fdr:
                    summaries.append({
                        "seed": sl.seed,
                        "ascension": sl.ascension,
                        "completed": completed,
                        "victory": victory,
                        "act": act,
                        "floor": floor,
                        "total_floor": total_fl,
                        "steps": sl.steps,
                        "errors": sl.errors,
                    })
                    if len(summaries) % 50 == 0:
                        print(
                            f"  [progress] {len(summaries)}/{len(jobs)} runs | "
                            f"{len(transitions)} steps | avg_fl={sum(s['total_floor'] for s in summaries)/len(summaries):.2f}",
                            flush=True,
                        )

                jb = next(job_iter, None)
                if jb is not None:
                    refill_tasks.append((sl, jb[0], jb[1], rng.randint(0, 1 << 30)))
                else:
                    sl.active = False

            if refill_tasks:
                list(self._io_pool.map(_init_one, refill_tasks))
                ready_slots = [sl for sl in self._slots if sl.active and sl.pending_obs is not None]

            if not ready_slots:
                if not any(sl.active for sl in self._slots):
                    break
                continue

            # ONE Batched GPU Forward Pass for all ready environments!
            obs_batch = [sl.pending_obs for sl in ready_slots]  # type: ignore[misc]
            raw_states = [sl.state for sl in ready_slots]
            aids, logps, vals = batch_policy_fn(obs_batch, raw_states)  # type: ignore[arg-type]

            step_tasks: list[tuple[_SlotState, str, dict[str, Any] | None]] = []
            for sl, obs, aid, logp, val in zip(ready_slots, obs_batch, aids, logps, vals):
                assert obs is not None
                cmd, act_args = obs["act_payloads"][aid]
                if record_transitions:
                    rec = {k: v for k, v in obs.items() if k not in ("act_payloads", "decision")}
                    rec["a"] = aid
                    rec["logp"] = logp
                    rec["v"] = val
                    rec["r"] = 0.0
                    sl.ep_steps.append(rec)
                step_tasks.append((sl, cmd, act_args))

            def _step_one(t: tuple[_SlotState, str, dict[str, Any] | None]) -> None:
                sl, cmd, act_args = t
                try:
                    sl.state = sl.env.step(cmd, act_args)
                    sl.steps += 1
                    self._advance_until_decision(sl)
                except Exception as ex:
                    print(f"  [WARN] slot step timeout/crash on {sl.seed} ({cmd}): {ex}; respawning", flush=True)
                    self._respawn_slot(sl)

            list(self._io_pool.map(_step_one, step_tasks))

        return {
            "summaries": summaries,
            "transitions": transitions,
            "new_failure_saves": new_fdr,
        }
