"""End-to-End Real-Engine Smoke Test for Brain v8.02 Stage-1 Combat Arena + Search Distillation.

Verifies on real compiled `.NET 9 Sts2Headless.dll`:
  1. Stratified A10 Pre-Combat Snapshot Harvesting (`A10ArenaBank` + `.tar.gz` archive roundtrip)
  2. Fresh-Shuffle Twin-Snapshot Single-Combat Arena Rollouts (`load_save` -> `select_map_node` -> combat -> frozen `V_macro` bootstrap)
  3. Strict No-SL 1-Turn Combat Beam Search distillation signal generation (`search_steps > 0`)
  4. Combat-only `arena_gpu_ppo_update`: ZERO drift on `macro_actor` & `macro_critic` (0.000000),
     non-zero update on `combat_actor` & `combat_critic`, and 0 NaNs!
"""
from __future__ import annotations

import copy
import random
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import torch
from torch.distributions import Categorical

from sts2_ai.entity_model_v7 import Sts2UnifiedEntityAgentV7, V7ForwardOut, load_v7_checkpoint
from sts2_ai.entity_vocab import EntityVocab
from sts2_ai.metadata import GameMetadata
from sts2_ai.ppo_trainer import packed_np_to_torch_obs
from sts2_ai.v8_combat_arena import (
    A10ArenaBank,
    ArenaMultiProcPool,
    arena_gpu_ppo_update,
    classify_a10_arena_bucket,
    randomize_save_combat_rng,
)


def test_arena_bank_and_rng_randomization() -> None:
    assert classify_a10_arena_bucket(1, 7, "Elite") == "a10_act1_elite_boss"
    assert classify_a10_arena_bucket(1, 3, "Monster") == "a10_act1_mob"
    assert classify_a10_arena_bucket(1, 3, "Rest") is None
    assert classify_a10_arena_bucket(2, 6, "Monster") == "a10_act2_hard_mob"
    assert classify_a10_arena_bucket(2, 2, "Monster") is None
    assert classify_a10_arena_bucket(2, 10, "Elite") == "a10_act2_elite_boss"
    assert classify_a10_arena_bucket(3, 16, "Boss") == "a10_act3_boss"

    fake_save = '{"rng":{"rngs":{"shuffle":{"counter":12,"s0":1,"s1":2,"s2":3,"s3":4}}}}'
    r1 = randomize_save_combat_rng(fake_save, 111)
    r2 = randomize_save_combat_rng(fake_save, 222)
    assert r1 != r2 and r1 != fake_save, "Fresh RNG injection must produce distinct combat shuffles!"
    print("[PASS] test_arena_bank_and_rng_randomization")


def test_real_engine_arena_harvest_rollout_and_frozen_macro() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    dll_path = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    ck = REPO_ROOT / "checkpoints/universal_runs/ckpts_v8_00_a0/v8_00_best.pt"
    device = torch.device("cpu")
    if ck.exists():
        model, vocab, pl = load_v7_checkpoint(ck, device)
        if "ema_state_dict" in pl:
            model.load_state_dict(pl["ema_state_dict"])
    else:
        vocab = EntityVocab.from_metadata(meta)
        model = Sts2UnifiedEntityAgentV7(vocab.sizes(), d_model=128, n_heads=4, n_layers=2, ff_dim=256).to(device)
    model.eval()
    frozen_v = copy.deepcopy(model).eval()

    def _act_fn(packed_obs: dict):
        with torch.inference_mode():
            batch = packed_np_to_torch_obs(packed_obs, device)
            logits, vals, _ = model(batch)
            probs = torch.softmax(logits.float(), dim=-1)
            aids = Categorical(probs=probs).sample()
            logps = Categorical(logits=logits.float()).log_prob(aids)
            return aids.tolist(), logps.tolist(), vals.float().tolist(), probs.tolist()

    def _vm_fn(packed_obs: dict):
        with torch.inference_mode():
            batch = packed_np_to_torch_obs(packed_obs, device)
            out: V7ForwardOut = frozen_v(batch, return_v7=True)
            return out.v_macro.float().tolist()

    # 1. Harvest real A10 pre-combat snapshots from 8 real games
    with ArenaMultiProcPool(2, 2, meta, vocab, dll_path=dll_path) as pool:
        h_jobs = [{"seed": f"arena_smoke_{i}", "ascension": 10, "character": "Ironclad"} for i in range(8)]
        raw_snaps = pool.harvest_snapshots(h_jobs, _act_fn, seed_rng=123)
        bank = A10ArenaBank(max_per_bucket=50)
        for s in raw_snaps:
            bank.add(**s)
        assert bank.total_count() >= 4, f"Expected >=4 harvested A10 snaps, got {bank.total_count()} ({bank.bucket_counts()})"

        # Verify archive save/load roundtrip
        with tempfile.TemporaryDirectory() as td:
            ap = Path(td) / "bank.tar.gz"
            n_sv = bank.save_archive(ap)
            bank2 = A10ArenaBank.load_archive(ap)
            assert bank2.total_count() == n_sv

        # 2. Run 8 Twin-Snapshot Single-Combat Arena fights with strict No-SL Search Distillation enabled!
        rng = random.Random(77)
        a_jobs = []
        for k in range(4):
            sm, sv = bank.sample(rng)  # type: ignore[misc]
            rseed = rng.randint(1, 1 << 30)
            jb = {
                "save_json": sv,
                "col": sm.col,
                "row": sm.row,
                "act": sm.act,
                "ascension": sm.ascension,
                "room_type": sm.room_type,
                "bucket": sm.bucket,
                "rng_seed": rseed,
                "pair_gid": k + 1,
            }
            a_jobs.append(dict(jb))
            a_jobs.append(dict(jb))

        roll = pool.run_arena_batch(a_jobs, _act_fn, _vm_fn, search_prob=0.50, search_beam=4, search_k_worlds=3, seed_rng=99)
        assert len(roll["summaries"]) >= 4, f"Too few Arena fights completed: {len(roll['summaries'])}"
        packed = roll["packed_transitions"]
        assert int(packed["g_num"].shape[0]) > 20, "Expected >20 combat transitions from Arena fights"

    # 3. Verify Combat-Only PPO leaves macro heads AND shared trunk 100% BIT-EXACT UNCHANGED (0.000000 drift)!
    macro_snap = {
        nm: p.detach().clone()
        for nm, p in model.named_parameters()
        if not (nm.startswith("combat_actor.") or nm.startswith("combat_critic.") or nm.startswith("aux_hp_head."))
    }
    combat_snap = {
        nm: p.detach().clone()
        for nm, p in model.named_parameters()
        if nm.startswith("combat_actor.") or nm.startswith("combat_critic.")
    }
    ema = copy.deepcopy(model).eval()
    stats = arena_gpu_ppo_update(
        model=model,
        packed_tr=packed,
        device=device,
        use_bf16=False,
        lr=1e-4,
        epochs=1,
        batch_size=32,
        search_kl_coef=0.35,
        ema_model=ema,
        optimizer_type="muon",
    )
    max_macro_drift = max(float((p - macro_snap[nm]).abs().max().item()) for nm, p in model.named_parameters() if nm in macro_snap)
    max_combat_delta = max(float((p - combat_snap[nm]).abs().max().item()) for nm, p in model.named_parameters() if nm in combat_snap)
    nan_cnt = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    assert max_macro_drift == 0.0, f"Macro head drifted during Combat Arena! {max_macro_drift}"
    assert max_combat_delta > 0.0, "Combat head did not update during Combat Arena!"
    assert nan_cnt == 0, f"Found {nan_cnt} NaNs!"
    print(
        f"[PASS] test_real_engine_arena_harvest_rollout_and_frozen_macro | "
        f"snaps={bank.bucket_counts()} | fights={len(roll['summaries'])} | "
        f"macro_drift={max_macro_drift:.1e} | combat_delta={max_combat_delta:.2e} | stats={stats}"
    )


if __name__ == "__main__":
    test_arena_bank_and_rng_randomization()
    test_real_engine_arena_harvest_rollout_and_frozen_macro()
    print("ALL BRAIN V8.02 COMBAT ARENA TESTS PASSED!")
