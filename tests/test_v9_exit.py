"""End-to-End Real-Engine Smoke Test for Brain v9.00 Strict No-SL Expert Iteration (ExIt)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import torch

from sts2_ai.entity_model_v7 import load_v7_checkpoint
from sts2_ai.metadata import GameMetadata
from sts2_ai.ppo_trainer import packed_np_to_torch_obs
from sts2_ai.v9_expert_iter import ExpertMultiProcPool, exit_gpu_distill_update


def test_v9_exit_end_to_end() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    dll = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    ck = REPO_ROOT / "checkpoints/universal_runs/ckpts_v8_02_arena_a10/v8_02_arena_best.pt"
    dev = torch.device("cpu")
    model, vocab, pl = load_v7_checkpoint(ck, dev)
    if "ema_state_dict" in pl:
        model.load_state_dict(pl["ema_state_dict"])
    model.eval()
    ema = copy.deepcopy(model).eval()

    def _logits_fn(packed_obs: dict):
        with torch.inference_mode():
            b = packed_np_to_torch_obs(packed_obs, dev)
            l, _, _ = model(b)
            lf = l.float()
            pr = torch.softmax(lf, dim=-1)
            return lf.tolist(), pr.tolist()

    with ExpertMultiProcPool(2, 2, meta, vocab, dll_path=dll) as pool:
        roll = pool.run_expert_batch(
            [(f"exit_smoke_{i}", 10) for i in range(6)],
            _logits_fn,
            character="Ironclad",
            seed_rng=77,
            policy_mode="expert",
        )
        roll_rft = pool.run_expert_batch(
            [(f"rft_smoke_{i}", 10) for i in range(4)] + [(f"rft_a0_{i}", 0) for i in range(2)],
            _logits_fn,
            character="Ironclad",
            seed_rng=88,
            eps_explore=0.12,
            policy_mode="rft",
        )
    assert len(roll["summaries"]) == 6, f"Expected 6 summaries, got {len(roll['summaries'])}"
    assert len(roll_rft["summaries"]) == 6, f"Expected 6 RFT summaries, got {len(roll_rft['summaries'])}"
    assert roll_rft["interventions"].get("top2_explore", 0) >= 1, f"Expected top2_explore > 0, got {roll_rft['interventions']}"
    packed = roll["packed_transitions"]
    assert packed and int(packed["g_num"].shape[0]) > 100, "Expected >100 Expert transitions"
    stats = exit_gpu_distill_update(
        model=model,
        packed_tr=packed,
        device=dev,
        use_bf16=False,
        lr=5e-5,
        epochs=1,
        batch_size=64,
        kl_coef=0.12,
        ema_model=ema,
    )
    nan_cnt = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    assert nan_cnt == 0, f"Found {nan_cnt} NaNs!"
    assert stats["steps"] > 100 and stats["acc_pct"] > 50.0
    print(f"[PASS] test_v9_exit_end_to_end | games=6 | rft_int={roll_rft['interventions']} | distill={stats}")


if __name__ == "__main__":
    test_v9_exit_end_to_end()
    print("ALL BRAIN V9.00 EXPERT ITERATION TESTS PASSED!")
