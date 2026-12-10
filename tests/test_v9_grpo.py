"""End-to-End Real-Engine Test for Brain v9.02 Same-Seed Head-Only GRPO (verifies 0.0 trunk drift!)."""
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
from sts2_ai.v9_grpo import GrpoMultiProcPool, grpo_head_only_update


def test_v9_grpo_end_to_end() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    dll = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    ck = REPO_ROOT / "checkpoints/universal_runs/ckpts_v8_02_arena_a10/v8_02_arena_best.pt"
    dev = torch.device("cpu")
    init_m, vocab, pl = load_v7_checkpoint(ck, dev)
    if "ema_state_dict" in pl:
        init_m.load_state_dict(pl["ema_state_dict"])
    init_m.eval()
    model = copy.deepcopy(init_m).eval()
    ema = copy.deepcopy(init_m).eval()

    trunk_before = {
        k: v.detach().clone()
        for k, v in init_m.state_dict().items()
        if not (k.startswith("combat_actor.") or k.startswith("macro_actor."))
    }

    def _logits_fn(packed_obs: dict):
        with torch.inference_mode():
            b = packed_np_to_torch_obs(packed_obs, dev)
            l, _, _ = model(b)
            lf = l.float()
            pr = torch.softmax(lf, dim=-1)
            return lf.tolist(), pr.tolist()

    with GrpoMultiProcPool(2, 2, meta, vocab, dll_path=dll) as pool:
        roll = pool.run_grpo_batch(
            [(f"grpo_smoke_{i}", 10) for i in range(4)],
            _logits_fn,
            group_k=3,
            character="Ironclad",
            seed_rng=91,
            eps_macro=0.18,
            eps_combat=0.08,
        )
    assert len(roll["summaries"]) == 12, f"Expected 12 summaries, got {len(roll['summaries'])}"
    packed = roll["packed_transitions"]
    assert packed and int(packed["g_num"].shape[0]) > 50, f"Expected >50 GRPO steps, stats={roll['stats']}"

    stats = grpo_head_only_update(
        model=model,
        init_model=init_m,
        packed_tr=packed,
        device=dev,
        use_bf16=False,
        lr=4e-5,
        epochs=2,
        batch_size=64,
        clip_eps=0.15,
        kl_coef=0.18,
        ema_model=ema,
    )
    nan_cnt = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    assert nan_cnt == 0, f"Found {nan_cnt} NaNs!"
    trunk_drift = max(
        float((v.detach() - trunk_before[k]).abs().max().item())
        for k, v in ema.state_dict().items()
        if k in trunk_before
    )
    head_drift = max(
        float((v.detach() - init_m.state_dict()[k]).abs().max().item())
        for k, v in ema.state_dict().items()
        if k.startswith("combat_actor.") or k.startswith("macro_actor.")
    )
    assert trunk_drift == 0.0, f"Shared trunk drifted by {trunk_drift}!"
    assert head_drift > 0.0, "Action heads did not update!"
    print(f"[PASS] test_v9_grpo_end_to_end | games=12 | stats={roll['stats']} | grpo={stats} | trunk_drift={trunk_drift:.1e} | head_drift={head_drift:.2e}")


if __name__ == "__main__":
    test_v9_grpo_end_to_end()
    print("ALL BRAIN V9.02 GRPO TESTS PASSED!")
