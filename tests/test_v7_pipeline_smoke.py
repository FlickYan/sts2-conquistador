"""End-to-end Brain v7 trainer smoke test:
  1. distill_v6_to_v7_from_buffer (v6 teacher -> v7 student, mixed combat + macro)
  2. v7_gpu_ppo_update (with kl_coef=0.04, SIL buffer active, EMA, masked -1e9 logits -> ZERO NaNs!)
"""
from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from sts2_ai.entity_model import Sts2UnifiedEntityAgent
from sts2_ai.entity_model_v7 import Sts2UnifiedEntityAgentV7
from sts2_ai.entity_obs import (
    ACT_V5_DIM,
    ACTION_NUM_DIM,
    CARD_NUM_DIM,
    ENEMY_NUM_DIM,
    G_V5_DIM,
    GLOBAL_NUM_DIM,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_ENEMIES,
    MAX_ENEMY_POWERS,
    MAX_PLAYER_POWERS,
    MAX_POTIONS,
    MAX_RELICS,
    POTION_NUM_DIM,
    RELIC_NUM_DIM,
)
from sts2_ai.entity_vocab import ACTION_TYPES, ENTITY_KINDS
from sts2_ai.ppo_trainer import EliteSilBuffer
from sts2_ai.v7_trainer import distill_v6_to_v7_from_buffer, v7_gpu_ppo_update


def _make_packed_buffer(n: int, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    g_num = rng.normal(0.0, 0.2, size=(n, GLOBAL_NUM_DIM)).astype(np.float16)
    # Half combat, half macro (rest/shop/card_reward/map)
    for i in range(n):
        if i % 2 == 0:
            g_num[i, 22] = 1.0
            g_num[i, 29] = 1.0
        else:
            g_num[i, 22] = 0.0
            g_num[i, 29] = 0.0
            g_num[i, 30 + (i % 6)] = 1.0

    act_mask = np.zeros((n, MAX_ACTIONS), dtype=np.bool_)
    for i in range(n):
        k = 1 if (i % 13 == 0) else (3 + (i % 6))
        act_mask[i, :k] = True

    a = np.zeros((n,), dtype=np.int16)
    card_zones = np.zeros((n, MAX_CARDS), dtype=np.uint8)
    card_zones[:, :10] = 1
    enemy_feats = np.zeros((n, MAX_ENEMIES, ENEMY_NUM_DIM), dtype=np.float16)
    enemy_feats[:, :2, 0] = 1.0
    relic_feats = np.zeros((n, MAX_RELICS, RELIC_NUM_DIM), dtype=np.float16)
    relic_feats[:, :3, 0] = 1.0
    pot_feats = np.zeros((n, MAX_POTIONS, POTION_NUM_DIM), dtype=np.float16)
    pot_feats[:, :1, 0] = 1.0

    y_aux = np.zeros((n, 5), dtype=np.float16)
    y_aux[: n // 4, 0] = 1.0
    y_aux[:, 4] = 0.5

    return {
        "g_num": g_num,
        "g_v5": rng.normal(0.0, 0.2, size=(n, G_V5_DIM)).astype(np.float16),
        "char_id": np.ones((n,), dtype=np.int16),
        "card_ids": rng.integers(0, 500, size=(n, MAX_CARDS), dtype=np.int16),
        "card_zones": card_zones,
        "card_feats": rng.normal(0.0, 0.2, size=(n, MAX_CARDS, CARD_NUM_DIM)).astype(np.float16),
        "enemy_ids": rng.integers(0, 120, size=(n, MAX_ENEMIES), dtype=np.int16),
        "enemy_feats": enemy_feats,
        "enemy_pw_ids": rng.integers(0, 200, size=(n, MAX_ENEMIES, MAX_ENEMY_POWERS), dtype=np.int16),
        "enemy_pw_amts": rng.normal(0.0, 0.2, size=(n, MAX_ENEMIES, MAX_ENEMY_POWERS)).astype(np.float16),
        "player_pw_ids": rng.integers(0, 200, size=(n, MAX_PLAYER_POWERS), dtype=np.int16),
        "player_pw_amts": rng.normal(0.0, 0.2, size=(n, MAX_PLAYER_POWERS)).astype(np.float16),
        "relic_ids": rng.integers(0, 250, size=(n, MAX_RELICS), dtype=np.int16),
        "relic_feats": relic_feats,
        "potion_ids": rng.integers(0, 80, size=(n, MAX_POTIONS), dtype=np.int16),
        "potion_feats": pot_feats,
        "act_types": rng.integers(1, len(ACTION_TYPES), size=(n, MAX_ACTIONS), dtype=np.uint8),
        "act_ent_kinds": rng.integers(0, len(ENTITY_KINDS), size=(n, MAX_ACTIONS), dtype=np.uint8),
        "act_ent_ids": rng.integers(0, 60, size=(n, MAX_ACTIONS), dtype=np.int16),
        "act_tgt_ids": rng.integers(0, 60, size=(n, MAX_ACTIONS), dtype=np.int16),
        "act_feats": rng.normal(0.0, 0.2, size=(n, MAX_ACTIONS, ACTION_NUM_DIM)).astype(np.float16),
        "act_v5": rng.normal(0.0, 0.2, size=(n, MAX_ACTIONS, ACT_V5_DIM)).astype(np.float16),
        "act_mask": act_mask,
        "a": a,
        "logp": np.full((n,), -1.2, dtype=np.float32),
        "v": rng.normal(0.0, 0.5, size=(n,)).astype(np.float32),
        "adv": rng.normal(0.0, 1.0, size=(n,)).astype(np.float32),
        "ret": rng.normal(1.0, 0.5, size=(n,)).astype(np.float32),
        "y_aux": y_aux,
        "hp_post": np.full((n,), 0.75, dtype=np.float16),
        "hp_mask": (g_num[:, 22] > 0.5).astype(np.float16),
        "rem_tgt": np.zeros((n, MAX_ACTIONS), dtype=np.bool_),
    }


def test_v7_full_pipeline_smoke() -> None:
    torch.manual_seed(42)
    vs = {"cards": 600, "monsters": 160, "relics": 320, "powers": 300, "potions": 90, "events": 120}
    dev = torch.device("cpu")

    teacher = Sts2UnifiedEntityAgent(vs, d_model=192, n_heads=6, n_layers=4, ff_dim=512).to(dev).eval()
    student = Sts2UnifiedEntityAgentV7(vs, d_model=128, n_heads=4, n_layers=2, ff_dim=256).to(dev)
    ema = copy.deepcopy(student).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    buf = _make_packed_buffer(64, seed=11)
    d_stats = distill_v6_to_v7_from_buffer(
        student=student,
        teacher=teacher,
        packed_tr=buf,
        device=dev,
        use_bf16=False,
        epochs=3,
        batch_size=32,
        lr=1e-3,
    )
    assert math.isfinite(d_stats["kl_combat"]) and math.isfinite(d_stats["kl_macro"])

    # Populate SilBuffer with >= 1500 steps so SIL + sil_kl path executes completely!
    with tempfile.TemporaryDirectory() as td:
        sil_buf = EliteSilBuffer(Path(td) / "sil.npz", max_steps=2000)
        sil_raw = _make_packed_buffer(1600, seed=77)
        sil_raw["y_aux"][:, 0] = 1.0
        sil_raw["act_types"][:] = 2  # play_card (not end_turn)
        ing = sil_buf.ingest(sil_raw)
        assert ing >= 1500 and sil_buf.size >= 1500

        ppo_stats = v7_gpu_ppo_update(
            model=student,
            packed_tr=buf,
            device=dev,
            use_bf16=False,
            lr=1e-4,
            epochs=2,
            batch_size=32,
            kl_coef=0.04,
            ema_model=ema,
            sil_buf=sil_buf,
            sil_weight=0.10,
        )

    for k in ("pi_c", "pi_m", "v_c", "v_m", "aux_loss", "hp_loss", "approx_kl", "sil_loss"):
        assert math.isfinite(ppo_stats[k]), f"Non-finite {k}: {ppo_stats[k]}"
    for name, p in student.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight in {name}"
    print(f"[PASS] test_v7_full_pipeline_smoke | distill={d_stats} | ppo={ppo_stats}")


if __name__ == "__main__":
    test_v7_full_pipeline_smoke()
