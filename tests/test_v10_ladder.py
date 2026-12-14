"""End-to-end tests for Brain v10 Ascension Ladder (Silent) on the real .NET 9 engine."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai import v10_ladder  # noqa: E402
from sts2_ai.entity_model_v7 import load_v7_checkpoint  # noqa: E402
from sts2_ai.entity_obs import encode_v4_obs, maybe_auto_step_trivial_reward  # noqa: E402
from sts2_ai.entity_vocab import CHAR_TO_IDX  # noqa: E402
from sts2_ai.env import Sts2HeadlessEnv  # noqa: E402
from sts2_ai.metadata import GameMetadata  # noqa: E402

DLL = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
INIT_CK = REPO_ROOT / "checkpoints/universal_runs/ckpts_v9_05b_arena_a10/v9_05b_arena_latest.pt"


def test_stage_mix_and_reinit() -> None:
    m0 = v10_ladder.stage_job_mix(0)
    assert m0 == [(0, 1.0)], m0
    m1 = dict(v10_ladder.stage_job_mix(1, 0.20))
    assert abs(sum(m1.values()) - 1.0) < 1e-9 and abs(m1[0] - 0.20) < 1e-9 and abs(m1[3] - 0.80 / 3) < 1e-9, m1
    m4 = dict(v10_ladder.stage_job_mix(4, 0.20))
    assert abs(m4[9] - 0.80) < 1e-9 and abs(m4[7] - 0.10) < 1e-9 and abs(m4[8] - 0.10) < 1e-9, m4

    model, _, pl = load_v7_checkpoint(INIT_CK, torch.device("cpu"))
    model.load_state_dict(pl["ema_state_dict"])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    v10_ladder.reinit_macro_heads(model)
    after = model.state_dict()
    for k, v in before.items():
        changed = not torch.equal(v, after[k])
        is_macro = k.startswith(("macro_actor.", "macro_critic.", "aux_head."))
        if not is_macro:
            assert not changed, f"non-macro param changed: {k}"
    n_macro_changed = sum(1 for k, v in before.items() if k.startswith(("macro_actor.", "macro_critic.")) and not torch.equal(v, after[k]))
    assert n_macro_changed > 10, n_macro_changed
    print(f"[PASS] stage mix + reinit (macro params changed={n_macro_changed}, trunk/combat bit-exact)")


def test_silent_draft_features() -> None:
    meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
    from sts2_ai.entity_vocab import EntityVocab
    vocab = EntityVocab.from_metadata(meta)
    seen = 0
    with Sts2HeadlessEnv(dll_path=DLL, quiet=True, lang="en", allow_debug=False, compact=True) as env:
        for gi in range(4):
            st = env.start_run("Silent", 0, f"v10_feat_{gi}")
            for _ in range(900):
                if st.get("decision") == "game_over":
                    break
                obs = encode_v4_obs(st, meta, vocab, cached_map=st.get("map"))
                assert obs["char_id"] == CHAR_TO_IDX["SILENT"], obs["char_id"]
                if st.get("decision") == "card_reward":
                    deck_ids = [c.get("id") for c in (st.get("player") or {}).get("deck") or []]
                    cards = {int(c.get("index", i)): c for i, c in enumerate(st.get("cards") or [])}
                    for ai, (cmd, args) in enumerate(obs["act_payloads"]):
                        if cmd != "select_card_reward":
                            continue
                        c = cards[int(args["card_index"])]
                        exp_cp = min(deck_ids.count(c["id"]), 3) / 3.0
                        v = obs["act_v5"][ai]
                        assert abs(v[9] - exp_cp) < 1e-6 and v[10] == (1.0 if exp_cp > 0 else 0.0), (c["id"], v[9:], exp_cp)
                        pool = (meta.get_card(c["id"]).pool if meta.get_card(c["id"]) else "")
                        assert v[11] == (1.0 if pool in ("IRONCLAD_CARD_POOL", "DEFECT_CARD_POOL", "REGENT_CARD_POOL", "NECROBINDER_CARD_POOL", "FOOL_CARD_POOL") else 0.0), (c["id"], pool, v[11])
                        seen += 1
                auto = maybe_auto_step_trivial_reward(st, meta)
                st = env.step(*auto) if auto is not None else env.step(*obs["act_payloads"][0])
    assert seen >= 6, seen
    print(f"[PASS] Silent char_id + draft ownership features verified on {seen} reward candidates")


def test_tiny_ladder_end_to_end() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="v10_ladder_test_"))
    orig = v10_ladder.LADDER_STAGES
    try:
        # Force an easy S0 gate so the promotion path S0 -> S1 is exercised
        stages = [dict(s) for s in orig]
        stages[0]["gate"] = 0.0
        v10_ladder.LADDER_STAGES = tuple(stages)
        res = v10_ladder.run_v10_ladder(
            meta_path=REPO_ROOT / "data/meta/latest.json",
            out_dir=tmp / "out",
            fdr_dir=tmp / "fdr",
            dll_path=DLL,
            init_v7_ckpt=str(INIT_CK),
            character="Silent",
            iters=3,
            games_per_iter=12,
            group_k=4,
            eval_every=1,
            eval_target_games=4,
            eval_a0_games=2,
            eval_a10_games=2,
            min_stage_iters=1,
            num_workers=2,
            envs_per_worker=3,
            batch_size=128,
            ppo_epochs=1,
            optimizer_type="adamw",
            run_tag="v10_test",
            device_req="cpu",
        )
        st = json.loads((tmp / "out" / "v10_test_state.json").read_text())
        assert st["last_iter"] == 3, st
        assert st["stage_idx"] >= 1 and st["stage_history"], st
        hist = [json.loads(x) for x in (tmp / "out" / "sprint_v10_test_history.jsonl").read_text().splitlines()]
        assert any(h.get("promoted") for h in hist), "no promotion recorded"
        model, _, _ = load_v7_checkpoint(tmp / "out" / "v10_test_latest.pt", torch.device("cpu"))
        nan_cnt = sum(int((~torch.isfinite(p)).sum().item()) for p in model.parameters())
        assert nan_cnt == 0, nan_cnt
        print(f"[PASS] tiny ladder end-to-end: {res} | promoted at iter {[h['iter'] for h in hist if h.get('promoted')]}")
    finally:
        v10_ladder.LADDER_STAGES = orig
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_stage_mix_and_reinit()
    test_silent_draft_features()
    test_tiny_ladder_end_to_end()
    print("ALL BRAIN V10 LADDER TESTS PASSED!")
