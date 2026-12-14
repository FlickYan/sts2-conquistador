"""Brain v9.07 unit tests: LLM card semantics (Part A) + archetype-consistent exploration (Part B).

All tests are engine-free (no .NET / game DLLs needed):
  1. STS2 SmartFormat card-text renderer resolves every card template in data/meta.
  2. CardSemantics -> vocab-aligned model table + archetype affinity matrix (+ config fallback).
  3. Zero-shock surgery: attaching semantics is bit-exact; macro adapter never touches combat logits.
  4. Checkpoint round-trip + offline surgery script keep EMA state loadable.
  5. Export baking (`bake_card_semantics`) reproduces the PyTorch card embeddings exactly.
  6. Stage-B behaviour policy: exact archetype-prior mixture probabilities and log-probs.
  7. Stage-B freeze trains `card_sem_macro_proj` with `macro_actor`, never `card_sem_state_proj`.
  8. `_pack_obs_batch` forwards `explore_arch` only when given.
  9. build_card_semantics.py end-to-end against an in-process mock OpenAI-compatible server.
"""
from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2_ai.card_semantics import (  # noqa: E402
    MAX_ARCH_SLOTS,
    ROLE_NAMES,
    CardSemantics,
    archetype_matrix_from_config,
    attach_semantics_to_model,
    render_card_text,
)
from sts2_ai.entity_model_v7 import Sts2UnifiedEntityAgentV7, load_v7_checkpoint, save_v7_checkpoint  # noqa: E402
from sts2_ai.entity_vocab import ACTION_TYPE_TO_IDX, ENTITY_KIND_TO_IDX, EntityVocab  # noqa: E402
from sts2_ai.metadata import GameMetadata  # noqa: E402
from sts2_ai.mp_pool import _pack_obs_batch  # noqa: E402
from sts2_ai.v9_macro_ladder import compute_stage_b_behaviour, freeze_combat_and_trunk, unfreeze_all  # noqa: E402
from test_v7_modules import _make_synthetic_batch, _mock_vocab_sizes  # noqa: E402

META_PATH = REPO_ROOT / "data/meta/latest.json"


def _small_model(card_sem_dim: int = 0) -> Sts2UnifiedEntityAgentV7:
    torch.manual_seed(7)
    return Sts2UnifiedEntityAgentV7(_mock_vocab_sizes(), d_model=128, n_heads=4, n_layers=2, ff_dim=256, dropout=0.0, card_sem_dim=card_sem_dim).eval()


def _macro_card_batch(bsz: int = 8) -> dict[str, torch.Tensor]:
    flags = [i % 2 == 0 for i in range(bsz)]  # even rows combat, odd rows macro
    b = _make_synthetic_batch(bsz, flags, seed=11)
    b["act_ent_kinds"][:, :6] = ENTITY_KIND_TO_IDX["card"]
    b["act_ent_ids"][:, :6] = torch.arange(2, 8).unsqueeze(0).expand(bsz, -1)
    return b


def _random_table(n: int, d: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 1.0, size=(n, d)).astype(np.float32)
    t[:, 0] = 1.0
    t[0] = 0.0
    return t


# ---------------------------------------------------------------------------------------------
def test_render_every_card_template() -> None:
    raw = json.loads(META_PATH.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in raw["cards"]}
    for c in raw["cards"]:
        for up in (False, True):
            txt = render_card_text(c, upgraded=up)
            assert "{" not in txt and "}" not in txt, (c["id"], up, txt)
    assert render_card_text(by_id["CARD.BASH"]) == "Deal 8 damage. Apply 2 Vulnerable."
    assert render_card_text(by_id["CARD.BASH"], upgraded=True) == "Deal 10 damage. Apply 3 Vulnerable."
    assert "next Attack is played" in render_card_text(by_id["CARD.ONE_TWO_PUNCH"])
    assert "next 2 Attacks are played" in render_card_text(by_id["CARD.ONE_TWO_PUNCH"], upgraded=True)
    assert "to ALL enemies twice" in render_card_text(by_id["CARD.ASTRAL_PULSE"])
    assert "Skills cost 0 [Energy]" in render_card_text(by_id["CARD.CORRUPTION"])
    assert "Take 50% more damage" in render_card_text(by_id["CARD.TANK"])


def _write_fake_semantics(tmp: Path, with_embed: bool = True) -> tuple[Path, EntityVocab]:
    meta = GameMetadata(META_PATH)
    vocab = EntityVocab.from_metadata(meta)
    arch = json.loads((REPO_ROOT / "configs/card_archetypes.json").read_text(encoding="utf-8"))["IRONCLAD"]
    names = [a["name"] for a in arch]
    rng = random.Random(0)
    cards = {}
    for cid in ["CARD.BARRICADE", "CARD.BODY_SLAM", "CARD.DEMON_FORM", "CARD.CORRUPTION"]:
        cards[cid] = {
            "roles": {r: round(rng.random(), 3) for r in ROLE_NAMES},
            "arch": {"IRONCLAD": {nm: (0.9 if cid in a["core_cards"] else 0.1) for nm, a in zip(names, arch)}},
            "tags": [], "summary": "", "n_samples": 3, "role_std": 0.1,
        }
    payload = {"model": "fake", "role_dims": list(ROLE_NAMES), "archetypes": {"IRONCLAD": arch}, "cards": cards}
    if with_embed:
        payload["embeddings"] = {"dim": 4, "cards": {cid: [0.1, -0.2, 0.3, 0.0] for cid in cards}}
    p = tmp / "sem.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p, vocab


def test_semantics_table_and_archetype_matrix(tmp_path: Path) -> None:
    p, vocab = _write_fake_semantics(tmp_path)
    sem = CardSemantics.load(p)
    assert sem.feature_dim() == 1 + len(ROLE_NAMES) + MAX_ARCH_SLOTS + 4
    tab = sem.table_for_vocab(vocab.cards, "Ironclad")
    assert tab.shape == (max(vocab.cards.values()) + 1, sem.feature_dim())
    i_bar = vocab.cards["CARD.BARRICADE"]
    assert tab[i_bar, 0] == 1.0 and tab[vocab.cards["CARD.BASH"]].sum() == 0.0 and tab[0].sum() == 0.0
    names, mat = sem.arch_matrix(vocab.cards, "Ironclad")
    j_tank = names.index("barricade_tank")
    assert abs(mat[i_bar, j_tank] - 0.9) < 1e-6 and abs(mat[vocab.cards["CARD.DEMON_FORM"], j_tank] - 0.1) < 1e-6
    # LLM-free fallback prior from configs/card_archetypes.json
    names2, mat2 = archetype_matrix_from_config(vocab.cards, "Ironclad")
    assert names2 == names and mat2[i_bar, j_tank] == 1.0 and mat2[vocab.cards["CARD.STRIKE_IRONCLAD"]].sum() == 0.0


def test_zero_shock_attach_is_bit_exact_and_macro_adapter_spares_combat() -> None:
    model = _small_model()
    batch = _macro_card_batch()
    with torch.no_grad():
        base = model(batch, return_v7=True)
        info = model.attach_card_semantics(_random_table(_mock_vocab_sizes()["cards"], 36))
        after = model(batch, return_v7=True)
    assert info["status"] == "attached" and model.card_sem_dim == 36
    for f in ("logits", "v_macro", "w_combat", "aux_logits", "hp_logit"):
        assert torch.equal(getattr(base, f), getattr(after, f)), f

    in_c = batch["g_num"][:, 22] > 0.5
    with torch.no_grad():
        model.card_sem_macro_proj.weight.normal_(0.0, 0.5)
        m_out = model(batch, return_v7=True)
    assert torch.equal(m_out.logits[in_c], base.logits[in_c]), "macro adapter leaked into combat logits"
    assert torch.equal(m_out.v_macro, base.v_macro) and torch.equal(m_out.w_combat, base.w_combat)
    assert not torch.allclose(m_out.logits[~in_c], base.logits[~in_c]), "macro adapter had no effect on macro rows"

    with torch.no_grad():
        model.card_sem_state_proj.weight.normal_(0.0, 0.5)
        s_out = model(batch, return_v7=True)
    assert not torch.allclose(s_out.logits[in_c], base.logits[in_c])  # state adapter is meant to reach everything


def test_checkpoint_roundtrip_and_surgery_script(tmp_path: Path) -> None:
    import attach_card_semantics as surgery

    p_sem, _ = _write_fake_semantics(tmp_path)
    vs = _mock_vocab_sizes()
    vocab = EntityVocab({k: {f"{k}_{i}": i for i in range(n)} for k, n in vs.items()})
    vocab.cards = {**{f"cards_{i}": i for i in range(vs["cards"])}, "CARD.BARRICADE": 5, "CARD.CORRUPTION": 6}

    model = _small_model()
    ema = copy.deepcopy(model)
    with torch.no_grad():
        ema.macro_actor.out_proj.weight.mul_(0.5)
    ck = tmp_path / "base.pt"
    save_v7_checkpoint(ck, model, vocab, extra={"iter": 3, "ema_state_dict": ema.state_dict()})

    out = tmp_path / "sem.pt"
    argv = sys.argv
    sys.argv = ["attach_card_semantics.py", "--ckpt", str(ck), "--out", str(out), "--semantics", str(p_sem)]
    try:
        assert surgery.main() == 0
    finally:
        sys.argv = argv

    m2, _, pl = load_v7_checkpoint(out, torch.device("cpu"))
    m2.eval()  # same (fast-path) kernels as the reference model
    assert pl["config"]["card_sem_dim"] == m2.card_sem_dim > 0 and pl["iter"] == 3
    assert float(m2.card_sem_table[5, 0]) == 1.0 and float(m2.card_sem_table[6, 0]) == 1.0
    e2 = copy.deepcopy(m2).eval()
    e2.load_state_dict(pl["ema_state_dict"])  # EMA must stay loadable after surgery
    batch = _macro_card_batch()
    with torch.no_grad():
        assert torch.equal(m2(batch, return_v7=True).logits, model(batch, return_v7=True).logits)
        assert torch.equal(e2(batch, return_v7=True).logits, ema(batch, return_v7=True).logits)


def test_export_bake_matches_pytorch_embeddings() -> None:
    from export_policy_for_mod import bake_card_semantics

    model = _small_model()
    model.attach_card_semantics(_random_table(_mock_vocab_sizes()["cards"], 36))
    sd0 = {k: v.clone() for k, v in model.state_dict().items()}
    assert "card_emb_macro_delta.weight" not in bake_card_semantics(sd0)  # zero macro adapter -> nothing extra
    with torch.no_grad():
        model.card_sem_state_proj.weight.normal_(0.0, 0.3)
        model.card_sem_macro_proj.weight.normal_(0.0, 0.3)
    baked = bake_card_semantics(model.state_dict())
    assert not any(k.startswith("card_sem_") for k in baked)
    ids = torch.arange(0, _mock_vocab_sizes()["cards"])
    with torch.no_grad():
        ref = model._card_vec(ids)
        ref_macro = ref + model.card_sem_macro_proj(model.card_sem_table[ids])
    assert torch.allclose(baked["card_emb.weight"][ids], ref, atol=1e-5)
    assert torch.allclose(baked["card_emb.weight"][ids] + baked["card_emb_macro_delta.weight"][ids], ref_macro, atol=1e-5)

    # A plain (no-semantics) model carrying the baked state-path embedding reproduces combat logits exactly
    plain = _small_model()
    plain.load_state_dict({k: v for k, v in baked.items() if k != "card_emb_macro_delta.weight"})
    with torch.no_grad():
        model.card_sem_macro_proj.weight.zero_()
        b = _macro_card_batch()
        assert torch.allclose(plain(b, return_v7=True).logits, model(b, return_v7=True).logits, atol=1e-4)


def test_stage_b_archetype_prior_probabilities() -> None:
    bsz, k = 4, 8
    g_num = torch.zeros((bsz, 64))
    g_num[0, 22] = 1.0      # row 0: combat -> greedy
    g_num[1:, 30] = 1.0     # rows 1..3: card_reward
    logits = torch.randn((bsz, k), generator=torch.Generator().manual_seed(0))
    act_mask = torch.zeros((bsz, k), dtype=torch.bool)
    act_mask[:, :4] = True
    act_types = torch.full((bsz, k), ACTION_TYPE_TO_IDX["select_card_reward"])
    act_types[:, 3] = ACTION_TYPE_TO_IDX["skip_card_reward"]
    act_eids = torch.tensor([[2, 3, 4, 0] + [0] * 4] * bsz)
    aff = torch.zeros((10, 2))
    aff[2, 0], aff[3, 1], aff[4, 0] = 1.0, 1.0, 0.5
    goal = torch.tensor([1, 1, 2, 0])

    torch.manual_seed(1)
    aids, blp = compute_stage_b_behaviour(
        logits, g_num, act_mask, card_temp=1.5, card_eps=0.2,
        explore_arch=goal, arch_aff=aff, act_types=act_types, act_eids=act_eids,
        arch_eps=0.4, arch_beta=5.0, arch_skip_score=0.3,
    )
    assert int(aids[0]) == int(logits[0, :4].argmax())

    def expected(row: int) -> torch.Tensor:
        pi = torch.softmax(logits[row, :4] / 1.5, dim=-1)
        if int(goal[row]) == 0:
            return 0.8 * pi + 0.2 * torch.full((4,), 0.25)
        col = int(goal[row]) - 1
        score = torch.tensor([aff[2, col], aff[3, col], aff[4, col], 0.3])
        return 0.6 * pi + 0.4 * torch.softmax(5.0 * score, dim=-1)

    for r in (1, 2, 3):
        p = expected(r)
        assert abs(float(blp[r]) - float(torch.log(p[int(aids[r])]))) < 1e-5, r

    # Goal-1 rows must favour card id 2 (affinity 1.0) far more often than plain eps rows
    torch.manual_seed(2)
    rep = 4000
    aids_m, _ = compute_stage_b_behaviour(
        logits[1:2].repeat(rep, 1) * 0.0, g_num[1:2].repeat(rep, 1), act_mask[1:2].repeat(rep, 1),
        card_temp=1.0, card_eps=0.0, explore_arch=torch.ones(rep, dtype=torch.long), arch_aff=aff,
        act_types=act_types[1:2].repeat(rep, 1), act_eids=act_eids[1:2].repeat(rep, 1), arch_eps=1.0, arch_beta=5.0,
        arch_skip_score=0.3,
    )
    frac_core = float((aids_m == 0).float().mean())
    assert frac_core > 0.6, frac_core


def test_stage_b_freeze_trains_macro_semantic_adapter_only() -> None:
    model = _small_model(card_sem_dim=36)
    params = freeze_combat_and_trunk(model)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert "card_sem_macro_proj.weight" in names and "card_sem_state_proj.weight" not in names
    assert len(params) == len(names) and not any(n.startswith(("combat_actor.", "state_encoder.")) for n in names)
    unfreeze_all(model)


def test_pack_obs_batch_explore_arch() -> None:
    from sts2_ai.mp_pool import OBS_TENSOR_KEYS

    b = _make_synthetic_batch(2, [False, True])
    obs = [{k: b[k][i].numpy() for k in OBS_TENSOR_KEYS} for i in range(2)]
    assert "explore_arch" not in _pack_obs_batch(obs)
    pk = _pack_obs_batch(obs, [3, 0])
    assert pk["explore_arch"].tolist() == [3, 0] and pk["explore_arch"].dtype == np.int16


# ---------------------------------------------------------------------------------------------
class _MockLLM(BaseHTTPRequestHandler):
    def log_message(self, *a: object) -> None:  # silence
        pass

    def _send(self, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send({"data": [{"id": "mock-qwen"}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            self._send({"data": [{"index": i, "embedding": [float((i * 7 + j) % 5) for j in range(24)]} for i in range(len(body["input"]))]})
            return
        sch = body["response_format"]["json_schema"]["schema"]
        roles = {r: 7 for r in sch["properties"]["roles"]["properties"]}
        arch = {a: (9 if i == 0 else 2) for i, a in enumerate(sch["properties"]["archetypes"]["properties"])}
        txt = json.dumps({"roles": roles, "archetypes": arch, "tags": ["t"], "summary": "s"})
        self._send({"choices": [{"message": {"content": txt}} for _ in range(int(body.get("n", 1)))]})


def test_build_card_semantics_script_with_mock_server(tmp_path: Path) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLM)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out = tmp_path / "card_semantics.json"
        env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts/build_card_semantics.py"),
            "--base-url", f"http://127.0.0.1:{srv.server_address[1]}/v1", "--limit", "12", "--samples", "2",
            "--out", str(out), "--embed-model", "mock-emb", "--embed-dim", "4",
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, res.stdout + res.stderr
        sem = CardSemantics.load(out)
        assert sem.model_name == "mock-qwen" and len(sem.cards) >= 10 and sem.embed_dim == 4
        rec = next(iter(sem.cards.values()))
        assert abs(rec["roles"]["overall_power"] - 0.7) < 1e-6
        assert abs(rec["arch"]["IRONCLAD"][sem.archetype_names("Ironclad")[0]] - 0.9) < 1e-6
        assert (tmp_path / "card_semantics_report.md").exists()
        # Resume: a second run is served entirely from the jsonl cache
        res2 = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert res2.returncode == 0, res2.stdout + res2.stderr
    finally:
        srv.shutdown()
