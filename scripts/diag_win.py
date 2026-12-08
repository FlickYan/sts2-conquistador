"""Fast Windows diagnostic: pinpoint why ~25% of A0 games fail to complete on Windows."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

import torch

from sts2_ai.entity_model import Sts2UnifiedEntityAgent, load_v4_state_dict_compat
from sts2_ai.entity_obs import encode_v4_obs, maybe_auto_step_trivial_reward
from sts2_ai.entity_vocab import EntityVocab
from sts2_ai.env import Sts2HeadlessEnv
from sts2_ai.metadata import GameMetadata
from sts2_ai.ppo_trainer import packed_np_to_torch_obs
from sts2_ai.mp_pool import _pack_obs_batch


def run_probe(model: Sts2UnifiedEntityAgent, meta: GameMetadata, vocab: EntityVocab, device: torch.device, use_bf16: bool, n_games: int = 12) -> None:
    dll_p = REPO / "prebuilt/Sts2Headless.dll"
    if not dll_p.exists():
        dll_p = REPO / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"

    comp = act2 = act3 = wins = 0
    floors: list[int] = []
    incomp_details: list[str] = []
    err_samples: list[str] = []

    with Sts2HeadlessEnv(dll_path=dll_p, quiet=True, lang="en", allow_debug=False) as env:
        for i in range(1, n_games + 1):
            seed = f"heldout_a0_{i:04d}"
            st = env.start_run("Ironclad", 0, seed)
            steps = 0
            errs = 0
            act_map = None
            act_map_act = 0
            cur_coord = None
            last_cmd = ""
            last_dec = ""
            while st.get("decision") != "game_over" and steps < 2200:
                if st.get("type") == "error":
                    errs += 1
                    if len(err_samples) < 8:
                        err_samples.append(f"{seed}@s{steps} after {last_dec}/{last_cmd}: {st.get('message') or st}")
                    if errs >= 5:
                        break
                    st = env.step("leave_room" if errs >= 2 else "proceed")
                    steps += 1
                    continue
                ctx = st.get("context") or {}
                cur_act = int(ctx.get("act", st.get("act", 1)))
                if st.get("map") and (act_map is None or cur_act != act_map_act):
                    act_map = st.get("map")
                    act_map_act = cur_act
                if st.get("map"):
                    cc = (st.get("map") or {}).get("current_coord")
                    if isinstance(cc, dict) and "col" in cc and "row" in cc:
                        cur_coord = (int(cc["col"]), int(cc["row"]))
                elif cur_act != act_map_act:
                    act_map = None
                    cur_coord = None

                auto = maybe_auto_step_trivial_reward(st, meta)
                if auto is not None:
                    last_dec = str(st.get("decision"))
                    last_cmd = f"auto:{auto[0]}"
                    st = env.step(*auto)
                    steps += 1
                    continue

                obs = encode_v4_obs(st, meta, vocab, cached_map=act_map, cur_coord=cur_coord)
                packed = _pack_obs_batch([obs])
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    batch = packed_np_to_torch_obs(packed, device)
                    logits, _, _ = model(batch)
                    aid = int(logits.float().argmax(dim=-1).item())
                cmd, args = obs["act_payloads"][aid]
                last_dec = str(st.get("decision"))
                last_cmd = f"{cmd}({args})"
                if cmd == "select_map_node" and args and "col" in args and "row" in args:
                    cur_coord = (int(args["col"]), int(args["row"]))
                st = env.step(cmd, args)
                steps += 1

            ctx = st.get("context") or {}
            a = int(ctx.get("act", st.get("act", 1)))
            fl = int(ctx.get("floor", st.get("floor", 0)))
            tfl = (a - 1) * 17 + fl
            floors.append(tfl)
            is_comp = st.get("decision") == "game_over"
            if is_comp:
                comp += 1
            else:
                incomp_details.append(f"{seed}: act={a} fl={fl} steps={steps} errs={errs} dec={st.get('decision')} last={last_dec}/{last_cmd}")
            if a >= 2:
                act2 += 1
            if a >= 3:
                act3 += 1
            if st.get("victory"):
                wins += 1

    print(f"\n=== bf16={use_bf16} ({n_games} games) ===")
    print(f"completed={comp}/{n_games} | wins={wins} | act2={act2}/{n_games} | act3={act3}/{n_games} | avg_fl={sum(floors)/len(floors):.1f}")
    print(f"err_samples ({len(err_samples)}):")
    for e in err_samples:
        print(" ", e)
    print(f"incomp ({len(incomp_details)}):")
    for d in incomp_details[:6]:
        print(" ", d)


def main() -> None:
    meta = GameMetadata(REPO / "data/meta/latest.json")
    ckpt_candidates = [
        REPO / "checkpoints/universal_runs/ckpts_v6_01_a0/init_downloaded.pt",
        REPO / "checkpoints/universal_runs/ckpts_v6_01_a0/v6_01_best.pt",
        REPO / "checkpoints/universal_runs/ckpts_v5_04_a0/v5_04_best.pt",
    ]
    ckpt_p = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_p is None:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_candidates}")
    print(f"Using ckpt: {ckpt_p}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_p, map_location=device, weights_only=True)
    cfg = payload["config"]
    vocab = EntityVocab.from_dict(payload["vocab"]) if "vocab" in payload else EntityVocab.from_metadata(meta)
    model = Sts2UnifiedEntityAgent(
        vocab_sizes=cfg["vocab_sizes"],
        d_model=int(cfg.get("d_model", 192)),
        n_heads=int(cfg.get("n_heads", 6)),
        n_layers=int(cfg.get("n_layers", 4)),
        ff_dim=int(cfg.get("ff_dim", 512)),
    ).to(device)
    load_v4_state_dict_compat(model, payload["state_dict"])
    model.eval()

    run_probe(model, meta, vocab, device, use_bf16=True, n_games=12)
    run_probe(model, meta, vocab, device, use_bf16=False, n_games=12)


if __name__ == "__main__":
    main()
