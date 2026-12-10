#!/usr/bin/env python3
"""Standalone Model Soup CLI for Brain v7/v8 checkpoints.

Uniformly averages 2+ compatible Brain v7/v8 `.pt` checkpoints in FP64 (with 0-NaN verification),
saves the merged checkpoint, and optionally benchmarks it on held-out strict No-SL seeds.

Example:
  python scripts/model_soup_v7.py --out soup.pt ckpt1.pt ckpt2.pt ckpt3.pt
  python scripts/model_soup_v7.py --out soup.pt --eval-a0 50 --eval-a10 200 ckpt1.pt ckpt2.pt ckpt3.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import torch  # noqa: E402
from torch.distributions import Categorical  # noqa: E402

from sts2_ai.entity_model_v7 import save_v7_checkpoint  # noqa: E402
from sts2_ai.metadata import GameMetadata  # noqa: E402
from sts2_ai.mp_pool import MultiProcSts2Pool  # noqa: E402
from sts2_ai.ppo_trainer import detect_device, packed_np_to_torch_obs, summarize_runs  # noqa: E402
from sts2_ai.v7_trainer import average_v7_checkpoints, score_eval_metrics  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Uniform Model Soup for Brain v7/v8 checkpoints")
    ap.add_argument("ckpts", nargs="+", help="Two or more Brain v7/v8 .pt checkpoint paths")
    ap.add_argument("--out", required=True, help="Output path for the averaged soup .pt checkpoint")
    ap.add_argument("--use-ema", action="store_true", help="Prefer ema_state_dict when present in input checkpoints")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--eval-a0", type=int, default=0, help="Optional held-out A0 eval runs")
    ap.add_argument("--eval-a10", type=int, default=0, help="Optional held-out A10 eval runs")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    paths = [Path(p) for p in args.ckpts]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

    device, use_bf16 = detect_device(args.device)
    model, vocab, smeta = average_v7_checkpoints(paths, device, use_ema_if_present=args.use_ema)
    extra: dict = {**smeta}

    if args.eval_a0 > 0 or args.eval_a10 > 0:
        meta = GameMetadata(REPO_ROOT / "data/meta/latest.json")
        dll_path = REPO_ROOT / "prebuilt/Sts2Headless.dll"
        if not dll_path.exists():
            dll_path = REPO_ROOT / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
        eval_jobs = (
            [(f"heldout_a0_{i + 1:04d}", 0) for i in range(args.eval_a0)]
            + [(f"heldout_a10_{i + 1:04d}", 10) for i in range(args.eval_a10)]
        )

        def _fn(packed_obs: dict) -> tuple[list[int], list[float], list[float]]:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                batch = packed_np_to_torch_obs(packed_obs, device)
                logits, vals, _ = model(batch)
                logits_f = logits.float()
                aids_t = logits_f.argmax(dim=-1)
                logps_t = Categorical(logits=logits_f).log_prob(aids_t)
                packed_out = torch.stack([aids_t.float(), logps_t, vals.float()], dim=0).cpu().tolist()
            return [int(x) for x in packed_out[0]], packed_out[1], packed_out[2]

        t0 = time.perf_counter()
        with MultiProcSts2Pool(args.workers, args.envs_per_worker, meta, vocab, dll_path=dll_path, allow_debug=False) as pool:
            ev = pool.run_batch(eval_jobs, _fn, record_transitions=False, mode="eval", character=args.character, seed_rng=99999)
        sums = ev["summaries"]
        sa0 = summarize_runs([s for s in sums if s["ascension"] == 0], "SOUP HELD-OUT A0 (Strict No-SL)")
        sa10 = summarize_runs([s for s in sums if s["ascension"] == 10], "SOUP HELD-OUT A10 (Strict No-SL)")
        sc, a0_sc, a10_sc = score_eval_metrics(sa0, sa10, a10_mix=1.0 if args.eval_a0 == 0 else 0.35, is_pure_a10=(args.eval_a0 == 0))
        extra.update({"score": round(sc, 3), "a0_score": round(a0_sc, 3), "a10_score": round(a10_sc, 3), "a0": sa0, "a10": sa10})
        print(f"[SOUP EVAL] {len(eval_jobs)} runs in {time.perf_counter() - t0:.1f}s | score={sc:.2f} | a10_score={a10_sc:.2f}", flush=True)

    out_p = Path(args.out)
    save_v7_checkpoint(out_p, model, vocab, extra=extra)
    print(f"[SOUP SAVED] {out_p} | {json.dumps(smeta)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
