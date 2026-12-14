#!/usr/bin/env python3
"""Brain v9.07: zero-shock surgery that adds LLM card semantics to any v7/v8/v9 checkpoint.

The output checkpoint has `config.card_sem_dim > 0`, a `card_sem_table` buffer and two zero-initialised
adapters (`card_sem_state_proj`, `card_sem_macro_proj`). Its outputs are bit-identical to the input
checkpoint until training moves the adapters, so it can be dropped into ANY trainer that loads via
`load_v7_checkpoint` (train_v7 / v8 arena / v9 ExIt / GRPO / macro ladder).

    python3 scripts/attach_card_semantics.py --ckpt runs/x_best.pt --out runs/x_best_sem.pt \
        --semantics data/semantics/card_semantics.json --character Ironclad
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def main() -> int:
    import torch

    from sts2_ai.card_semantics import attach_semantics_to_model
    from sts2_ai.entity_model_v7 import load_v7_checkpoint, save_v7_checkpoint

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--semantics", default=str(REPO_ROOT / "data/semantics/card_semantics.json"))
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--allow-resize", action="store_true", help="re-zero adapters if the table width changed")
    args = ap.parse_args()

    dev = torch.device("cpu")
    model, vocab, payload = load_v7_checkpoint(args.ckpt, dev)
    ema_sd = payload.get("ema_state_dict")
    ema_model = None
    if ema_sd is not None:
        ema_model = copy.deepcopy(model)
        ema_model.load_state_dict(ema_sd)

    _, info = attach_semantics_to_model(model, vocab.cards, args.semantics, args.character, allow_resize=args.allow_resize)
    extra = {k: v for k, v in payload.items() if k not in ("config", "vocab", "state_dict", "ema_state_dict")}
    if ema_model is not None:
        attach_semantics_to_model(ema_model, vocab.cards, args.semantics, args.character, allow_resize=args.allow_resize)
        extra["ema_state_dict"] = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
    extra["card_semantics"] = info
    save_v7_checkpoint(args.out, model, vocab, extra=extra)
    print(f"[attach_card_semantics] {args.ckpt} -> {args.out}: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
