#!/usr/bin/env python3
"""Export a trained Unified Entity Transformer checkpoint (.pt) into pure-C# `.sts2w` (S2V4 format).

Binary format (`S2V4` v1, carrying all 7 ReZero gates including v5 `g_v5` / `act_v5` tensors)
matched 1:1 by `src/Sts2AssistantMod/EntityPolicyEngine.cs`:
  - 4 bytes ASCII magic: b"S2V4"
  - int32 version = 1
  - int32 d_model, n_heads, n_layers, ff_dim
  - int32 global_num_dim, card_num_dim, enemy_num_dim, relic_num_dim, potion_num_dim, action_num_dim
  - UTF-8 length-prefixed string: model_tag (e.g. "Brain-v5.03-it28")
  - UTF-8 length-prefixed string: vocab_json (`{"cards":..., "monsters":..., "relics":..., "powers":..., "potions":..., "events":...}`)
  - UTF-8 length-prefixed string: meta_json (`{"potions": {...}, "relic_rarities": {...}}` for exact feature parity)
  - int32 num_tensors
  - For each tensor:
      int32 name_utf8_len, bytes name_utf8
      int32 ndim, int32 dims[ndim]
      float32[prod(dims)] raw little-endian payload

Usage:
  python scripts/export_policy_for_mod.py \
      --ckpt checkpoints/universal_runs/ckpts_v5_02_a0/v5_02_best.pt \
      --out checkpoints/policy.sts2w \
      --tag Brain-v5.02-it28
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.metadata import GameMetadata
from sts2_ai.potions import profile_potion


def _write_str(fh: Any, text: str) -> None:
    b = text.encode("utf-8")
    fh.write(struct.pack("<i", len(b)))
    fh.write(b)


def export_v4_checkpoint(ckpt_path: Path, out_path: Path, tag: str | None = None) -> dict[str, Any]:
    import torch

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd: dict[str, torch.Tensor] = payload.get("ema_state_dict") or payload["state_dict"]
    cfg: dict[str, Any] = payload["config"]
    vocab: dict[str, dict[str, int]] = payload["vocab"]

    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    n_layers = int(cfg["n_layers"])
    ff_dim = int(cfg["ff_dim"])

    global_num_dim = int(sd["global_proj.0.weight"].shape[1]) - 16
    card_num_dim = int(sd["card_proj.0.weight"].shape[1]) - 64 - 16
    enemy_num_dim = int(sd["enemy_proj.0.weight"].shape[1]) - 48 - 33
    relic_num_dim = int(sd["relic_proj.0.weight"].shape[1]) - 48
    potion_num_dim = int(sd["potion_proj.0.weight"].shape[1]) - 32
    action_num_dim = int(sd["act_proj.0.weight"].shape[1]) - 32 - 16 - 64 - 48

    if not tag:
        it = payload.get("iter", "?")
        stage = str(payload.get("stage", "a0")).upper()
        tag = f"{ckpt_path.stem}-{stage}-IT{it}"

    # Embed compact potion profiles & relic rarities from data/meta/latest.json for 100% live feature parity
    meta = GameMetadata()
    pot_table: dict[str, dict[str, Any]] = {}
    for pid in meta.potions:
        prof = profile_potion(pid, meta)
        pot_table[pid] = {
            "usage": prof.usage,
            "target_type": prof.target_type,
            "tier_value": round(float(prof.tier_value), 3),
            "damage": int(prof.damage),
            "is_aoe_damage": bool(prof.is_aoe_damage),
            "block": int(prof.block),
            "strength": int(prof.strength),
            "energy": int(prof.energy),
            "draw": int(prof.draw),
            "heal_pct_or_flat": round(float(prof.heal_pct_or_flat), 3),
            "is_max_hp": bool(prof.is_max_hp),
            "is_revive": bool(prof.is_revive),
            "utility_combat_value": round(float(prof.utility_combat_value), 3),
        }
    relic_rarities = {rid: str(rm.get("rarity", "")) for rid, rm in meta.relics.items()}

    vocab_json = json.dumps(vocab, ensure_ascii=False, separators=(",", ":"))
    meta_json = json.dumps(
        {"potions": pot_table, "relic_rarities": relic_rarities},
        ensure_ascii=False,
        separators=(",", ":"),
    )

    packed: list[tuple[str, tuple[int, ...], bytes]] = []
    for k, tensor in sd.items():
        t = tensor.detach().cpu().contiguous().to(torch.float32)
        packed.append((k, tuple(t.shape), t.numpy().tobytes()))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(b"S2V4")
        fh.write(
            struct.pack(
                "<11i",
                1,
                d_model,
                n_heads,
                n_layers,
                ff_dim,
                global_num_dim,
                card_num_dim,
                enemy_num_dim,
                relic_num_dim,
                potion_num_dim,
                action_num_dim,
            )
        )
        _write_str(fh, tag)
        _write_str(fh, vocab_json)
        _write_str(fh, meta_json)
        fh.write(struct.pack("<i", len(packed)))
        for name, shape, raw_f32 in packed:
            _write_str(fh, name)
            fh.write(struct.pack("<i", len(shape)))
            for dim in shape:
                fh.write(struct.pack("<i", int(dim)))
            fh.write(raw_f32)

    a0 = payload.get("a0") or {}
    return {
        "tag": tag,
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "ff_dim": ff_dim,
        "dims": {
            "global": global_num_dim,
            "card": card_num_dim,
            "enemy": enemy_num_dim,
            "relic": relic_num_dim,
            "potion": potion_num_dim,
            "action": action_num_dim,
        },
        "num_tensors": len(packed),
        "ckpt_iter": payload.get("iter"),
        "ckpt_score": payload.get("score"),
        "a0_wr_pct": a0.get("win_rate_pct"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=REPO_ROOT / "checkpoints/universal_runs/ckpts_v5_02_a0/v5_02_best.pt",
        help="Input Unified Entity Transformer .pt checkpoint",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "checkpoints/policy.sts2w",
        help="Output S2V4 binary weights path",
    )
    ap.add_argument("--tag", type=str, default=None, help="Short human-readable version tag")
    args = ap.parse_args()

    info = export_v4_checkpoint(args.ckpt, args.out, args.tag)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
