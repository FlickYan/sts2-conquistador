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


def bake_card_semantics(sd: dict[str, Any]) -> dict[str, Any]:
    """Fold v9.07 semantic-card adapters into plain embedding tables (exact, no C# matrix math needed).

    * `card_emb.weight += card_sem_table @ card_sem_state_proj.weight.T`  (used everywhere a card is embedded)
    * `card_emb_macro_delta.weight = card_sem_table @ card_sem_macro_proj.weight.T`  (added by the C# engine to
      card-kind action candidates outside combat; omitted when the macro adapter is still all-zero)
    The raw `card_sem_*` tensors are dropped from the export.
    """
    if "card_sem_table" not in sd:
        return sd
    import torch

    out = {k: v for k, v in sd.items() if not k.startswith("card_sem_")}
    tab = sd["card_sem_table"].detach().to(torch.float64)
    w_state = sd["card_sem_state_proj.weight"].detach().to(torch.float64)
    w_macro = sd["card_sem_macro_proj.weight"].detach().to(torch.float64)
    emb = sd["card_emb.weight"].detach()
    out["card_emb.weight"] = (emb.to(torch.float64) + tab @ w_state.T).to(emb.dtype)
    if bool((w_macro != 0).any()):
        out["card_emb_macro_delta.weight"] = (tab @ w_macro.T).to(emb.dtype)
    return out


def export_v4_checkpoint(
    ckpt_path: Path,
    out_path: Path,
    tag: str | None = None,
    use_fp16: bool | None = None,
) -> dict[str, Any]:
    import torch

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd: dict[str, torch.Tensor] = payload.get("ema_state_dict") or payload["state_dict"]
    sd = bake_card_semantics(sd)
    cfg: dict[str, Any] = payload["config"]
    vocab: dict[str, dict[str, int]] = payload["vocab"]

    is_v7 = ("combat_actor.act_proj.0.weight" in sd) or (cfg.get("arch") == "v7_decoupled")
    if use_fp16 is None:
        # Default compact FP16 (version=2) for 7.5M+ v7 models (~15MB), classic FP32 (version=1) for v4/v5/v6
        use_fp16 = bool(is_v7)

    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    n_layers = int(cfg["n_layers"])
    ff_dim = int(cfg["ff_dim"])

    act_proj_key = "combat_actor.act_proj.0.weight" if is_v7 else "act_proj.0.weight"
    global_num_dim = int(sd["global_proj.0.weight"].shape[1]) - 16
    card_num_dim = int(sd["card_proj.0.weight"].shape[1]) - 64 - 16
    enemy_num_dim = int(sd["enemy_proj.0.weight"].shape[1]) - 48 - 33
    relic_num_dim = int(sd["relic_proj.0.weight"].shape[1]) - 48
    potion_num_dim = int(sd["potion_proj.0.weight"].shape[1]) - 32
    action_num_dim = int(sd[act_proj_key].shape[1]) - 32 - 16 - 64 - 48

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

    packed: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for k, tensor in sd.items():
        t_cpu = tensor.detach().cpu().contiguous()
        # In S2V4 version=2, store 2D weight/embedding matrices in float16 (dtype=1) while keeping
        # 1D biases, LayerNorm scales, and ReZero gates in exact float32 (dtype=0).
        if use_fp16 and t_cpu.ndim >= 2 and t_cpu.numel() >= 256:
            t_out = t_cpu.to(torch.float16)
            dtype_code = 1
        else:
            t_out = t_cpu.to(torch.float32)
            dtype_code = 0
        packed.append((k, tuple(t_out.shape), dtype_code, t_out.numpy().tobytes()))

    fmt_version = 2 if use_fp16 else 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(b"S2V4")
        fh.write(
            struct.pack(
                "<11i",
                fmt_version,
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
        for name, shape, dtype_code, raw_bytes in packed:
            _write_str(fh, name)
            fh.write(struct.pack("<i", len(shape)))
            for dim in shape:
                fh.write(struct.pack("<i", int(dim)))
            if fmt_version >= 2:
                fh.write(struct.pack("<B", dtype_code))
            fh.write(raw_bytes)

    a0 = payload.get("a0") or {}
    return {
        "tag": tag,
        "arch": "v7_decoupled" if is_v7 else "v4_unified",
        "format_version": fmt_version,
        "fp16_weights": bool(use_fp16),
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
        "ckpt_score": payload.get("best_score", payload.get("score")),
        "a0_wr_pct": a0.get("win_rate_pct"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=REPO_ROOT / "checkpoints/universal_runs/ckpts_v5_02_a0/v5_02_best.pt",
        help="Input Unified Entity Transformer .pt checkpoint (v4/v5/v6 or v7_decoupled)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "checkpoints/policy.sts2w",
        help="Output S2V4 binary weights path",
    )
    ap.add_argument("--tag", type=str, default=None, help="Short human-readable version tag")
    ap.add_argument("--fp16", action="store_true", help="Force compact S2V4 v2 FP16 weight storage")
    ap.add_argument("--fp32", action="store_true", help="Force classic S2V4 v1 FP32 weight storage")
    args = ap.parse_args()

    use_fp16: bool | None = None
    if args.fp16:
        use_fp16 = True
    elif args.fp32:
        use_fp16 = False

    info = export_v4_checkpoint(args.ckpt, args.out, args.tag, use_fp16=use_fp16)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
