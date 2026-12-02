#!/usr/bin/env python3
"""Pull trained Modal checkpoints and export pure-C# `.sts2w` weights for Sts2AssistantMod.

Binary format (`S2VN` v1) matches `src/Sts2AssistantMod/NeuralValueEngine.cs`:
  - 4 bytes ASCII magic: b"S2VN"
  - int32 version = 1
  - int32 card_dim, global_dim, d_model, n_heads, n_layers, num_tensors
  - For each tensor:
      int32 name_utf8_len, bytes name_utf8
      int32 ndim, int32 dims[ndim]
      float32[prod(dims)] raw little-endian payload

Usage:
  python3 scripts/export_weights_for_mod.py --pull
  python3 scripts/export_weights_for_mod.py --convert checkpoints/entity_value_v2_latest.pt --out checkpoints/entity_value.sts2w
"""
from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "checkpoints"


def resolve_modal() -> str:
    for cand in (
        "/Users/flicker/miniconda3/bin/modal",
        shutil.which("modal") or "",
    ):
        if cand and Path(cand).exists():
            return cand
    return "modal"


def write_sts2w(
    out_path: Path,
    card_dim: int,
    global_dim: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    tensors: dict[str, tuple[tuple[int, ...], bytes]],
) -> None:
    """Write named float32 tensors into S2VN v1 binary weight file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(b"S2VN")
        fh.write(struct.pack("<7i", 1, card_dim, global_dim, d_model, n_heads, n_layers, len(tensors)))
        for name, (shape, raw_f32) in tensors.items():
            nb = name.encode("utf-8")
            fh.write(struct.pack("<i", len(nb)))
            fh.write(nb)
            fh.write(struct.pack("<i", len(shape)))
            for dim in shape:
                fh.write(struct.pack("<i", int(dim)))
            fh.write(raw_f32)


def convert_pt_to_sts2w(pt_path: Path, out_path: Path) -> dict[str, Any]:
    """Convert a PyTorch Sts2EntityValueNet checkpoint (.pt) into `.sts2w`."""
    import torch

    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    sd = payload["state_dict"] if "state_dict" in payload else payload
    cfg = payload.get("config") or {}

    card_dim = int(sd["card_proj.0.weight"].shape[1])
    global_dim = int(sd["global_proj.0.weight"].shape[1])
    d_model = int(cfg.get("d_model", sd["card_proj.0.weight"].shape[0]))
    n_heads = int(cfg.get("n_heads", 4))
    n_layers = int(cfg.get("n_layers", 2))

    packed: dict[str, tuple[tuple[int, ...], bytes]] = {}
    for k, tensor in sd.items():
        t = tensor.detach().cpu().contiguous().to(torch.float32)
        packed[k] = (tuple(t.shape), t.numpy().tobytes())

    write_sts2w(out_path, card_dim, global_dim, d_model, n_heads, n_layers, packed)
    return {
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
        "card_dim": card_dim,
        "global_dim": global_dim,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "num_tensors": len(packed),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull", action="store_true", help="Download latest v2 checkpoints & cost ledger from Modal sts2-runs volume")
    parser.add_argument("--convert", type=Path, default=None, help="Convert a local .pt checkpoint to .sts2w")
    parser.add_argument("--out", type=Path, default=CKPT_DIR / "entity_value.sts2w", help="Output .sts2w path")
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if args.pull:
        modal = resolve_modal()
        for remote, local in (
            ("/ckpts_v2/entity_value_v2_latest.pt", CKPT_DIR / "entity_value_v2_latest.pt"),
            ("/ckpts_v2/combat_ppo_v2_latest.pt", CKPT_DIR / "combat_ppo_v2_latest.pt"),
            ("/ckpts_v2/sprint_history.jsonl", CKPT_DIR / "sprint_history.jsonl"),
            ("/cost_ledger.json", CKPT_DIR / "cost_ledger.json"),
        ):
            print(f"Downloading {remote} -> {local} ...")
            subprocess.run([modal, "volume", "get", "--force", "sts2-runs", remote, str(local)], check=False)

    if args.convert:
        info = convert_pt_to_sts2w(args.convert, args.out)
        print(f"Exported .sts2w: {info}")

    ledger = CKPT_DIR / "cost_ledger.json"
    if ledger.exists():
        print("\nLatest cost ledger:")
        print(ledger.read_text(encoding="utf-8")[-800:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
