#!/usr/bin/env python3
"""Build per-character structured data packs under `data/characters/` from `data/meta/latest.json`.

Prepares clean, version-adaptive metadata, mechanic tags, pools, and fixed No-SL
evaluation seed manifests for all playable STS2 characters so future per-character
No-SL training can launch immediately without re-extracting or hardcoding data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.metadata import GameMetadata

MECHANIC_SIGNATURES: dict[str, dict[str, tuple[str, ...]]] = {
    "IRONCLAD": {
        "strength": ("strength",),
        "exhaust": ("exhaust",),
        "self_damage": ("lose", "hp"),
        "block_body": ("block",),
        "vulnerable": ("vulnerable",),
    },
    "SILENT": {
        "poison": ("poison",),
        "shiv": ("shiv",),
        "discard": ("discard",),
        "sly": ("sly",),
        "weak": ("weak",),
    },
    "DEFECT": {
        "orb_channel": ("channel", "lightning", "frost", "dark", "plasma"),
        "orb_evoke": ("evoke",),
        "focus": ("focus",),
        "zero_cost": (),
    },
    "REGENT": {
        "stars": ("star",),
        "forge": ("forge", "sovereign"),
        "royal": ("crown", "monarch", "minion"),
    },
    "NECROBINDER": {
        "doom": ("doom",),
        "osty": ("osty", "summon"),
        "soul": ("soul",),
        "exhaust": ("exhaust",),
    },
    "FOOL": {
        "chaos_random": ("random",),
        "transform": ("transform",),
        "retain": ("retain",),
    },
}

SHARED_CARD_POOLS = {
    "COLORLESS_CARD_POOL",
    "CURSE_CARD_POOL",
    "STATUS_CARD_POOL",
    "EVENT_CARD_POOL",
    "TOKEN_CARD_POOL",
    "QUEST_CARD_POOL",
}


def detect_tags(card: dict[str, Any], entry: str) -> list[str]:
    desc = (card.get("desc_en") or "").lower()
    kws = [k.lower() for k in (card.get("keywords") or [])]
    tags: list[str] = []
    sigs = MECHANIC_SIGNATURES.get(entry, {})
    for tag, words in sigs.items():
        if tag == "zero_cost":
            if int(card.get("cost", 1)) == 0 and not card.get("is_x_cost"):
                tags.append(tag)
        elif tag == "stars" and int(card.get("star_cost") or 0) > 0:
            tags.append(tag)
        elif any(w in desc or w in kws for w in words):
            tags.append(tag)
    if card.get("target_type") in ("AllEnemies", "RandomEnemy") or "all enemies" in desc:
        tags.append("aoe")
    if card.get("type") == "Power":
        tags.append("power")
    return sorted(set(tags))


def main() -> int:
    meta_path = REPO_ROOT / "data/meta/latest.json"
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    version = (raw.get("release_info") or {}).get("version", "unknown")
    _ = GameMetadata(meta_path)  # validate full feature parsing

    out_dir = REPO_ROOT / "data/characters"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cards = raw.get("cards", [])
    all_relics = raw.get("relics", [])
    all_potions = raw.get("potions", [])
    all_powers = raw.get("powers", [])

    index_rows: list[dict[str, Any]] = []

    for ch in raw.get("characters", []):
        entry = ch["entry"]
        slug = entry.lower()
        c_pool = ch.get("card_pool")
        r_pool = ch.get("relic_pool")
        p_pool = ch.get("potion_pool")

        char_cards = []
        tag_counts: dict[str, int] = {}
        for c in all_cards:
            if c.get("pool") == c_pool:
                tags = detect_tags(c, entry)
                for t in tags:
                    tag_counts[t] = tag_counts.get(t, 0) + 1
                item = dict(c)
                item["mechanic_tags"] = tags
                char_cards.append(item)

        shared_cards = [c for c in all_cards if c.get("pool") in SHARED_CARD_POOLS]
        char_relics = [r for r in all_relics if r.get("pool") == r_pool]
        shared_relics = [r for r in all_relics if r.get("pool") in ("SHARED_RELIC_POOL", "EVENT_RELIC_POOL")]
        char_potions = [p for p in all_potions if p.get("pool") == p_pool]
        shared_potions = [p for p in all_potions if p.get("pool") in ("SHARED_POTION_POOL", "EVENT_POTION_POOL")]

        pack = {
            "schema_version": "1.0",
            "game_version": version,
            "character": ch,
            "training_status": "active" if entry == "IRONCLAD" else "prepared_not_started",
            "counts": {
                "character_cards": len(char_cards),
                "shared_cards": len(shared_cards),
                "character_relics": len(char_relics),
                "shared_relics": len(shared_relics),
                "character_potions": len(char_potions),
                "shared_potions": len(shared_potions),
                "total_powers": len(all_powers),
            },
            "mechanic_tag_counts": dict(sorted(tag_counts.items())),
            "eval_seed_manifest": {
                "a10_heldout_200": [f"heldout_{slug}_a10_{i + 1:04d}" for i in range(200)],
                "a0_heldout_100": [f"heldout_{slug}_a0_{i + 1:04d}" for i in range(100)],
            },
            "character_cards": char_cards,
            "character_relics": char_relics,
            "character_potions": char_potions,
        }

        pack_path = out_dir / f"{slug}.json"
        pack_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")

        index_rows.append({
            "entry": entry,
            "slug": slug,
            "title_zh": ch.get("title_zh"),
            "title_en": ch.get("title_en"),
            "starting_hp": ch.get("starting_hp"),
            "starting_deck_size": len(ch.get("starting_deck") or []),
            "starting_relics": ch.get("starting_relics"),
            "base_orb_slots": ch.get("base_orb_slots"),
            "character_cards": len(char_cards),
            "character_relics": len(char_relics),
            "character_potions": len(char_potions),
            "mechanic_tag_counts": dict(sorted(tag_counts.items())),
            "training_status": pack["training_status"],
            "pack_file": f"data/characters/{slug}.json",
        })
        print(
            f"  [OK] {entry:12s} ({ch.get('title_zh')}) | HP={ch.get('starting_hp')} | "
            f"cards={len(char_cards)} relics={len(char_relics)} potions={len(char_potions)} | "
            f"tags={tag_counts}"
        )

    index_path = out_dir / "index.json"
    index_path.write_text(
        json.dumps({"schema_version": "1.0", "game_version": version, "characters": index_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nExported {len(index_rows)} character packs -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
