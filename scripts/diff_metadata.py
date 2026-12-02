#!/usr/bin/env python3
"""Compare two exported STS2 metadata snapshots and report balance/content changes.

Usage:
  python3 scripts/diff_metadata.py data/meta/v0.114.0.json data/meta/v0.115.0.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TRACKED_SECTIONS = {
    "cards": ("cost", "upgraded_cost", "type", "rarity", "target_type", "keywords", "upgraded_keywords", "vars", "upgraded_vars", "is_allowed_in_blitz"),
    "relics": ("rarity", "merchant_cost", "vars", "is_tradable"),
    "potions": ("rarity", "usage", "target_type", "vars"),
    "powers": ("type", "stack_type", "scales_in_multiplayer"),
    "monsters": ("min_hp", "max_hp"),
    "characters": ("starting_hp", "starting_gold", "max_energy"),
}


def diff_snapshots(old_path: Path, new_path: Path) -> dict:
    old = json.loads(old_path.read_text(encoding="utf-8"))
    new = json.loads(new_path.read_text(encoding="utf-8"))

    report: dict = {
        "old_version": (old.get("release_info") or {}).get("version", old_path.name),
        "new_version": (new.get("release_info") or {}).get("version", new_path.name),
        "sections": {},
    }

    for section, fields in TRACKED_SECTIONS.items():
        old_map = {item["id"]: item for item in old.get(section, [])}
        new_map = {item["id"]: item for item in new.get(section, [])}

        added = sorted(set(new_map) - set(old_map))
        removed = sorted(set(old_map) - set(new_map))
        changed = []
        for item_id in sorted(set(old_map) & set(new_map)):
            o, n = old_map[item_id], new_map[item_id]
            field_diffs = {}
            for f in fields:
                if o.get(f) != n.get(f):
                    field_diffs[f] = {"old": o.get(f), "new": n.get(f)}
            if field_diffs:
                changed.append({
                    "id": item_id,
                    "title_zh": n.get("title_zh") or n.get("name_zh"),
                    "title_en": n.get("title_en") or n.get("name_en"),
                    "changes": field_diffs,
                })

        report["sections"][section] = {
            "added": added,
            "removed": removed,
            "changed": changed,
        }
    return report


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python3 scripts/diff_metadata.py <old.json> <new.json>")
        return 1
    report = diff_snapshots(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"=== STS2 Metadata Diff: {report['old_version']} -> {report['new_version']} ===")
    total_changes = 0
    for sec, data in report["sections"].items():
        n_add, n_rem, n_chg = len(data["added"]), len(data["removed"]), len(data["changed"])
        total_changes += n_add + n_rem + n_chg
        if n_add or n_rem or n_chg:
            print(f"\n[{sec}] +{n_add} added, -{n_rem} removed, ~{n_chg} changed")
            for a in data["added"][:20]:
                print(f"  + {a}")
            for r in data["removed"][:20]:
                print(f"  - {r}")
            for c in data["changed"][:30]:
                label = c.get("title_zh") or c.get("title_en") or c["id"]
                print(f"  ~ {c['id']} ({label}): {json.dumps(c['changes'], ensure_ascii=False)}")
    if total_changes == 0:
        print("No tracked numerical/structural changes detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
