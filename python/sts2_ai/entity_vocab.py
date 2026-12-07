"""Version-Adaptive Entity Vocabulary for v4 Unified End-to-End Entity Transformer.

Builds deterministic ID maps directly from `data/meta/latest.json`:
  0 = <PAD>, 1 = <UNK>, 2..N+1 = sorted entity IDs from live ModelDb.

Eliminates card/monster/relic/power/potion/event blindness while preserving full
patch adaptability: when future STS2 patches add new entities, unknown IDs map
cleanly to <UNK> (1) and fall back to their continuous semantic attributes, while
existing IDs retain their learned embeddings via string-key remapping.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .metadata import GameMetadata

PAD_ID = 0
UNK_ID = 1

DECISION_TYPES = (
    "combat_play",
    "card_reward",
    "map_select",
    "rest_site",
    "shop",
    "event_choice",
    "card_select",
    "reward_screen",
    "other",
)
DECISION_TO_IDX = {d: i for i, d in enumerate(DECISION_TYPES)}

ACTION_TYPES = (
    "pad",
    "end_turn",
    "play_card",
    "use_potion",
    "select_card_reward",
    "skip_card_reward",
    "select_map_node",
    "rest_option",
    "buy_card",
    "buy_relic",
    "buy_potion",
    "remove_card",
    "leave_room",
    "event_option",
    "select_card",
    "skip_select",
    "claim_reward",
    "skip_rewards",
    "proceed",
)
ACTION_TYPE_TO_IDX = {a: i for i, a in enumerate(ACTION_TYPES)}

CHARACTER_IDS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARACTER_IDS)}  # 0 = unknown

# Entity kind tag for candidate action primary entity
ENTITY_KINDS = ("none", "card", "potion", "relic", "monster", "event", "map_node", "rest_opt", "reward")
ENTITY_KIND_TO_IDX = {k: i for i, k in enumerate(ENTITY_KINDS)}


class EntityVocab:
    """Bi-directional string <-> int vocabularies for all STS2 game entities."""

    def __init__(self, tables: dict[str, dict[str, int]]) -> None:
        self.cards: dict[str, int] = tables["cards"]
        self.monsters: dict[str, int] = tables["monsters"]
        self.relics: dict[str, int] = tables["relics"]
        self.powers: dict[str, int] = tables["powers"]
        self.potions: dict[str, int] = tables["potions"]
        self.events: dict[str, int] = tables["events"]

    @classmethod
    def from_metadata(cls, meta: GameMetadata) -> "EntityVocab":
        def build(keys: Any) -> dict[str, int]:
            m: dict[str, int] = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
            for idx, k in enumerate(sorted(set(str(x) for x in keys)), start=2):
                m[k] = idx
            return m

        card_keys = list(meta.cards.keys())
        monster_keys = list(meta.monsters.keys())
        relic_keys = list(meta.relics.keys())
        power_keys = list(meta.powers.keys())
        potion_keys = list(meta.potions.keys())
        event_keys = list(meta.events.keys()) + [
            str(e.get("title_en") or "") for e in meta.events.values() if e.get("title_en")
        ]

        return cls({
            "cards": build(card_keys),
            "monsters": build(monster_keys),
            "relics": build(relic_keys),
            "powers": build(power_keys),
            "potions": build(potion_keys),
            "events": build(event_keys),
        })

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "cards": self.cards,
            "monsters": self.monsters,
            "relics": self.relics,
            "powers": self.powers,
            "potions": self.potions,
            "events": self.events,
        }

    @classmethod
    def from_dict(cls, d: dict[str, dict[str, int]]) -> "EntityVocab":
        return cls(d)

    def sizes(self) -> dict[str, int]:
        # Reserve small headroom (+32) so minor patches don't require resizing embeddings
        return {
            "cards": max(self.cards.values(), default=1) + 32,
            "monsters": max(self.monsters.values(), default=1) + 16,
            "relics": max(self.relics.values(), default=1) + 24,
            "powers": max(self.powers.values(), default=1) + 24,
            "potions": max(self.potions.values(), default=1) + 16,
            "events": max(self.events.values(), default=1) + 16,
        }

    def card_id(self, cid: str | None) -> int:
        if not cid:
            return UNK_ID
        return self.cards.get(str(cid), UNK_ID)

    def monster_id(self, mid: str | None) -> int:
        if not mid:
            return UNK_ID
        return self.monsters.get(str(mid), UNK_ID)

    def relic_id(self, rid: str | None) -> int:
        if not rid:
            return UNK_ID
        return self.relics.get(str(rid), UNK_ID)

    def power_id(self, pid: str | None) -> int:
        if not pid:
            return UNK_ID
        return self.powers.get(str(pid), UNK_ID)

    def potion_id(self, pid: str | None) -> int:
        if not pid:
            return UNK_ID
        return self.potions.get(str(pid), UNK_ID)

    def event_id(self, eid: str | None) -> int:
        if not eid:
            return UNK_ID
        return self.events.get(str(eid), UNK_ID)
