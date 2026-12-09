"""Brain v7 Stage-1 Combat Arena: Stratified Pre-Combat Snapshot Bank.

Inspired by StS-Apotheosis's Stage-1 combat-focused curriculum, adapted cleanly to native
.NET 9 `Sts2Headless` `SerializableRun` checkpoints:
  - Harvests real pre-room combat snapshots across Act 1/2/3 Monsters, Elites, and Bosses
    (both A0 and A10, tagged by character so Stage B can extend cleanly to all 5 characters!).
  - Stratifies snapshots into balanced difficulty buckets so Act 3 Elites, Act 3 Bosses,
    and A10 Double-Bosses receive high training density instead of being drowned out by
    Act 1 hallway fights.
  - Supports portable `.tar.gz` archive export/import for seamless Hugging Face & Colab sync.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


BUCKET_ORDER = (
    "act1_elite_boss",
    "act2_elite_boss",
    "act3_combat",
    "act3_boss",
    "a10_high_pressure",
    "other",
)

DEFAULT_BUCKET_WEIGHTS: dict[str, float] = {
    "act1_elite_boss": 0.15,
    "act2_elite_boss": 0.25,
    "act3_combat": 0.20,
    "act3_boss": 0.25,
    "a10_high_pressure": 0.15,
    "other": 0.00,
}


def classify_combat_bucket(act: int, room_type: str, ascension: int) -> str:
    """Assign a pre-combat snapshot to its stratified Combat Arena curriculum bucket."""
    rt = str(room_type or "").lower()
    is_boss = "boss" in rt
    is_elite = "elite" in rt
    if ascension >= 10 and (act >= 2 or is_elite or is_boss):
        return "a10_high_pressure"
    if act >= 3 and is_boss:
        return "act3_boss"
    if act >= 3:
        return "act3_combat"
    if act == 2 and (is_elite or is_boss):
        return "act2_elite_boss"
    if act == 1 and (is_elite or is_boss):
        return "act1_elite_boss"
    return "other"


@dataclass
class CombatSnapshotMeta:
    snap_id: str
    character: str
    ascension: int
    act: int
    floor: int
    room_type: str
    encounter_id: str
    bucket: str
    hp_frac: float
    post_combat_v_macro_ref: float = 0.0


class CombatSnapshotBank:
    """In-memory + disk/archive stratified pool of real pre-combat SerializableRun snapshots."""

    def __init__(self, max_per_bucket: int = 800) -> None:
        self.max_per_bucket = int(max_per_bucket)
        self._buckets: dict[str, list[tuple[CombatSnapshotMeta, str]]] = {b: [] for b in BUCKET_ORDER}
        self._seen_ids: set[str] = set()

    def total_count(self) -> int:
        return sum(len(v) for v in self._buckets.values())

    def bucket_counts(self) -> dict[str, int]:
        return {b: len(self._buckets[b]) for b in BUCKET_ORDER}

    def add(
        self,
        save_json: str,
        character: str,
        ascension: int,
        act: int,
        floor: int,
        room_type: str,
        encounter_id: str = "",
        hp_frac: float = 1.0,
        post_combat_v_macro_ref: float = 0.0,
    ) -> bool:
        """Add a pre-combat SerializableRun JSON string into its stratified bucket (deduped)."""
        if not save_json or len(save_json) < 10:
            return False
        h = hashlib.sha1(save_json.encode("utf-8")).hexdigest()[:16]
        if h in self._seen_ids:
            return False

        bucket = classify_combat_bucket(act=act, room_type=room_type, ascension=ascension)
        meta = CombatSnapshotMeta(
            snap_id=h,
            character=str(character).upper(),
            ascension=int(ascension),
            act=int(act),
            floor=int(floor),
            room_type=str(room_type),
            encounter_id=str(encounter_id),
            bucket=bucket,
            hp_frac=float(hp_frac),
            post_combat_v_macro_ref=float(post_combat_v_macro_ref),
        )
        arr = self._buckets[bucket]
        if len(arr) >= self.max_per_bucket:
            old_meta, _ = arr.pop(0)
            self._seen_ids.discard(old_meta.snap_id)
        arr.append((meta, save_json))
        self._seen_ids.add(h)
        return True

    def sample(
        self,
        rng: random.Random,
        bucket_weights: dict[str, float] | None = None,
        character: str | None = None,
    ) -> tuple[CombatSnapshotMeta, str] | None:
        """Sample a snapshot according to stratified difficulty weights (re-normalizing over non-empty buckets)."""
        weights = bucket_weights or DEFAULT_BUCKET_WEIGHTS
        char_filter = character.upper() if character else None

        avail_buckets: list[str] = []
        avail_w: list[float] = []
        filtered_items: dict[str, list[tuple[CombatSnapshotMeta, str]]] = {}

        for b in BUCKET_ORDER:
            items = self._buckets[b]
            if char_filter:
                items = [x for x in items if x[0].character == char_filter]
            if not items:
                continue
            w = float(weights.get(b, 0.0))
            filtered_items[b] = items
            avail_buckets.append(b)
            avail_w.append(w)

        if not avail_buckets:
            return None

        if sum(avail_w) <= 0.0:
            avail_w = [1.0] * len(avail_buckets)

        chosen_b = rng.choices(avail_buckets, weights=avail_w, k=1)[0]
        return rng.choice(filtered_items[chosen_b])

    def save_archive(self, path: str | Path) -> int:
        """Export all snapshots + index into a compact portable `.tar.gz` archive."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        index_rows: list[dict[str, Any]] = []
        with tarfile.open(p, "w:gz") as tf:
            for b in BUCKET_ORDER:
                for meta, save_json in self._buckets[b]:
                    index_rows.append(asdict(meta))
                    raw = save_json.encode("utf-8")
                    ti = tarfile.TarInfo(name=f"snaps/{meta.snap_id}.json")
                    ti.size = len(raw)
                    tf.addfile(ti, io.BytesIO(raw))
            idx_raw = json.dumps(index_rows, ensure_ascii=True).encode("utf-8")
            idx_ti = tarfile.TarInfo(name="index.json")
            idx_ti.size = len(idx_raw)
            tf.addfile(idx_ti, io.BytesIO(idx_raw))
        return len(index_rows)

    @classmethod
    def load_archive(cls, path: str | Path, max_per_bucket: int = 800) -> "CombatSnapshotBank":
        bank = cls(max_per_bucket=max_per_bucket)
        p = Path(path)
        if not p.exists():
            return bank
        with tarfile.open(p, "r:gz") as tf:
            idx_f = tf.extractfile("index.json")
            if idx_f is None:
                return bank
            rows = json.loads(idx_f.read().decode("utf-8"))
            for row in rows:
                sid = row["snap_id"]
                sf = tf.extractfile(f"snaps/{sid}.json")
                if sf is None:
                    continue
                save_json = sf.read().decode("utf-8")
                bank.add(
                    save_json=save_json,
                    character=row.get("character", "IRONCLAD"),
                    ascension=int(row.get("ascension", 0)),
                    act=int(row.get("act", 1)),
                    floor=int(row.get("floor", 1)),
                    room_type=row.get("room_type", "Monster"),
                    encounter_id=row.get("encounter_id", ""),
                    hp_frac=float(row.get("hp_frac", 1.0)),
                    post_combat_v_macro_ref=float(row.get("post_combat_v_macro_ref", 0.0)),
                )
        return bank
