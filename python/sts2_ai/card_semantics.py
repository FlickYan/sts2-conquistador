"""LLM-derived card semantics (Brain v9.07 "Semantic Cards").

Why this exists
---------------
The v7/v8 policy sees a card only through a learned 64-d ID embedding plus 28 hand-written numeric
features (cost / damage / block / draw ...). Rule text such as "Skills cost 0. Whenever you play a
Skill, Exhaust it." never reaches the network, so engine cards whose value lives in their text
(Corruption, Barricade, Dark Embrace ...) are under-trained -> rarely picked -> even less trained.

This module provides the shared plumbing:
  * `render_card_text`  : resolves STS2 SmartFormat templates (`{Damage:diff()}`, `{Cards:plural:card|cards}`,
                           `{IfUpgraded:show:A|B}`, `{HitCount:choose(2):twice|...}`, energy / star icons)
                           into plain text an LLM can read.
  * `ROLE_DIMS`         : the fixed, character-agnostic semantic schema an LLM rates (0..10) per card.
  * `CardSemantics`     : loads `data/semantics/card_semantics.json` (built offline by
                           `scripts/build_card_semantics.py`) and turns it into
                             - a dense `[n_vocab_cards, D]` table for the model (`table_for_vocab`), and
                             - a `[n_vocab_cards, n_archetypes]` affinity matrix for archetype-consistent
                               exploration (`arch_matrix`).
No torch dependency here: everything is NumPy so workers / scripts can import it cheaply.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEMANTICS_PATH = REPO_ROOT / "data/semantics/card_semantics.json"
SCHEMA_VERSION = 1

# Fixed role schema rated 0..10 by the LLM (normalized to 0..1). Order is part of the model contract:
# append new dims at the END only (older checkpoints then keep working with zero-shock surgery).
ROLE_DIMS: tuple[tuple[str, str], ...] = (
    ("frontload_damage", "immediate single-target damage relative to its energy cost"),
    ("aoe_damage", "damage that hits ALL enemies"),
    ("block", "immediate Block / damage prevention"),
    ("scaling", "gets stronger the longer a fight lasts (permanent buffs, growing effects)"),
    ("draw_cycle", "card draw, card selection, deck cycling"),
    ("energy", "energy generation or cost reduction"),
    ("strength_synergy", "gives Strength or benefits strongly from Strength (multi-hit, etc.)"),
    ("exhaust_synergy", "exhausts cards or benefits when cards are exhausted"),
    ("self_damage_synergy", "loses HP on purpose or benefits from losing HP"),
    ("block_synergy", "benefits from having / retaining Block (e.g. damage equal to Block)"),
    ("debuff", "applies Vulnerable / Weak / other enemy debuffs"),
    ("card_generation", "creates new cards (in hand, draw pile, discard)"),
    ("sustain_heal", "heals or raises Max HP over a run"),
    ("deck_thinning", "removes / exhausts / transforms weak cards so the deck gets leaner"),
    ("multi_hit", "hits several times (scales with Strength / on-hit effects)"),
    ("status_curse_synergy", "creates, uses or benefits from Status / Curse cards"),
    ("class_mechanic", "uses this character's unique mechanic (orbs, poison, shivs, stars, summons, ...)"),
    ("setup_speed", "how fast it pays off: 10 = immediate impact, 0 = needs several turns of setup"),
    ("synergy_dependence", "10 = nearly useless without specific support cards/relics, 0 = good in any deck"),
    ("hallway_value", "value in short normal (hallway) fights"),
    ("elite_value", "value against elites"),
    ("boss_value", "value in long boss fights at high Ascension"),
    ("overall_power", "overall strength for a strong, winning high-Ascension run"),
    ("upgrade_value", "how much upgrading it improves the card"),
    ("deck_clog_risk", "risk that adding it dilutes / clogs the deck (10 = harmful to add)"),
)
ROLE_NAMES: tuple[str, ...] = tuple(n for n, _ in ROLE_DIMS)

MAX_ARCH_SLOTS = 6     # archetype affinity slots carried into the model table (per training character)

NON_CHARACTER_POOLS = (
    "COLORLESS_CARD_POOL",
    "EVENT_CARD_POOL",
    "TOKEN_CARD_POOL",
    "CURSE_CARD_POOL",
    "STATUS_CARD_POOL",
    "QUEST_CARD_POOL",
)


def character_pool(character: str) -> str:
    return f"{character.strip().upper()}_CARD_POOL"


# ---------------------------------------------------------------------------------------------
# STS2 SmartFormat template renderer
# ---------------------------------------------------------------------------------------------

def _split_top(s: str, sep: str) -> list[str]:
    """Split `s` on `sep` only at brace depth 0."""
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def _fmt_num(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def _render(text: str, vars_: dict[str, Any], upgraded: bool, cur: Any = None) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "{":
            out.append(ch)
            i += 1
            continue
        depth = 0
        j = i
        while j < n:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:  # unbalanced -> emit rest verbatim
            out.append(text[i:])
            break
        out.append(_render_placeholder(text[i + 1 : j], vars_, upgraded, cur))
        i = j + 1
    return "".join(out)


def _lookup(name: str, vars_: dict[str, Any], upgraded: bool, cur: Any) -> Any:
    if name == "":
        return cur
    low = name.lower()
    if low == "ifupgraded":
        return upgraded
    if low == "incombat":
        return False
    if low in vars_:
        return vars_[low]
    return None


def _render_placeholder(body: str, vars_: dict[str, Any], upgraded: bool, cur: Any) -> str:
    parts = _split_top(body, ":")
    name = parts[0].strip()
    val = _lookup(name, vars_, upgraded, cur)
    if len(parts) == 1:
        return _fmt_num(val) if val is not None else (name or "X")
    fmt = parts[1].strip()
    rest = ":".join(parts[2:]) if len(parts) > 2 else ""

    if fmt in ("diff()", "inverseDiff()") or fmt.startswith("diff(") or fmt.startswith("inverseDiff("):
        return _fmt_num(val) if val is not None else "X"

    m_icon = re.match(r"(energyIcons|starIcons)\((\d*)\)", fmt)
    if m_icon:
        icon = "[Energy]" if m_icon.group(1) == "energyIcons" else "[Star]"
        if m_icon.group(2):
            k = int(m_icon.group(2))
            return f"{k} {icon}" if k != 1 else icon
        k = _fmt_num(val) if val is not None else "X"
        return f"{k} {icon}"

    if fmt == "plural":
        opts = _split_top(rest, "|")
        try:
            one = float(val) == 1.0
        except (TypeError, ValueError):
            one = False
        pick = opts[0] if (one or len(opts) == 1) else opts[1]
        return _render(pick, vars_, upgraded, val)

    if fmt == "show":
        opts = _split_top(rest, "|")
        truthy = bool(val) if not isinstance(val, (int, float)) else float(val) != 0.0
        pick = opts[0] if truthy else (opts[1] if len(opts) > 1 else "")
        return _render(pick, vars_, upgraded, val)

    if fmt in ("percentMore()", "percentLess()"):
        try:
            f = float(val)
            return _fmt_num(round((f - 1.0) * 100.0 if fmt == "percentMore()" else (1.0 - f) * 100.0, 1))
        except (TypeError, ValueError):
            return "X"

    if fmt == "cond":
        m_c = re.match(r"\s*([<>]=?|==|!=)\s*(-?[\d.]+)\s*\?(.*)$", rest, flags=re.S)
        if m_c:
            op, thr, body2 = m_c.group(1), float(m_c.group(2)), m_c.group(3)
            try:
                f = float(val)
                hit = {"<": f < thr, ">": f > thr, "<=": f <= thr, ">=": f >= thr, "==": f == thr, "!=": f != thr}[op]
            except (TypeError, ValueError):
                hit = False
        else:
            body2 = rest
            hit = bool(val) if not isinstance(val, (int, float)) else float(val) != 0.0
        opts = _split_top(body2, "|")
        pick = opts[0] if hit else (opts[1] if len(opts) > 1 else "")
        return _render(pick, vars_, upgraded, val)

    m_choose = re.match(r"choose\((.*)\)", fmt)
    if m_choose:
        opts = _split_top(rest, "|")
        want = m_choose.group(1).strip()
        hit = False
        if val is not None:
            try:
                hit = float(val) == float(want)
            except ValueError:
                hit = str(val).lower() == want.lower()
        pick = opts[0] if hit else (opts[1] if len(opts) > 1 else "")
        return _render(pick, vars_, upgraded, val)

    # Bare conditional `{Name:then|else}` (e.g. `{InCombat:\n(Deals ...)|}`)
    opts = _split_top(":".join(parts[1:]), "|")
    truthy = bool(val) if not isinstance(val, (int, float)) else float(val) != 0.0
    pick = opts[0] if truthy else (opts[1] if len(opts) > 1 else "")
    return _render(pick, vars_, upgraded, val)


def render_card_text(card: dict[str, Any], upgraded: bool = False, lang: str = "en") -> str:
    """Render a raw `data/meta` card dict's description into plain text."""
    tmpl = card.get(f"desc_{lang}") or card.get("desc_en") or ""
    base_vars = {str(k).lower(): v for k, v in (card.get("vars") or {}).items()}
    if upgraded:
        up = card.get("upgraded_vars")
        vars_ = {str(k).lower(): v for k, v in (up or {}).items()} if up else dict(base_vars)
    else:
        vars_ = base_vars
    try:
        txt = _render(tmpl, vars_, upgraded)
    except Exception:  # never let a template quirk kill a 700-card batch
        txt = tmpl
    txt = re.sub(r"\[/?(?!Energy\]|Star\])[a-zA-Z_]+[^\]]*\]", "", txt)  # strip BBCode-style markup, keep icons
    txt = re.sub(r"\s*\n\s*", " ", txt)
    return re.sub(r"[ \t]+", " ", txt).strip()


def card_brief(card: dict[str, Any], lang: str = "en") -> str:
    """One compact multi-line description (base + upgraded) used in LLM prompts."""
    title = card.get(f"title_{lang}") or card.get("title_en") or card.get("id")
    cost = "X" if card.get("is_x_cost") else card.get("cost")
    ucost = "X" if card.get("is_x_cost") else (card.get("upgraded_cost") if card.get("upgraded_cost") is not None else cost)
    kws = ", ".join(card.get("keywords") or []) or "-"
    ukws = ", ".join(card.get("upgraded_keywords") or card.get("keywords") or []) or "-"
    base = render_card_text(card, upgraded=False, lang=lang)
    upg = render_card_text(card, upgraded=True, lang=lang)
    lines = [
        f"{title} [{card.get('id')}] | {card.get('type')} | {card.get('rarity')} | cost {cost} | target {card.get('target_type')} | keywords: {kws}",
        f"  Text: {base}",
    ]
    if upg != base or str(ucost) != str(cost) or ukws != kws:
        lines.append(f"  Upgraded (cost {ucost}, keywords: {ukws}): {upg}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Loading built semantics into model / exploration tables
# ---------------------------------------------------------------------------------------------

@dataclass
class CardSemantics:
    path: Path
    model_name: str
    role_names: tuple[str, ...]
    archetypes: dict[str, list[dict[str, Any]]]          # character (UPPER) -> [{name, description, core_cards}]
    cards: dict[str, dict[str, Any]]                     # card id -> {roles:{}, arch:{CHAR:{name:v}}, ...}
    embeddings: dict[str, list[float]] = field(default_factory=dict)
    embed_dim: int = 0

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CardSemantics":
        p = Path(path) if path else DEFAULT_SEMANTICS_PATH
        raw = json.loads(p.read_text(encoding="utf-8"))
        emb = raw.get("embeddings") or {}
        return cls(
            path=p,
            model_name=str(raw.get("model", "?")),
            role_names=tuple(raw.get("role_dims") or ROLE_NAMES),
            archetypes={str(k).upper(): list(v) for k, v in (raw.get("archetypes") or {}).items()},
            cards=dict(raw.get("cards") or {}),
            embeddings={k: list(v) for k, v in (emb.get("cards") or {}).items()},
            embed_dim=int(emb.get("dim", 0) or 0),
        )

    def archetype_names(self, character: str) -> list[str]:
        return [str(a["name"]) for a in self.archetypes.get(character.upper(), [])][:MAX_ARCH_SLOTS]

    def feature_dim(self) -> int:
        """`[valid, roles(R), arch slots(MAX_ARCH_SLOTS), text-embedding(E)]`."""
        return 1 + len(ROLE_NAMES) + MAX_ARCH_SLOTS + self.embed_dim

    def card_vector(self, card_id: str, character: str) -> list[float] | None:
        rec = self.cards.get(card_id)
        if not rec:
            return None
        roles = rec.get("roles") or {}
        vec = [1.0] + [float(roles.get(r, 0.0)) for r in ROLE_NAMES]
        arch_c = (rec.get("arch") or {}).get(character.upper(), {})
        names = self.archetype_names(character)
        arch_vals = [float(arch_c.get(nm, 0.0)) for nm in names]
        vec += arch_vals + [0.0] * (MAX_ARCH_SLOTS - len(arch_vals))
        if self.embed_dim:
            e = self.embeddings.get(card_id) or [0.0] * self.embed_dim
            vec += [float(x) for x in e[: self.embed_dim]] + [0.0] * max(0, self.embed_dim - len(e))
        return vec

    def table_for_vocab(self, card_vocab: dict[str, int], character: str) -> Any:
        """Dense float32 `[n_vocab, D]` table aligned to `EntityVocab.cards` (PAD/UNK/unrated rows = 0)."""
        n = max(card_vocab.values()) + 1 if card_vocab else 2
        tab = np.zeros((n, self.feature_dim()), dtype=np.float32)
        for cid, idx in card_vocab.items():
            v = self.card_vector(cid, character)
            if v is not None:
                tab[idx] = np.asarray(v, dtype=np.float32)
        return tab

    def arch_matrix(self, card_vocab: dict[str, int], character: str) -> tuple[list[str], Any]:
        """Archetype affinity `[n_vocab, n_arch]` in 0..1 (unrated cards = 0)."""
        names = self.archetype_names(character)
        n = max(card_vocab.values()) + 1 if card_vocab else 2
        mat = np.zeros((n, max(1, len(names))), dtype=np.float32)
        for cid, idx in card_vocab.items():
            rec = self.cards.get(cid)
            if not rec:
                continue
            arch_c = (rec.get("arch") or {}).get(character.upper(), {})
            for j, nm in enumerate(names):
                mat[idx, j] = float(arch_c.get(nm, 0.0))
        return names, mat

    def coverage(self, card_vocab: dict[str, int]) -> float:
        ids = [c for c in card_vocab if c.startswith("CARD.")]
        return sum(1 for c in ids if c in self.cards) / max(1, len(ids))


def attach_semantics_to_model(
    model: Any,
    card_vocab: dict[str, int],
    semantics_path: str | Path | None,
    character: str,
    allow_resize: bool = False,
) -> tuple[CardSemantics, dict[str, Any]]:
    """Zero-shock surgery: load the semantic table into a `Sts2UnifiedEntityAgentV7` (see `attach_card_semantics`)."""
    sem = CardSemantics.load(semantics_path)
    tab = sem.table_for_vocab(card_vocab, character)
    info = model.attach_card_semantics(tab, allow_resize=allow_resize)
    info.update({
        "source_model": sem.model_name,
        "path": str(sem.path),
        "character": character.upper(),
        "archetypes": sem.archetype_names(character),
        "vocab_coverage": round(sem.coverage(card_vocab), 4),
    })
    return sem, info


def load_archetype_config(path: str | Path | None = None) -> dict[str, list[dict[str, Any]]]:
    p = Path(path) if path else REPO_ROOT / "configs/card_archetypes.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {k.upper(): list(v)[:MAX_ARCH_SLOTS] for k, v in raw.items() if not k.startswith("_")}


def archetype_matrix_from_config(
    card_vocab: dict[str, int], character: str, path: str | Path | None = None
) -> tuple[list[str], Any]:
    """LLM-free fallback prior: affinity 1.0 for an archetype's listed core cards, 0 otherwise."""
    arch = load_archetype_config(path).get(character.upper(), [])
    names = [str(a["name"]) for a in arch]
    n = max(card_vocab.values()) + 1 if card_vocab else 2
    mat = np.zeros((n, max(1, len(names))), dtype=np.float32)
    for j, a in enumerate(arch):
        for cid in a.get("core_cards", []):
            idx = card_vocab.get(cid)
            if idx is not None:
                mat[idx, j] = 1.0
    return names, mat
