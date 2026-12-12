#!/usr/bin/env python3
"""Brain v9.07 Part A: build LLM-derived card semantics with a local open-source LLM (Qwen etc.).

Runs OFFLINE, once per game version (~700 cards), against any OpenAI-compatible server
(vLLM / SGLang / llama.cpp server / LM Studio). Nothing here touches the RL training loop.

For every card in the selected pools it:
  1. renders the STS2 SmartFormat card text (base + upgraded) from data/meta,
  2. asks the LLM for a fixed JSON schema: 25 role ratings (0-10) + fit for each of the character's
     archetypes (0-10) + synergy tags + a one-line summary,
  3. samples `--samples` answers (self-consistency) and stores mean / std,
  4. optionally embeds the card text with an embedding model (`/v1/embeddings`) and PCA-reduces it.

Output: data/semantics/card_semantics.json (+ a Markdown report for human sanity checks).
It is consumed by `sts2_ai.card_semantics.CardSemantics` (model table + exploration prior).

Example (Colab, after starting vLLM, see docs/LLM_SEMANTICS.md):
    python3 scripts/build_card_semantics.py --base-url http://127.0.0.1:8000/v1 \
        --model Qwen/<your-qwen-35b-instruct> --characters Ironclad --samples 3 --concurrency 32
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sts2_ai.card_semantics import (  # noqa: E402
    MAX_ARCH_SLOTS,
    NON_CHARACTER_POOLS,
    ROLE_DIMS,
    ROLE_NAMES,
    SCHEMA_VERSION,
    card_brief,
    character_pool,
    render_card_text,
)

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You are a world-class Slay the Spire 2 player and deck-building analyst. "
    "The game is Slay the Spire 2 (the 2025 Early Access sequel). Many card names also exist in "
    "Slay the Spire 1, but costs, numbers and effects can differ: judge ONLY from the card text given, "
    "never from memory of the first game. '[Energy]' means energy, '[Star]' means stars. "
    "All ratings are integers from 0 to 10. Answer with a single JSON object and nothing else."
)


# ---------------------------------------------------------------------------------------------
# HTTP client (OpenAI-compatible)
# ---------------------------------------------------------------------------------------------

class LLMClient:
    def __init__(
        self, base_url: str, api_key: str, model: str, thinking: bool, guided: bool, timeout_s: float,
        top_p: float = 0.8, top_k: int = 20,
    ) -> None:
        import requests  # local import so --dry-run works without it

        self._requests = requests
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.model = model
        self.thinking = thinking
        self.guided = guided
        self.timeout_s = timeout_s
        self.top_p = top_p
        self.top_k = top_k
        self._local = threading.local()

    def _session(self) -> Any:
        s = getattr(self._local, "s", None)
        if s is None:
            s = self._requests.Session()
            self._local.s = s
        return s

    def list_models(self) -> list[str]:
        r = self._session().get(f"{self.base_url}/models", headers=self.headers, timeout=30)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    def chat(
        self,
        messages: list[dict[str, str]],
        n: int,
        temperature: float,
        max_tokens: int,
        schema: dict[str, Any] | None = None,
        retries: int = 4,
    ) -> list[str]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "n": int(n),
            "temperature": float(temperature),
            "top_p": float(self.top_p),
            "max_tokens": int(max_tokens if not self.thinking else max_tokens + 6000),
            # Qwen3 / Qwen4 hybrid models: Qwen3 reads `enable_thinking`, Qwen4 reads `reasoning_effort`
            # (`enable_thinking=False` == `reasoning_effort="off"`); other chat templates ignore both.
            "chat_template_kwargs": {
                "enable_thinking": bool(self.thinking),
                "reasoning_effort": "high" if self.thinking else "off",
            },
        }
        if self.top_k > 0:
            body["top_k"] = int(self.top_k)  # vLLM / SGLang sampling extension
        if schema is not None and self.guided and not self.thinking:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "card_semantics", "schema": schema, "strict": True},
            }
        last_err: Exception | None = None
        for k in range(retries):
            try:
                r = self._session().post(f"{self.base_url}/chat/completions", headers=self.headers, json=body, timeout=self.timeout_s)
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
                return [str((ch.get("message") or {}).get("content") or "") for ch in r.json().get("choices", [])]
            except Exception as exc:  # network hiccup / server overload -> backoff
                last_err = exc
                time.sleep(2.0 * (2 ** k))
        raise RuntimeError(f"chat failed after {retries} retries: {last_err}")

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        r = self._session().post(
            f"{self.base_url}/embeddings", headers=self.headers, json={"model": model, "input": texts}, timeout=self.timeout_s
        )
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]


def extract_json(text: str) -> dict[str, Any] | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Fallback: outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------

def rating_schema(arch_names: list[str]) -> dict[str, Any]:
    int_t = {"type": "integer"}
    return {
        "type": "object",
        "properties": {
            "roles": {
                "type": "object",
                "properties": {r: int_t for r in ROLE_NAMES},
                "required": list(ROLE_NAMES),
                "additionalProperties": False,
            },
            "archetypes": {
                "type": "object",
                "properties": {a: int_t for a in arch_names},
                "required": list(arch_names),
                "additionalProperties": False,
            },
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            "summary": {"type": "string"},
        },
        "required": ["roles", "archetypes", "tags", "summary"],
        "additionalProperties": False,
    }


def character_context(character: str) -> str:
    p = REPO_ROOT / "data/characters" / f"{character.lower()}.json"
    if not p.exists():
        return character
    try:
        c = json.loads(p.read_text(encoding="utf-8")).get("character") or {}
    except Exception:
        return character
    bits = [str(c.get("title_en") or character)]
    if c.get("starting_hp"):
        bits.append(f"{c['starting_hp']} starting HP")
    if c.get("starting_relics"):
        bits.append("starting relic " + ", ".join(str(r).replace("RELIC.", "") for r in c["starting_relics"]))
    return " | ".join(bits)


def rating_prompt(card: dict[str, Any], character: str, archetypes: list[dict[str, Any]], lang: str) -> list[dict[str, str]]:
    roles_txt = "\n".join(f"- {n}: {d}" for n, d in ROLE_DIMS)
    arch_txt = "\n".join(
        f"- {a['name']}: {a.get('description', '')} (core: {', '.join(c.replace('CARD.', '') for c in a.get('core_cards', [])[:8])})"
        for a in archetypes
    )
    user = (
        f"Character: {character_context(character)}.\n"
        "Goal: an AI is learning to WIN at Ascension 10 (harder elites and a second Act 3 boss fought back-to-back), "
        "so value cards for strong, consistent winning decks, not for fun.\n\n"
        f"Card to evaluate:\n{card_brief(card, lang=lang)}\n\n"
        f"Rate each role dimension (0 = not at all, 10 = defining feature of the card):\n{roles_txt}\n\n"
        f"Rate how well the card fits each {character} archetype (0 = does not belong, 5 = playable filler, "
        f"10 = core payoff/enabler of that archetype):\n{arch_txt}\n\n"
        'Return JSON: {"roles": {<every role>: int}, "archetypes": {<every archetype>: int}, '
        '"tags": [up to 6 short synergy keywords], "summary": "<one sentence: when should the AI pick this card?>"}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def discovery_prompt(cards: list[dict[str, Any]], character: str, lang: str) -> list[dict[str, str]]:
    lst = "\n".join(
        f"- {c['id']} | {c.get('type')} | {c.get('rarity')} | cost {('X' if c.get('is_x_cost') else c.get('cost'))}: {render_card_text(c, lang=lang)}"
        for c in cards
    )
    user = (
        f"Character: {character_context(character)}.\n"
        f"Here is the complete {character} card pool:\n{lst}\n\n"
        f"Propose the {MAX_ARCH_SLOTS - 1}-{MAX_ARCH_SLOTS} most distinct, genuinely WINNING deck archetypes for this "
        "character at Ascension 10. Avoid a generic 'good stuff' archetype. Each archetype needs a short snake_case "
        "name, a 1-2 sentence description of its plan, and 6-10 core card ids taken from the list above.\n"
        'Return JSON: {"archetypes": [{"name": str, "description": str, "core_cards": [card ids]}]}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------

def _clip10(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return max(0.0, min(10.0, f))


def aggregate(samples: list[dict[str, Any]], arch_names: list[str]) -> dict[str, Any] | None:
    good = [s for s in samples if isinstance(s.get("roles"), dict)]
    if not good:
        return None
    roles: dict[str, float] = {}
    stds: list[float] = []
    for r in ROLE_NAMES:
        vals = [x for x in (_clip10(s["roles"].get(r)) for s in good) if x == x]
        roles[r] = round(sum(vals) / len(vals) / 10.0, 4) if vals else 0.0
        if len(vals) > 1:
            stds.append(statistics.pstdev(vals) / 10.0)
    arch: dict[str, float] = {}
    for a in arch_names:
        vals = [x for x in (_clip10((s.get("archetypes") or {}).get(a)) for s in good) if x == x]
        arch[a] = round(sum(vals) / len(vals) / 10.0, 4) if vals else 0.0
    tags: dict[str, int] = {}
    for s in good:
        for t in (s.get("tags") or [])[:6]:
            k = str(t).strip().lower()
            if k:
                tags[k] = tags.get(k, 0) + 1
    return {
        "roles": roles,
        "arch": arch,
        "tags": [t for t, _ in sorted(tags.items(), key=lambda kv: -kv[1])][:8],
        "summary": str(good[0].get("summary", ""))[:300],
        "n_samples": len(good),
        "role_std": round(sum(stds) / len(stds), 4) if stds else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", default=str(REPO_ROOT / "data/meta/latest.json"))
    ap.add_argument("--archetypes", default=str(REPO_ROOT / "configs/card_archetypes.json"))
    ap.add_argument("--characters", default="Ironclad", help="comma list, e.g. Ironclad,Silent")
    ap.add_argument("--all-pools", action="store_true", help="also rate other characters' pools (no archetype fit)")
    ap.add_argument("--discover-archetypes", action="store_true", help="ask the LLM to propose archetypes for characters missing in --archetypes")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "EMPTY"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", ""), help="served model id (default: first from /v1/models)")
    ap.add_argument("--samples", type=int, default=3, help="self-consistency samples per card (averaged)")
    ap.add_argument("--temperature", type=float, default=0.7, help="Qwen4 non-thinking recommendation: 0.7")
    ap.add_argument("--top-p", type=float, default=0.8, help="Qwen4 non-thinking recommendation: 0.8")
    ap.add_argument("--top-k", type=int, default=20, help="Qwen4 recommendation: 20 (0 = do not send)")
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--thinking", action="store_true", help="enable <think> for Qwen3-style hybrid models (slower)")
    ap.add_argument("--no-guided", action="store_true", help="do not send response_format=json_schema")
    ap.add_argument("--lang", default="en", choices=["en", "zh"], help="card text language in prompts")
    ap.add_argument("--embed-base-url", default="", help="optional OpenAI-compatible /v1 for an embedding model")
    ap.add_argument("--embed-model", default="", help="e.g. Qwen/Qwen3-Embedding-0.6B (served separately)")
    ap.add_argument("--embed-dim", type=int, default=16, help="PCA dims kept from text embeddings")
    ap.add_argument("--out", default=str(REPO_ROOT / "data/semantics/card_semantics.json"))
    ap.add_argument("--cache", default="", help="jsonl cache (default: <out>.cache.jsonl); lets you resume")
    ap.add_argument("--limit", type=int, default=0, help="only rate the first N cards (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="print one prompt and exit (no server needed)")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    all_cards: list[dict[str, Any]] = list(meta["cards"])
    chars = [c.strip().upper() for c in args.characters.split(",") if c.strip()]
    arch_cfg_all = json.loads(Path(args.archetypes).read_text(encoding="utf-8")) if Path(args.archetypes).exists() else {}
    archetypes: dict[str, list[dict[str, Any]]] = {
        k.upper(): list(v)[:MAX_ARCH_SLOTS] for k, v in arch_cfg_all.items() if not k.startswith("_")
    }

    out_p = Path(args.out)
    cache_p = Path(args.cache) if args.cache else out_p.with_suffix(".cache.jsonl")

    # Which cards to rate, and against which character's archetypes
    jobs: list[tuple[dict[str, Any], str]] = []
    own_pools = {character_pool(c): c for c in chars}
    for c in all_cards:
        pool = c.get("pool", "")
        if pool == "DEPRECATED_CARD_POOL":
            continue
        if pool in own_pools:
            jobs.append((c, own_pools[pool]))
        elif pool in NON_CHARACTER_POOLS:
            for ch in chars:  # colorless / curse / status ... are rated against every training character
                jobs.append((c, ch))
        elif args.all_pools:
            jobs.append((c, pool.replace("_CARD_POOL", "")))
    if args.limit > 0:
        jobs = jobs[: args.limit]

    if args.dry_run:
        c0, ch0 = jobs[0]
        msgs = rating_prompt(c0, ch0.title(), archetypes.get(ch0, []), args.lang)
        print(msgs[0]["content"] + "\n\n" + msgs[1]["content"])
        print(f"\n[dry-run] {len(jobs)} rating jobs for characters={chars}; archetypes known for {sorted(archetypes)}")
        return 0

    client = LLMClient(args.base_url, args.api_key, args.model, args.thinking, not args.no_guided, args.timeout, args.top_p, args.top_k)
    if not client.model:
        models = client.list_models()
        if not models:
            print("No model served at", args.base_url, file=sys.stderr)
            return 2
        client.model = models[0]
    print(f"[semantics] model={client.model} base_url={args.base_url} jobs={len(jobs)} samples={args.samples}", flush=True)

    # ---- Archetype discovery for characters without a config entry
    for ch in sorted({ch for _, ch in jobs}):
        if archetypes.get(ch) or not (args.discover_archetypes and ch in chars):
            continue
        pool_cards = [c for c in all_cards if c.get("pool") == character_pool(ch)]
        print(f"[semantics] discovering archetypes for {ch} from {len(pool_cards)} cards ...", flush=True)
        txt = client.chat(discovery_prompt(pool_cards, ch.title(), args.lang), n=1, temperature=0.3, max_tokens=2500)[0]
        obj = extract_json(txt) or {}
        valid_ids = {c["id"] for c in pool_cards}
        found = []
        for a in (obj.get("archetypes") or [])[:MAX_ARCH_SLOTS]:
            nm = re.sub(r"[^a-z0-9_]+", "_", str(a.get("name", "")).lower()).strip("_")
            if nm:
                found.append({
                    "name": nm,
                    "description": str(a.get("description", ""))[:400],
                    "core_cards": [c for c in (a.get("core_cards") or []) if c in valid_ids][:10],
                    "source": "llm_discovered",
                })
        archetypes[ch] = found
        print(f"[semantics]   -> {[a['name'] for a in found]} (review them in the output file!)", flush=True)

    # ---- Cache (resume)
    def job_key(card: dict[str, Any], ch: str) -> str:
        arch_sig = json.dumps(archetypes.get(ch, []), sort_keys=True)
        h = hashlib.sha1(f"{PROMPT_VERSION}|{client.model}|{ch}|{args.lang}|{card_brief(card, args.lang)}|{arch_sig}".encode()).hexdigest()
        return h[:20]

    cache: dict[str, list[dict[str, Any]]] = {}
    if cache_p.exists():
        for line in cache_p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["key"]] = rec["samples"]
            except Exception:
                continue
    cache_lock = threading.Lock()
    cache_p.parent.mkdir(parents=True, exist_ok=True)

    def run_one(card: dict[str, Any], ch: str) -> tuple[str, str, list[dict[str, Any]]]:
        key = job_key(card, ch)
        if key in cache and len(cache[key]) >= args.samples:
            return card["id"], ch, cache[key]
        arch_list = archetypes.get(ch, [])
        arch_names = [a["name"] for a in arch_list]
        texts = client.chat(
            rating_prompt(card, ch.title(), arch_list, args.lang),
            n=args.samples,
            temperature=args.temperature if args.samples > 1 else 0.0,
            max_tokens=args.max_tokens,
            schema=rating_schema(arch_names),
        )
        samples = [o for o in (extract_json(t) for t in texts) if o]
        if samples:
            with cache_lock:
                cache[key] = samples
                with cache_p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "card": card["id"], "character": ch, "samples": samples}, ensure_ascii=False) + "\n")
        return card["id"], ch, samples

    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(run_one, c, ch) for c, ch in jobs]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            try:
                cid, ch, samples = fut.result()
            except Exception as exc:
                print(f"  [warn] job failed: {exc}", flush=True)
                continue
            agg = aggregate(samples, [a["name"] for a in archetypes.get(ch, [])])
            if agg is None:
                failed.append(f"{cid}@{ch}")
                continue
            rec = results.setdefault(cid, {"roles_by_char": {}, "arch": {}, "tags": [], "summary": "", "n_samples": 0, "role_std": 0.0})
            rec["roles_by_char"][ch] = agg["roles"]
            rec["arch"][ch] = agg["arch"]
            if not rec["summary"]:
                rec.update({"tags": agg["tags"], "summary": agg["summary"], "n_samples": agg["n_samples"], "role_std": agg["role_std"]})
            if done % 50 == 0 or done == len(jobs):
                el = time.perf_counter() - t0
                print(f"  [semantics] {done}/{len(jobs)} ({el:.0f}s, {done / max(el, 1e-6):.2f} cards/s)", flush=True)

    # Character-agnostic role vector: average over the characters it was rated for
    cards_out: dict[str, dict[str, Any]] = {}
    for cid, rec in results.items():
        rbc = rec.pop("roles_by_char")
        roles = {r: round(sum(v[r] for v in rbc.values()) / len(rbc), 4) for r in ROLE_NAMES}
        cards_out[cid] = {"roles": roles, **rec}

    # ---- Optional text embeddings + PCA
    emb_block: dict[str, Any] = {}
    if args.embed_model:
        import numpy as np

        eclient = LLMClient(args.embed_base_url or args.base_url, args.api_key, args.embed_model, False, False, args.timeout)
        by_id = {c["id"]: c for c in all_cards}
        ids = sorted(cards_out)
        texts = [card_brief(by_id[i], args.lang) for i in ids]
        vecs: list[list[float]] = []
        for i in range(0, len(texts), 64):
            vecs.extend(eclient.embed(args.embed_model, texts[i : i + 64]))
        x = np.asarray(vecs, dtype=np.float64)
        x = x - x.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        k = min(args.embed_dim, vt.shape[0])
        z = x @ vt[:k].T
        z = z / (z.std(axis=0, keepdims=True) + 1e-6) * 0.5   # ~unit-scale like the 0..1 role ratings
        expl = float((s[:k] ** 2).sum() / max((s ** 2).sum(), 1e-12))
        emb_block = {
            "model": args.embed_model,
            "dim": int(k),
            "explained_var": round(expl, 4),
            "cards": {cid: [round(float(v), 5) for v in z[j]] for j, cid in enumerate(ids)},
        }
        print(f"[semantics] embeddings: {len(ids)} cards -> PCA {k} dims (explained var {expl:.2%})", flush=True)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": client.model,
        "game_version": (meta.get("release_info") or {}).get("version", "unknown"),
        "samples": args.samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "role_dims": list(ROLE_NAMES),
        "archetypes": {ch: archetypes.get(ch, []) for ch in sorted({ch for _, ch in jobs})},
        "cards": dict(sorted(cards_out.items())),
        "failed": failed,
    }
    if emb_block:
        payload["embeddings"] = emb_block
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(out_p.with_name(out_p.stem + "_report.md"), payload, {c["id"]: c for c in all_cards})
    print(f"[semantics] wrote {out_p} ({len(cards_out)} cards, {len(failed)} failed) in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0 if cards_out else 1


def write_report(path: Path, payload: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> None:
    """Human sanity-check report: top cards per archetype and overall."""
    cards = payload["cards"]

    def title(cid: str) -> str:
        return str((by_id.get(cid) or {}).get("title_en") or cid)

    lines = [f"# Card semantics report ({payload['model']}, game {payload['game_version']})", ""]
    for ch, arch_list in payload["archetypes"].items():
        lines.append(f"## {ch}")
        for a in arch_list:
            nm = a["name"]
            ranked = sorted(
                ((cid, rec["arch"].get(ch, {}).get(nm, 0.0)) for cid, rec in cards.items() if ch in rec.get("arch", {})),
                key=lambda kv: -kv[1],
            )[:15]
            lines.append(f"### {nm}{' (LLM-discovered)' if a.get('source') == 'llm_discovered' else ''}")
            lines.append(a.get("description", ""))
            lines.append("")
            lines.append(", ".join(f"{title(c)} {v:.2f}" for c, v in ranked))
            lines.append("")
        pool = character_pool(ch)
        own = [(cid, rec["roles"]["overall_power"]) for cid, rec in cards.items() if (by_id.get(cid) or {}).get("pool") == pool]
        own.sort(key=lambda kv: -kv[1])
        lines.append(f"### {ch} overall_power top 20")
        lines.append(", ".join(f"{title(c)} {v:.2f}" for c, v in own[:20]))
        lines.append("")
        lines.append(f"### {ch} overall_power bottom 10")
        lines.append(", ".join(f"{title(c)} {v:.2f}" for c, v in own[-10:]))
        lines.append("")
    noisy = sorted(cards.items(), key=lambda kv: -kv[1].get("role_std", 0.0))[:15]
    lines.append("## Least self-consistent cards (highest mean rating std across samples)")
    lines.append(", ".join(f"{title(c)} {r.get('role_std', 0.0):.2f}" for c, r in noisy))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
