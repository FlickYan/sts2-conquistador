<div align="center">

# sts2-conquistador

**Strict No-SL AI Training System & In-Game Companion Mod for *Slay the Spire 2***

[![Language: English](https://img.shields.io/badge/Language-English-blue.svg)](./README.md)
[![语言: 简体中文](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-red.svg)](./README.zh-CN.md)
[![STS2 Version](https://img.shields.io/badge/STS2-v0.114.0%2B-brightgreen.svg)](#)
[![Steam Workshop](https://img.shields.io/badge/Steam%20Workshop-Coming%20Soon-1b2838.svg?logo=steam)](#steam-workshop)
[![.NET 9](https://img.shields.io/badge/.NET-9.0-512BD4.svg)](#quick-start)

</div>

---

## Steam Workshop

> **Steam Workshop Mod Page**: *Coming Soon (Placeholder)* — `[Steam Workshop Link TBD]`
>
> Once released on the Steam Workshop, subscribe directly there for one-click installation, or build and install locally via `python3 scripts/deploy_mod.py`.

---

## Companion Mod Features (`Sts2AssistantMod`)

A lightweight, collapsible **Godot 4.5** in-game HUD overlay built directly for *Slay the Spire 2*, designed to be clean at a glance and deep when you want explanations:

- **Dynamic Win-Rate Ratings (`ΔWR` + Tier + Slang)**
  - Evaluates each choice by its real-time counterfactual impact on expected win rate (`ΔWR`), mapped to `S+ / S / A / B / C / D` and customizable community slang (`configs/rating_labels.json`).
- **Two-Tier Assist Switch (`No-SL` / `SL`)**
  - **No-SL Mode (Default, Fair Play)**: Strictly hides draw order; shows only human-visible unordered draw-pile counts (Attacks / Skills / Powers remaining).
  - **SL Mode (Optional)**: Reveals the top 5 upcoming cards in draw order for practice or experimentation.
  - Toggle live in-game and persisted automatically to `settings.json`.
- **5 In-Game Decision Scenes**
  1. **Card Rewards**: Ranks all reward options vs. skipping with `ΔWR`, tier badges, and optional dimension deltas.
  2. **Shop**: Rates stocked cards, relics, potions, and card removal — includes **STS2 steep removal-cost awareness** (warns when non-curse removal reaches `175G–200G+`, where buying relics, strong cards, or key potions usually outperforms overpaying for removal).
  3. **Rest Site**: Balances HP recovery vs. Smithing and ranks your **Top-3 upgrade targets** by counterfactual `ΔWR`.
  4. **Map Pathing**: Recommends next reachable branches (`Elite / Rest / Shop / Treasure / Monster / Unknown`) based on current HP, potions, gold, and deck strength.
  5. **Combat Turn**: Displays real-time turn play priority alongside draw-pile info.
- **6-Dimension Deck Breakdown (Collapsible Toggle)**
  - One-click toggle to inspect **Frontload / AoE / Defense / Cycle / Scaling / Boss Tech** scores and per-card deltas.
- **Automatic Post-Run Review Logs**
  - Exports structured Markdown run reviews to `reviews/` on victory or defeat, recording key card rewards, shop choices, and rest-site upgrades.
- **Zero-Dependency Pure C# Neural Inference (`NeuralValueEngine`)**
  - Runs the trained `Sts2EntityValueNet` directly inside the game in pure Float32 C# via lightweight `.sts2w` binary weights (no Python runtime required in-game), seamlessly falling back to the analytical evaluator when weights are not installed.

---

## AI Training Architecture

- **True-Engine Headless Sandbox (`v0.114.0+`)**: Executes the real compiled `sts2.dll` headlessly via a non-destructive Mono.Cecil IL patcher (`Sts2Patcher`) and minimal Godot 4 stubs (`GodotStubs`) — zero hand-rewritten card logic and zero rule drift across EA patches.
- **Strict No-SL Information Barrier**: Enforces `nosl_enforced=true` on all benchmarks and evaluations, canonically sorts `draw_pile` as an unordered multiset, strips RNG/seed internals, and blocks save/load commands (`--allow-debug` is confined strictly to training-only Failure-Driven Restarts).
- **Version-Adaptive Metadata & Features**: Dynamically reflects live `ModelDb` tables (cards, relics, potions, powers, monsters, encounters, events, and all 6 character packs) into continuous semantic features rather than fragile hardcoded ID tables.
- **Hierarchical Neural + Search Stack**:
  - **Macro**: Entity-Attention Value Network (`Sts2EntityValueNet`) driving counterfactual `ΔWR` ratings and macro choices.
  - **Micro**: 76-action MaskablePPO Combat Actor-Critic (`Sts2CombatActorCritic`) with 26-dim player Buff/Debuff and 28-dim Relic/Counter encoders, paired with **Neural-Guided Strict No-SL Combat Expectimax (ISMC)** (`combat_search.py`).
  - **Diagnostics**: Character-stratified death attribution & shop/event telemetry (`scripts/analyze_run_diagnostics.py`).
  - **Cloud Training**: Distributed Modal Linux `.NET 9` rollouts + A10G GPU co-training with persistent USD budget guardrails (`modal_app/`).

---

## Repository Layout

```text
src/
  Sts2Patcher/         # Non-destructive Mono.Cecil IL patcher for headless execution
  Sts2Inspector/       # Reflection / IL metadata inspector
  GodotStubs/          # Minimal Godot 4 stubs for headless execution
  Sts2Headless/        # True-engine JSON-line headless runner + metadata exporter
  Sts2AssistantMod/    # In-game C# Mod overlay + pure C# NeuralValueEngine (.sts2w)
python/sts2_ai/        # Headless env, metadata, features, rating, Entity Value Net, MaskablePPO, ISMC search
modal_app/             # Modal A10G distributed rollout, BC/PPO + Macro co-training, budget guard
scripts/               # Game importer, mod deployer, weight exporter, character packs, diagnostics
configs/               # Customizable rating tier slang labels (rating_labels.json)
data/                  # Exported v0.114.0 metadata & 6-character data packs (no proprietary binaries)
tests/                 # Strict No-SL barrier, features/rating, potions/rewards, combat search & all-char tests
ROADMAP.md             # Full phased development plan (Phase 0–7)
```

---

## Quick Start

1. **Import local STS2 assemblies** *(never committed to git; requires a legitimate Steam copy of Slay the Spire 2)*:
   ```bash
   python3 scripts/import_game.py
   ```
2. **Patch & build the headless engine** (`.NET 9.0`):
   ```bash
   dotnet run --project src/Sts2Patcher -- gamebin/raw/sts2.dll gamebin/patched/sts2.dll
   dotnet build src/Sts2Headless -c Release
   ```
3. **Run local verification tests**:
   ```bash
   python3 tests/test_nosl_barrier.py
   python3 tests/test_features_and_rating.py
   python3 tests/test_reward_screen_and_potions.py
   python3 tests/test_combat_search_and_weights.py
   python3 tests/test_all_characters_nosl.py
   ```
4. **Build & deploy the in-game Mod** (macOS / Windows):
   ```bash
   python3 scripts/deploy_mod.py
   ```
5. **Cloud training on Modal (A10G)**: see [modal_app/README.md](./modal_app/README.md) and [ROADMAP.md](./ROADMAP.md).

---

## Roadmap Snapshot

- **Current MVP Focus**: **Ironclad · Standard · Ascension 10** (strict No-SL high win rate & win streaks).
- **Prepared / Planned Extensions**: All 6 characters (`Silent`, `Defect`, `Regent`, `Necrobinder`, `Fool` data packs & No-SL verification ready), **Blitz / Dread** modes, and **Multiplayer (Co-op)** assistant (relic allocation game theory & shared-vote consensus events).

## Copyright & Attribution

- No proprietary *Slay the Spire 2* binaries, `.dll`s, or `.pck` assets are included in this repository.
- Headless stubs and initial simulator scaffolding draw on MIT-licensed ideas from `wuhao21/sts2-cli`, upgraded and extended for STS2 `v0.114.0`, strict No-SL enforcement, A10 Double Boss, full reward/potion parity, and all 6 characters.
