<div align="center">

# sts2-conquistador

**Strict No-SL AI Training System & Pure-C# In-Game Companion Mod for *Slay the Spire 2***

[![Language: English](https://img.shields.io/badge/Language-English-blue.svg)](./README.md)
[![语言: 简体中文](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-red.svg)](./README.zh-CN.md)
[![STS2 Version](https://img.shields.io/badge/STS2-v0.114.0%2B-brightgreen.svg)](#)
[![Mod Version](https://img.shields.io/badge/Mod-v0.5.0-orange.svg)](#companion-mod-features-sts2assistantmod-v050)
[![Best Brain](https://img.shields.io/badge/Best%20Brain-v8.00%20(16.67%25%20A0%20WR%20%7C%2068.7%25%20Act3)-gold.svg)](#model-evolution--verified-benchmarks-strict-no-sl)
[![Architecture](https://img.shields.io/badge/Model-7.58M%20Decoupled%20Transformer%20(FP16)-purple.svg)](#brain-v7--v8-architecture--performance-engineering)
[![.NET 9](https://img.shields.io/badge/.NET-9.0-512BD4.svg)](#quick-start)

</div>

---

## Steam Workshop

> **Steam Workshop Mod Page**: *Coming Soon (Placeholder)* — `[Steam Workshop Link TBD]`
>
> Once released on the Steam Workshop, subscribe directly there for one-click installation. During testing, build and deploy locally via `python3 scripts/deploy_mod.py` (macOS / Windows) or drop the prebuilt release bundle into your STS2 `mods/` folder.

---

## Companion Mod Features (`Sts2AssistantMod v0.5.0`)

A compact (`296px` wide), draggable, collapsible **Godot 4.5 / C# .NET 9** in-game overlay built from a complete source audit of `sts2.dll` (**101 Ancients, 62 Events & 7 Cross-Event Chains, 316 Relics, 720 Cards, and 321 Powers**), verified across **21+ live Harmony UI hooks**:

- **Zero-Dependency Pure-C# Decoupled Entity Transformer (`EntityPolicyEngine` + `PolicyLiveEncoder`)**
  - Runs the full **7.58M-parameter Decoupled Combat/Macro Entity Transformer** (`S2V4 v2 FP16`, `policy.sts2w`, `~15.3 MB`) natively inside the game via `System.Numerics.Vector<float>` SIMD — **no Python runtime required**, `~0.0007` FP16 (`1e-6` FP32) parity with PyTorch, `~5–21 ms` latency, and strictly read-only (zero mutation of live game state).
  - Mirrors Brain v8's engine-computed public combat consequence features (`eot_loss_now/after`, `hp_saved`, `saves_from_lethal`, `kills_enemy_frac`, `wins_combat_now`) 1:1 in `PolicyLiveEncoder.cs`, and gracefully falls back to legacy v4–v6 weights or the analytical evaluator if needed.
- **Calibrated Win-Rate & JoJo 6-Dimension Hex Radar**
  - Displays calibrated expected win rate (`ΔWR` + customizable `S+ / S / A / B / C / D` badges & community slang in `configs/rating_labels.json`) alongside a collapsible **JoJo-style double-ring hexagonal radar** (**Frontload / AoE / Defense / Cycle / Scaling / Boss Tech**).
- **Live Two-Tier Assist Switch (`No-SL` / `SL`)**
  - **No-SL Mode (Default, Bright Red)**: Strictly fair play — never leaks draw order, RNG, hidden Act 3 Boss 2, or unrevealed Crystal Sphere cells; shows only unordered draw-pile counts (Attacks / Skills / Powers).
  - **SL Mode (Optional, Amber)**: Reveals the top 5 upcoming cards in draw order for practice and testing.
- **Full-Game Decision Coverage & Quality-of-Life Polish**
  1. **Ancients, 62 Events & 7 Cross-Event Chains**: Evaluates all 101 Ancient blessings and 23 special/high-impact events (`SlipperyBridge` exact card-loss reflection, `RelicTrader` / `RanwidTheElder` wax & fake-relic arbitrage, `Trial` lethal-trap warning, `TinkerTime` boss-counter DIY pairing, `HungryForMushrooms`, `EndlessConveyor`, `AbyssalBaths`, `WuppyInTrouble`, etc.) + fine-grained named-curse grading (`Beckon`/`BadLuck`/`Regret`, 6 Eternal curses, `Guilty`).
  2. **Rewards Screen & ToyBox Wax FIFO Order**: Detects `ToyBox` multi-wax-relic rewards and ranks exact FIFO pickup order (pickup-only relics 1st as 0-loss melt shields, strongest persistent relic last), while enforcing Grandmaster claim order (**Relics → Gold/Potions → Cards**).
  3. **12-Boss Counter Planner & Full-Act DAG Route Planning**: Triggers on opening the map (`NMapScreen.Open`) and exiting rooms; summarizes **Elites / Rest Sites / Unknown `?` Events** per route alongside `SpoilsMap` exact coordinates, `MiniatureTent`, `Shovel`, `Girya`, `WhiteStar`, active `MawBank`, and `WingedBoots`.
  4. **Shop & Fake Merchant (`NFakeMerchant`)**: Evaluates cards, relics, potions, and STS2's escalating removal cost; warns on active `MawBank`, Egg/`FresnelLens`/`DragonFruit + LuckyFysh` synergies, `FakeSneckoEye`/`FakeMerchantsRug` traps, and the `FoulPotion` hidden boss fight.
  5. **Rest Site (All 11 STS2 Campfire Options)**: Reads live `RestSiteRoom.Options` — highlights `MiniatureTent` (take all options), `PumpkinCandle`, `MeatCleaver`, `ByrdonisEgg`, `Byrdpip`, `Shovel`, `Girya`, `Wuppy`, `Clone`, and Sleep synergies alongside Heal-vs-Smith + Top-3 upgrades.
  6. **All Card/Relic Selection Screens, Overlay Persistence & Live Combat Advice**: Covers all card/bundle/relic/deck/hand selection screens, preserves active recommendations cleanly after visiting Settings/Map/No-SL toggles, and delivers live combat turn advice.
  7. **Post-Victory Architect Celebration & Auto Markdown Reviews**: Replaces raw option prompts on the post-victory Architect screen with run summary stats, native game badges, and dynamic victory banter (including special banter when winning with `<30%` AI-agreement!), and saves full Markdown run reviews to `reviews/`.

---

## Model Evolution & Verified Benchmarks (Strict No-SL)

All evaluations below run on the **true compiled `sts2.dll` headless engine** under **Strict No-SL (`allow_debug=False`, unordered draw pile, zero save/load)** for **Ironclad (Standard)**:

- **Held-Out Eval**: Fixed unseen seeds (`150`–`200` A0 games + `100`–`200` A10 games).
- **Local X-Ray**: Fixed `100` unseen A0 seeds + `30` unseen A10 seeds with deep telemetry (Campfire, Shop, `wasted_end_turn`, Death Attribution).

| Version (Best Ckpt) | Core Architectural / RL Upgrade | Held-Out A0 WR (Wins) | Held-Out A0 Act2 / Act3 / AvgFl | Held-Out Score | A10 Benchmark (100g Eval / 30g X-Ray) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v4.1`** | First Unified End-to-End Entity Transformer PPO (2.25M, legacy HP shaping) | `0.00%` (0/200) | `27.5%` / `3.5%` / `18.57` | — | `Act2 8.0%` / `Act3 1.0%` / `AvgFl 13.80` |
| **`v4.2`** | Clean long-horizon rewards (`γ=0.999`, removed myopic HP shaping) | `0.00%` (0/200) | `60.0%` / `12.0%` / `24.24` | `234.48` | `Act2 26.0%` / `Act3 2.0%` / `AvgFl 17.54` |
| **`v4.3`** | Upcoming Act Boss ID preview + macro action unlock (`remove_card` / `smith`) | `0.50%` (1/200) | `62.5%` / `18.0%` / `24.59` | `336.93` | `Act2 19.0%` / `Act3 2.0%` / `AvgFl 15.62` |
| **`v4.4`** *(IT08)* | Headless engine fixes (`AnyEnemy`, `Test Subject`, potions) → `99.5%` completion | `2.00%` (4/200) | `78.0%` / `21.0%` / `30.41` | `545.82` | `Act2 29.0%` / `Act3 4.0%` / `AvgFl 17.94` |
| **`v4.6`** *(IT20)* | Combat target-entropy quadratic pull + macro anti-collapse regularizer | `3.33%` (5/150) | `86.0%` / `24.0%` / `32.15` | `738.78` | `Act2 43.3%` / `AvgFl 20.77` *(X-Ray)* |
| **`v4.7`** *(IT24)* | Boss-Breaker: ReZero Enemy Power slots + Action Self-Attn + Critic Pooling (`+12.0` Win) | `3.33%` (5/150) | `86.0%` / `38.0%` / `34.63` | `864.58` | `Act2 43.3%` / `AvgFl 22.43` *(X-Ray)* |
| **`v4.8`** *(IT32)* | Pure-Victory Bounded SIL + KL-safe off-policy guard (`wasted_et` → `1.7%`) | `5.33%` (8/150) | `92.0%` / `49.0%` / `38.30` | `1182.62` | `Act2 43.3%` / `AvgFl 23.43` *(X-Ray)* |
| **`v4.9`** *(IT44)* | Boss-Focused FDR (`Fl≥30`) + zero-leak pool recycle (`100%` completion) | `6.00%` (9/150) | `90.0%` / `45.0%` / `36.60` | `1221.16` | **First Zero-Shot A10 Win: `3.33%` (1/30)** · `Act2 56.7%` · `AvgFl 25.00` |
| **`v4.10`** *(IT28)* | Zero-Shock ReZero Ancient Relic ID + Boss Power Preview + Wasted-ET cure | `7.33%` (11/150) | `92.7%` / `52.0%` / `38.39` | `1364.79` | **Zero-Shot A10 Win: `3.33%` (1/30)** · Eval peak `Act3 13.0%` / `AvgFl 23.21` |
| **`v5.02`** *(IT28)* | Macro/Campfire/Pantograph/Shop channels + One-Sided Removal Hinge + Macro GRPO | `8.67%` (13/150) | `92.0%` / `56.7%` / `39.21` | `1520.90` | `Act2 50.0%` / `Act3 10.0%` / `AvgFl 23.53` |
| **`v5.04`** *(IT12)* | Strict No-SL shop economics, high-HP Smith floor & LR annealing | `10.00%` (15/150) | `91.3%` / `55.3%` / `38.65` | `1733.17` | Peak `Act2 44.0%` / `Act3 10.0%` / `AvgFl 21.63` |
| **`v6.03`** *(IT28)* | Dual-stream GAE (`macro_micro`), step-level EMA, choice-uniform exploration & label-only `rem_tgt` | `11.33%` (17/150) | `91.3%` / `62.0%` / `40.48` | `1958.07` | Peak `Act2 57.0%` / `Act3 13.0%` / `AvgFl 24.70` |
| **`v6.04`** *(IT44)* | Mid-HP Smith floor (`≥72%`), `+14.0` victory boost & Colab L4 pipeline | `14.00%` (21/150) | `88.0%` / `58.0%` / `38.49` | `2190.88` | `Act2 55.0%` / `Act3 12.0%` / `AvgFl 24.00` |
| **`v7.00`** *(IT28)* | **7.58M Decoupled Combat/Macro Transformer** (`v6→v7` KL distillation + `W_combat→V_macro` GAE + `#x200` VRAM PPO + `S2V4 v2 FP16` C# Mod) | `15.33%` (23/150) | `91.3%` / `66.7%` *(IT32)* / `40.73` *(IT32)* | `2343.67` | Peak **`Act2 62.0%`** *(IT48)* / **`Act3 16.0%`** *(IT20)* / **`AvgFl 25.09`** *(IT48)* |
| **`v8.00`** *(IT08 🏆, live)* | **PerfPatches (`511.5 steps/s`) + `4×` Dynamic Trimming + Public Combat Consequences (`act_v5[5..11]`) + Hybrid `Muon+AdamW` + A10 Boss #1 `+2.5` Bridge + `48` Envs (`600g/iter`)** | **`16.67%` (25/150)** | **`68.67%` Act 3 (103/150)** · **`AvgFl 40.95`** | **`2561.76`** | Peak `Act2 59.0%` *(IT20)* / `Act3 13.0%` *(IT12)* / `AvgFl 24.71` *(IT20)* / `MaxFl 50` |
| **`v8.01`** *(Ready)* | **Pure A10 Specialist (`a10_mix=1.0`, `200g` A10 eval) + Dual Champion (`best.pt` / `best_a10.pt`) + Full-Capacity A10 SIL/FDR + Auto FP64 Model Soup** | *Queued* | *Pure A10 Focus* | *Queued* | *Next run immediately after `v8.00` completes* |

---

## Brain v7 / v8 Architecture & Performance Engineering

- **True-Engine Headless Sandbox (`v0.114.0+`)**: Executes the real compiled `sts2.dll` headlessly via a non-destructive Mono.Cecil IL patcher (`Sts2Patcher`) and minimal Godot 4 stubs (`GodotStubs`) — zero hand-rewritten card logic and zero rule drift across EA patches.
- **Strict No-SL Information Barrier**: Enforces `nosl_enforced=true` on all benchmarks and evaluations, canonically sorts `draw_pile` as an unordered multiset, strips RNG/seed internals, and blocks save/load commands (`--allow-debug` is confined strictly to training-only Failure-Driven Restarts).
- **7.58M Decoupled Combat / Macro Entity Transformer (`Sts2UnifiedEntityAgentV7`)**:
  - 6-layer `d_model=256, n_heads=8, ff_dim=1024` Pre-LN Entity Transformer backbone feeding physically isolated **`combat_actor` + `combat_critic` (`W_combat`)** and **`macro_actor` + `macro_critic` (`V_macro`)** heads.
  - **Decoupled Credit Assignment (`v7_gae.py`)**: `V_macro` trains strictly on clean 30–55 step macro trajectories (`γ_macro = 1.0`), while `W_combat` bootstraps directly to `V_macro(y_post_combat)` at combat exit — automatically pricing HP loss and potion usage in win-rate units.
  - **Engine-Computed Public Combat Consequences (`act_v5[5..11]`)**: Feeds exact legal end-of-turn HP loss, lethal-save detection, enemy-kill fraction, and instant combat-win indicators into the combat head via zero-shock checkpoint surgery.
  - **Hybrid `Muon + AdamW` + Dual Champion + Model Soup**: Orthogonalized Newton-Schulz Muon updates on 2D hidden weights (`muon.py`) + fused AdamW on embeddings/heads/biases + non-finite gradient guard + step-level EMA (`0.996`) + automatic Top-3/Top-5 FP64 Model Soup (`scripts/model_soup_v7.py`).
- **End-to-End Throughput Engineering (`511.5 steps/s` single-core · `2.08×` Colab L4 speedup)**:
  - **Result-Neutral Headless Turbo (`PerfPatches.cs` + `--compact`)**: `ConditionalWeakTable` creature snapshot caching, fast `MapPathPruning` dedup (`90ms → 2ms/act`), `StringHelper.Slugify` caching, simulator-thread `Task.Delay` bypass, and `59.0%` smaller JSON payloads (verified `0`-diff bit-exact across 1,023 real steps).
  - **GPU PPO Turbo (`4.1×` faster updates)**: Dynamic active-length state/action trimming (`103/64 → active`), VRAM rollout/SIL buffer pre-staging, float32 mask-safe precomputed `ref_logits` (`0` NaN risk), and `48` concurrent `.NET 9` envs (`8×6`) with multi-worker GPU batch coalescing on Colab L4 (`600` games/iter in `~7.5 min`).

---

## Versioning Convention (Dual-Track)

- **AI Strategy Model (`Brain`)**: `v<Major>.<02d>` (disk/tag `v<Major>_<02d>`, e.g. `v8.00` / `v8_00`), with checkpoint snapshots suffixed `-it<N>` (e.g. `v8.00-it08`).
- **Companion Mod (`App/UI`)**: Semantic version `Mod v<X.Y.Z>` (e.g. `Mod v0.5.0`), independent of model weights.
- **Release Bundles**: `Sts2Assistant_Mod<X.Y.Z>_Brain-v<M.mm>-it<N>_<Platform>.zip`.

---

## Repository Layout

```text
src/
  Sts2Patcher/         # Non-destructive Mono.Cecil IL patcher for headless execution
  Sts2Inspector/       # Reflection / IL metadata inspector
  GodotStubs/          # Minimal Godot 4 stubs for headless execution
  Sts2Headless/        # True-engine JSON-line headless runner + PerfPatches + --compact protocol
  Sts2AssistantMod/    # Godot 4.5 C# Mod HUD + pure C# S2V4 v2 FP16 EntityPolicyEngine + Event/Relic/Boss advisor
python/sts2_ai/        # Headless env, v7/v8 decoupled obs & model, Muon, GIL-free MP pool, PPO/SIL/GAE, No-SL beam search
scripts/               # train_v7.py, run_colab_v7.py, model_soup_v7.py, export_policy_for_mod.py, deploy_mod.py, hf_relay.py
notebooks/             # Cloud GPU notebook runner (kaggle_runner.ipynb)
configs/               # Customizable rating labels, 101 Ancient rules, 12-Boss counter rules
data/                  # Exported v0.114.0 metadata & 6-character data packs (no proprietary binaries)
tests/                 # Strict No-SL barrier, compact bit-exact parity, v7/v8 unit & pipeline smoke tests
ROADMAP.md             # Full phased development plan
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
3. **Train Brain v8 locally (CUDA / MPS / CPU) or on Colab L4**:
   ```bash
   # Mixed A0+A10 warm-start or Pure A10 Specialization (v8.01) with automatic Model Soup:
   python3 scripts/train_v7.py --run-tag v8_01 --stage a10 --character Ironclad --init-v7-ckpt runs/ckpts_v8_00_a0/v8_00_best.pt --iters 48 --games-per-iter 600 --a10-mix 1.0 --eval-games 50 --eval-a10-games 200 --optimizer muon --workers 8 --envs-per-worker 6
   ```
4. **Optional standalone Model Soup across top checkpoints**:
   ```bash
   python3 scripts/model_soup_v7.py --out soup.pt --eval-a0 50 --eval-a10 200 ckpt1.pt ckpt2.pt ckpt3.pt
   ```
5. **Export weights to pure-C# `S2V4 v2 FP16` (`.sts2w`) & deploy the in-game Mod**:
   ```bash
   python3 scripts/export_policy_for_mod.py --ckpt checkpoints/universal_runs/ckpts_v8_00_a0/v8_00_best.pt --fp16
   python3 scripts/deploy_mod.py
   ```

---

## Roadmap Snapshot

- **Current Focus**: Completing **`Brain v8.00`** (`16.67%` A0 WR / `68.67%` Act 3 all-time record) → launching **`Brain v8.01` Pure A10 Ironclad Specialization** (`a10_mix=1.0`, `200`-game A10 held-out gating, full-capacity A10 SIL/FDR, automatic Model Soup) + strict No-SL combat beam search distillation.
- **Brain v9.07 (experimental)**: offline LLM card semantics (local Qwen via vLLM, zero-shock model adapters) + archetype-consistent Stage-B exploration to break the card-draft collapse. See [`docs/LLM_SEMANTICS.md`](docs/LLM_SEMANTICS.md).
- **Next Phase**: Single-character A0 & A10 mastery across the remaining STS2 roster (**Silent**, **Defect**, **Regent**, **Necrobinder**).
- **Endgame Goal**: Unified **Random-Character Win-Streak Conquistador** benchmark, plus **Blitz / Dread** modes and **Multiplayer (Co-op)** companion advice.

## Copyright & Attribution

- No proprietary *Slay the Spire 2* binaries, `.dll`s, or `.pck` assets are included in this repository.
- Headless stubs and initial simulator scaffolding draw on MIT-licensed ideas from [`wuhao21/sts2-cli`](https://github.com/wuhao21/sts2-cli), heavily upgraded for STS2 `v0.114.0+`, strict No-SL enforcement, A10 Double Boss, full reward/potion parity, and result-neutral headless performance patches.
- Brain v7/v8 architecture and optimization choices also draw research inspiration from [`StS-Apotheosis/ApotheosisCommunity`](https://github.com/StS-Apotheosis/ApotheosisCommunity) (decoupled combat/macro credit assignment), [`hmty-CHEN/AlphaDefect-Public`](https://github.com/hmty-CHEN/AlphaDefect-Public) (headless snapshot caching, Muon, A10 double-boss bridge credit), and [`Torch1230/CombatSolver`](https://github.com/Torch1230/CombatSolver) (engine-computed combat consequences).
