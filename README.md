<div align="center">

# sts2-conquistador

**Strict No-SL AI Training System & In-Game Companion Mod for *Slay the Spire 2***

[![Language: English](https://img.shields.io/badge/Language-English-blue.svg)](./README.md)
[![语言: 简体中文](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-red.svg)](./README.zh-CN.md)
[![STS2 Version](https://img.shields.io/badge/STS2-v0.114.0%2B-brightgreen.svg)](#)
[![Mod Version](https://img.shields.io/badge/Mod-v0.5.0-orange.svg)](#companion-mod-features-sts2assistantmod-v050)
[![Best Brain](https://img.shields.io/badge/Best%20Brain-v5.02%20(8.67%25%20A0%20%7C%20A10%20Win)-gold.svg)](#model-evolution--best-benchmarks-strict-no-sl)
[![.NET 9](https://img.shields.io/badge/.NET-9.0-512BD4.svg)](#quick-start)

</div>

---

## Steam Workshop

> **Steam Workshop Mod Page**: *Coming Soon (Placeholder)* — `[Steam Workshop Link TBD]`
>
> Once released on the Steam Workshop, subscribe directly there for one-click installation. During testing, build and deploy locally via `python3 scripts/deploy_mod.py` (macOS / Windows) or drop the prebuilt release bundle into your STS2 `mods/` folder.

---

## Companion Mod Features (`Sts2AssistantMod v0.5.0`)

A compact (`296px` wide), draggable, collapsible **Godot 4.5 / C# .NET 9** in-game overlay built from a complete source audit of `sts2.dll` (**101 Ancients, 62 Events & 7 Cross-Event Chains, 316 Relics, 720 Cards, and 321 Powers**), verified across **21 live Harmony UI hooks**:

- **Zero-Dependency Pure C# Entity Transformer (`EntityPolicyEngine` + `PolicyLiveEncoder`)**
  - Runs the full **2.25M-parameter** unified Entity Transformer (`v4_policy.sts2w`, ~9 MB) natively inside the game using `System.Numerics.Vector<float>` SIMD — **no Python runtime required**, `1.91e-06` numerical parity with PyTorch, `~5–21 ms` latency, and strictly read-only (zero mutation of live game cards).
  - Gracefully falls back to `NeuralValueEngine` or the built-in analytical evaluator if weights are omitted.
- **Bold Calibrated Win-Rate & JoJo 6-Dimension Hex Radar**
  - Displays calibrated expected win rate (`ΔWR` + customizable `S+ / S / A / B / C / D` badges & community slang in `configs/rating_labels.json`) alongside a collapsible **JoJo-style double-ring hexagonal radar** (**Frontload / AoE / Defense / Cycle / Scaling / Boss Tech**).
- **Live Two-Tier Assist Switch (`No-SL` / `SL`)**
  - **No-SL Mode (Default, Bright Red)**: Strictly fair play — never leaks draw order, RNG, hidden Act 3 Boss 2, or unrevealed Crystal Sphere cells; shows only unordered draw-pile counts (Attacks / Skills / Powers).
  - **SL Mode (Optional, Amber)**: Reveals the top 5 upcoming cards in draw order for practice and testing.
- **Full-Game Decision Coverage (All Major STS2 Screens)**
  1. **Ancients, 62 Events & 7 Cross-Event Chains**: Evaluates all 101 Ancient blessings and 23 special/high-impact events (`SlipperyBridge` exact card-loss reflection, `RelicTrader` / `RanwidTheElder` wax & fake-relic arbitrage, `Trial` lethal-trap warning, `TinkerTime` boss-counter DIY pairing, `HungryForMushrooms`, `EndlessConveyor`, `AbyssalBaths`, `WuppyInTrouble`, etc.) + fine-grained named-curse grading (unblockable HP-loss curses `Beckon`/`BadLuck`/`Regret`, 6 Eternal curses, `Guilty`).
  2. **Rewards Screen & ToyBox Wax FIFO Order**: Detects `ToyBox` multi-wax-relic rewards and ranks exact pickup order (FIFO melt every 3 combats → pickup-only relics 1st as 0-loss melt shields, strongest persistent relic last!), and enforces Grandmaster claim order (**Relics → Gold/Potions → Cards**, respecting `BeltBuckle`, `Sozu`, `PaelsWing`).
  3. **12-Boss Counter Planner & Full-Act DAG Route Planning**: Triggers automatically on opening the map (`NMapScreen.Open`) and exiting rooms; fuses V4 map policy with Full-Act DP, HP/gold/relics (`SpoilsMap` exact coordinate highlight, `MiniatureTent`, `Shovel`, `Girya`, `WhiteStar`, active `MawBank`, `WingedBoots`) and advises when to stay aggressive vs. pivot to safety.
  4. **Shop & Fake Merchant (`NFakeMerchant`)**: Evaluates cards, relics, potions, and STS2's steep removal economics; flags active `MawBank` break warning, `Molten/Toxic/Frozen Egg` & `FresnelLens` / `DragonFruit + LuckyFysh` synergies, `FakeSneckoEye` / `FakeMerchantsRug` traps, and the `FoulPotion` hidden boss fight at Fake Merchant.
  5. **Rest Site (All 11 STS2 Campfire Options)**: Reads live `RestSiteRoom.Options` — highlights **`MiniatureTent` (click all options!)**, `PumpkinCandle` Kindle priority, `MeatCleaver` Cook, `ByrdonisEgg` Hatch, `Byrdpip` Evolve, `Shovel` Dig, `Girya` Lift, `Wuppy` Restore, `Clone` enchantment duplication, and Sleep 4-piece synergies alongside V4 Heal-vs-Smith + Top-3 upgrades.
  6. **All Card/Relic Selection Screens & Live Combat Advice**: Covers `NCardRewardSelectionScreen`, `NChooseACardSelectionScreen` (respecting `canSkip=false` & Top-5 compact view for `SeaGlass`), `NChooseABundleSelectionScreen`, `NChooseARelicSelection`, `NDeck*SelectScreen` (including `PaelsTooth` absorb priority), `NCombatPileCardSelectScreen`, `NPlayerHand.SelectCards` (highlighting unblockable curses for exhaust/discard), and live combat turn play suggestions with overlay protection.
- **Automatic Post-Run Markdown Review Logs**: Saves full decision summaries to `reviews/` on run completion.

---

## Model Evolution & Best Benchmarks (Strict No-SL)

All evaluations below run on the **true compiled `sts2.dll` headless engine** under **Strict No-SL (`allow_debug=False`, unordered draw pile, zero save/load)** for **Ironclad (Standard)**:

- **Held-Out Eval**: Fixed unseen seeds (`150`–`200` A0 games + `100` A10 games).
- **Local X-Ray**: Fixed `100` unseen A0 seeds + `30` unseen A10 seeds with deep telemetry (Campfire, Shop, `wasted_end_turn`, Death Attribution).

| Version (Best Ckpt) | Core Architectural / RL Upgrade | Held-Out A0 WR (Wins) | Held-Out A0 Act2 / Act3 / AvgFl | Held-Out Score | Zero-Shot A10 Best (100g Eval / 30g X-Ray) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v4.1`** | First Unified End-to-End Entity Transformer PPO (legacy HP shaping) | `0.00%` (0/200) | `27.5%` / `3.5%` / `18.57` | — | `Act2 8.0%` / `Act3 1.0%` / `AvgFl 13.80` |
| **`v4.2`** | Clean long-horizon rewards (`γ=0.999`, removed myopic HP shaping) | `0.00%` (0/200) | `60.0%` / `12.0%` / `24.24` | `234.48` | `Act2 26.0%` / `Act3 2.0%` / `AvgFl 17.54` |
| **`v4.3`** | Upcoming Act Boss ID preview + macro action unlock (`remove_card` / `smith`) | `0.50%` (1/200) | `62.5%` / `18.0%` / `24.59` | `336.93` | `Act2 19.0%` / `Act3 2.0%` / `AvgFl 15.62` |
| **`v4.4`** *(PPO8)* | Headless engine bugfixes (`AnyEnemy`, `Test Subject`, potions) → `99.5%` completion | `2.00%` (4/200) | `78.0%` / `21.0%` / `30.41` | `545.82` | `Act2 29.0%` / `Act3 4.0%` / `AvgFl 17.94` |
| **`v4.5`** *(PPO28)* | Cross-platform universal trainer (CUDA / MPS / CPU) + checkpoint relay | `1.33%` (2/150) *(X-Ray `6.0%`)* | `83.3%` / `29.3%` / `32.54` | `557.72` | `Act2 45.0%` / `Act3 4.0%` / `AvgFl 20.43` |
| **`v4.6`** *(PPO20)* | Combat Target-Entropy quadratic pull + Macro anti-collapse regularizer | `3.33%` (5/150) | `86.0%` / `24.0%` / `32.15` | `738.78` | `Act2 43.3%` / `AvgFl 20.77` *(X-Ray)* |
| **`v4.7`** *(PPO24)* | Boss-Breaker: ReZero exact Enemy Power slots + Action Self-Attn + Critic Pooling (`+12.0` Win) | `3.33%` (5/150) | `86.0%` / `38.0%` / `34.63` | `864.58` | `Act2 43.3%` / `AvgFl 22.43` *(X-Ray)* |
| **`v4.8`** *(PPO32)* | Pure-Victory Bounded SIL (`24k` steps) + KL-safe off-policy guard (`wasted_end_turn 1.7%`) | `5.33%` (8/150) | `92.0%` / `49.0%` / `38.30` | `1182.62` | `Act2 43.3%` / `AvgFl 23.43` *(X-Ray)* |
| **`v4.9`** *(PPO44)* | Boss-Focused FDR (`Fl≥30`) + zero-leak pool recycle (`100%` completion across 45 iters) | `6.00%` (9/150) | `90.0%` / `45.0%` / `36.60` | `1221.16` | **First Zero-Shot A10 Win: `3.33%` (1/30)** · `Act2 56.7%` · `AvgFl 25.00` |
| **`v4.10`** *(PPO28)* | Zero-Shock ReZero **Ancient Relic ID** + **Boss Power Preview** + Wasted-ET cure (`1.0%` A0 / `0.0%` A10 held-potion death) | `7.33%` (11/150) | `92.7%` / `52.0%` / `38.39` | `1364.79` | **Zero-Shot A10 Win: `3.33%` (1/30)** · Eval peak `Act2 51.0%` / `Act3 13.0%` / `AvgFl 23.21` |
| **`v5.02`** *(PPO28)* | Zero-Shock Macro/Campfire/Pantograph/Shop channels + **One-Sided Removal Hinge** + **Macro-Only Seed-Paired GRPO** + **10% A10 Curriculum** (`1.42` removals/run, `97.6%` Elite WR) | **`8.67%` (13/150)** *(X-Ray **`7.0%`**)* | **`92.0%` / `56.7%` (PPO20) / `39.21` (PPO20)** | **`1520.90`** | `Act2 50.0%` / `Act3 10.0%` / `AvgFl 23.53` (`0.0%` held-potion death, `2.3%` wasted ET) |
| **`v5.03`** *(In Progress)* | Shop **`buy_relic`** + Act 2–3 **`skip_card_reward`** one-sided hinges + live eval behavioral telemetry (`1.43` relics/run, `27.7%` Act 2–3 skip) | *PPO16: `8.00%` (12/150)* | *PPO4: `94.7%` / `55.3%` / **`39.49`*** | *PPO16: `1450.2`* | *PPO12: `Act2 45.0%` / `Act3 9.0%` / `AvgFl 21.72`* |

---

## Versioning Convention (Dual-Track)

To keep AI checkpoints and companion Mod releases unmistakable:
- **AI Strategy Model (`Brain`)**: `v<Major>.<02d>` (disk/tag `v<Major>_<02d>`, e.g. current `v5.01`, next `v5.02` / `v5_02`), with checkpoint snapshots suffixed `-it<N>` (e.g. `v5.02-it36`).
- **Companion Mod (`App/UI`)**: Semantic version `Mod v<X.Y.Z>` (e.g. `Mod v0.5.0`), independent of model weights.
- **Release Bundles**: `Sts2Assistant_Mod<X.Y.Z>_Brain-v<M.mm>-it<N>_<Platform>.zip`.

---

## AI Training Architecture

- **True-Engine Headless Sandbox (`v0.114.0+`)**: Executes the real compiled `sts2.dll` headlessly via a non-destructive Mono.Cecil IL patcher (`Sts2Patcher`) and minimal Godot 4 stubs (`GodotStubs`) — zero hand-rewritten card logic and zero rule drift across EA patches.
- **Strict No-SL Information Barrier**: Enforces `nosl_enforced=true` on all benchmarks and evaluations, canonically sorts `draw_pile` as an unordered multiset, strips RNG/seed internals, and blocks save/load commands (`--allow-debug` is confined strictly to training-only Failure-Driven Restarts).
- **Unified End-to-End Entity Transformer PPO (`Sts2UnifiedEntityAgent`, ~2.25M params)**:
  - Single 4-layer Pre-LN Entity Transformer + Candidate-Action Cross-Attention + ReZero-gated zero-shock residual channels (7 gates in `v5.01`) governing **all** combat and macro decisions end-to-end.
  - **Seed-Paired GRPO Variance Reduction** (`--paired-seeds`): Runs twin stochastic rollouts on identical training seeds to separate action quality from unwinnable-seed RNG noise (strictly training-only; 0% SL leakage).
  - **Cross-Platform Training**: Runs on CUDA, MPS, or CPU (`scripts/train_universal.py` and `notebooks/kaggle_runner.ipynb`) with optional Hugging Face Dataset checkpoint synchronization (`scripts/hf_relay.py`).

---

## Repository Layout

```text
src/
  Sts2Patcher/         # Non-destructive Mono.Cecil IL patcher for headless execution
  Sts2Inspector/       # Reflection / IL metadata inspector
  GodotStubs/          # Minimal Godot 4 stubs for headless execution
  Sts2Headless/        # True-engine JSON-line headless runner + metadata exporter
  Sts2AssistantMod/    # Godot 4.5 C# Mod HUD + pure C# EntityPolicyEngine (.sts2w) + full Event/Relic/Boss advisor
python/sts2_ai/        # Headless env, unified entity obs & model, GIL-free MP pool, PPO + GRPO + SIL trainer
scripts/               # Universal trainer, local X-Ray diagnostic, policy->C# exporter, Mod deployer, HF relay
notebooks/             # Cloud GPU notebook runner (kaggle_runner.ipynb)
configs/               # Customizable rating labels, 101 Ancient rules, 12-Boss counter rules
data/                  # Exported v0.114.0 metadata & 6-character data packs (no proprietary binaries)
tests/                 # Strict No-SL barrier, features/rating, potions/rewards & all-character tests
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
3. **Train locally (CUDA / MPS / CPU) or via notebook**:
   ```bash
   python3 scripts/train_universal.py --profile auto --run-tag v5_03 --stage a0 --iters 64 --a10-mix 0.12 --paired-seeds
   ```
4. **Export weights to pure C# `.sts2w` & deploy the in-game Mod**:
   ```bash
   python3 scripts/export_policy_for_mod.py --ckpt checkpoints/universal_runs/ckpts_v5_02_a0/v5_02_best.pt
   python3 scripts/deploy_mod.py
   ```

---

## Roadmap Snapshot

- **Current Focus**: **Ironclad · Standard · A0 → A10** (pushing strict No-SL A0 past `12%+` and scaling zero-shot A10 wins into consistent A10 mastery via `v5.x`).
- **Next Extensions**: All 6 characters (`Silent`, `Defect`, `Regent`, `Necrobinder`, `Fool` data packs & No-SL verification ready), **Blitz / Dread** modes, and **Multiplayer (Co-op)** assistant (co-op card synergies, relic allocation & consensus voting).

## Copyright & Attribution

- No proprietary *Slay the Spire 2* binaries, `.dll`s, or `.pck` assets are included in this repository.
- Headless stubs and initial simulator scaffolding draw on MIT-licensed ideas from `wuhao21/sts2-cli`, upgraded and extended for STS2 `v0.114.0`, strict No-SL enforcement, A10 Double Boss, full reward/potion parity, and all 6 characters.
