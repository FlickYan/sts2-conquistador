# sts2-conquistador

Strict **No-SL** (non-save-scum, partial-observability fair) **Slay the Spire 2** AI training system & companion in-game C# Mod.

## Highlights
- **True-Engine Headless Sandbox (`v0.114.0+`)**: Runs the real compiled `sts2.dll` headlessly via a non-destructive Mono.Cecil IL patcher (`Sts2Patcher`) and lightweight Godot 4 stubs (`GodotStubs`), with zero reimplemented card mechanics.
- **Version-Adaptive Metadata & Features**: Dynamically extracts cards, relics, potions, powers, monsters, encounters, events, and character packs from live `ModelDb` (`data/meta/` & `data/characters/`) so the neural encoders survive balance patches.
- **Strict No-SL Barrier**: Enforces `nosl_enforced=true` by default, canonically sorts `draw_pile` to prevent draw-order leakage, strips RNG/seed internals, and blocks save/load commands during evaluation (`--allow-debug` is restricted to training-only Failure-Driven Restarts).
- **Neural Macro + Combat Architecture**:
  - **Entity-Attention Macro Value Network** (`Sts2EntityValueNet`) driving counterfactual $\Delta\text{WR}$ dynamic deck/run ratings for card rewards, shops, rest sites, and map pathing.
  - **Entity-Attention MaskablePPO Combat Actor-Critic** (`Sts2CombatActorCritic`) over a 76-action legal mask (hand cards, targeted/non-targeted potions, end turn) with 26-dim player Buff/Debuff and 28-dim Relic/Counter encoders.
  - **Modal A10G Cloud Training Pipeline** with persistent USD budget guardrails (`$25` warning / `$30` hard stop).
- **In-Game C# Companion Mod (`Sts2AssistantMod`)**:
  - Real-time dynamic ratings (`ΔWR` + `S+/S/A/B/C/D` + configurable Chinese community slang in `configs/rating_labels.json`).
  - **No-SL / SL** mode toggle, **6-dimension breakdown** toggle, and structured post-run review logs.

## Repository Layout
```text
src/
  Sts2Patcher/         # Non-destructive Mono.Cecil IL patcher for headless execution
  Sts2Inspector/       # Reflection / IL metadata inspector
  GodotStubs/          # Minimal Godot 4 stubs for headless execution
  Sts2Headless/        # True-engine JSON-line headless runner + metadata exporter
  Sts2AssistantMod/    # In-game C# Mod overlay (Godot 4 + STS2)
python/sts2_ai/        # Headless env, metadata, features, rating, turn planner, Entity Value Net & MaskablePPO
modal_app/             # Modal A10G distributed rollout, BC/PPO + Macro co-training, budget guard
scripts/               # Game importer, mod deployer, character pack exporter, benchmarks
configs/               # Rating tier slang labels
data/                  # Exported v0.114.0 metadata & 6-character data packs (no proprietary binaries)
tests/                 # Strict No-SL barrier, feature/rating, potions/rewards, all-character tests
ROADMAP.md             # Full phased development plan (Phase 0–7)
```

## Quick Start
1. **Import local STS2 binaries** (never committed to git; requires a legitimate Steam copy of Slay the Spire 2):
   ```bash
   python3 scripts/import_game.py
   ```
2. **Build & patch headless host** (`.NET 9.0`):
   ```bash
   dotnet run --project src/Sts2Patcher -- gamebin/raw/sts2.dll gamebin/patched/sts2.dll
   dotnet build src/Sts2Headless -c Release
   ```
3. **Run local verification tests**:
   ```bash
   python3 tests/test_nosl_barrier.py
   python3 tests/test_features_and_rating.py
   python3 tests/test_reward_screen_and_potions.py
   python3 tests/test_all_characters_nosl.py
   ```
4. **Deploy in-game Mod**:
   ```bash
   python3 scripts/deploy_mod.py
   ```
5. **Cloud training on Modal (A10G)**: see [modal_app/README.md](modal_app/README.md).

## Copyright & Attribution
- No proprietary *Slay the Spire 2* binaries, `.dll`s, or `.pck` assets are included in this repository.
- Headless stubs and initial simulator scaffolding draw on MIT-licensed ideas from `wuhao21/sts2-cli`, upgraded and extended for STS2 `v0.114.0`, strict No-SL enforcement, A10 Double Boss, full reward/potion parity, and all 6 characters.
