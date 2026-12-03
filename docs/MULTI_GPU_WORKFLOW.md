# Multi-Platform Zero-Cost GPU Workflow (Mac M5 ↔ Kaggle ↔ Modal)

Switch seamlessly between **Local Apple M5 (MPS)**, **Kaggle (30 hrs/wk free GPU)**, and **Modal ($30/mo free A10G)** with **< 2 minutes** setup and zero wasted progress.

## Architecture

```
  [Local Apple M5 (MPS)]  <----\
                                 \---> [Private Hugging Face Dataset Repo]
  [Kaggle T4/P100 (30h/wk)] <----|       • private/gamebin_bundle.tar.gz (never in public Git!)
                                 /       • runs/ckpts_<tag>_<stage>/{latest.pt, best.pt, state.json, history.jsonl}
  [Modal A10G ($30/mo)]   <----/
```

- **Single training core**: [v4_trainer.py](../python/sts2_ai/v4_trainer.py) auto-detects `CUDA` (`bf16` on A10G/L4, `fp32` on T4/P100), `Apple MPS` (`fp32`), or `CPU`.
- **Anti-clobber sync**: [hf_sync.py](../python/sts2_ai/hf_sync.py) checks `remote_iter > local_iter` before pulling, pushes atomically every 2 iters and on graceful stop (`Ctrl+C` or `--max-minutes`).

---

## One-Time Setup (5 Minutes)

### 1. Local Python env (Apple M5 MPS)
```bash
conda create -n sts2 python=3.11 -y
conda activate sts2
pip install torch numpy huggingface_hub
```

### 2. Configure Private Hugging Face Relay
Create a **Write** token at https://huggingface.co/settings/tokens, then run once on your Mac:
```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxx
export STS2_HF_REPO=<your-hf-username>/sts2-conquistador-private

# Upload private headless runtime bundle (sts2.dll + localization + prebuilt Sts2Headless.dll)
python scripts/hf_relay.py push-gamebin

# Sync your latest Modal checkpoint into HF so Mac M5 & Kaggle can immediately continue from it
python scripts/hf_relay.py modal-to-hf --run-tag v43 --stage a0
```

---

## Daily Zero-Cost Usage

### A. Local Apple M5 (Overnight or Idle Background — $0)
```bash
conda activate sts2
export HF_TOKEN=hf_xxxxxxxxxxxxxxxx
export STS2_HF_REPO=<your-hf-username>/sts2-conquistador-private

# Overnight (6 workers x 3 envs, 8h wall-clock cap, auto-syncs to HF every 2 iters + on Ctrl+C)
python scripts/train_v4_universal.py --profile m5_night --run-tag v43 --stage a0 --iters 60

# Daytime light background (3 workers x 2 envs, stays snappy while working)
python scripts/train_v4_universal.py --profile m5_day --run-tag v43 --stage a0 --iters 60
```

### B. Kaggle Free GPU (30 hrs/week, up to 11h Unattended Background — $0)
1. Upload [notebooks/kaggle_v4_runner.ipynb](../notebooks/kaggle_v4_runner.ipynb) to Kaggle.
2. Right sidebar: **Accelerator -> GPU T4 x2** (or P100), **Internet -> On**.
3. `Add-ons -> Secrets`: add `HF_TOKEN` and `HF_REPO`.
4. Click **Save Version -> Save & Run All (Commit)** — runs up to 11 hours even with your browser closed, syncing to HF every 2 iters and exiting cleanly before the 12h limit.

### C. Modal Monthly Free Sprint ($30/mo — Fastest 16 vCPU + A10G)
When your Modal monthly $30 credit resets:
```bash
# 1. Pull latest Mac/Kaggle progress from HF into Modal Volume
python scripts/hf_relay.py hf-to-modal --run-tag v43 --stage a0

# 2. Run fast A10G sprint on Modal (auto-resumes from last_iter + 1!)
/Users/flicker/miniconda3/bin/modal run --detach modal_app/train_v4_modal.py \
  --stage a0 --run-tag v43 --iters 80 --games-per-iter 800 --eval-games 200 --eval-every 4 \
  --num-workers 8 --envs-per-worker 4 --reconcile-usd 0.01

# 3. Sync Modal results back to HF when finished
python scripts/hf_relay.py modal-to-hf --run-tag v43 --stage a0
```
