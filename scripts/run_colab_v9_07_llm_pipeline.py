#!/usr/bin/env python3
"""One-shot Colab pipeline for Brain v9.07: Qwen4-35B-A3B card semantics -> Stage-B training.

Paste into ONE Colab cell (GPU runtime: H100 80GB + High-RAM. The official vLLM recipe for Qwen4 lists
Hopper/Blackwell only; A100 80GB may work for the FP8 checkpoint but is untested; L4 / A100-40GB cannot fit it):

    import os
    os.environ["HF_TOKEN"] = "hf_..."              # your token (Colab secrets recommended)
    os.environ["STS2_HF_REPO"] = "<user>/<private-dataset-repo>"
    !curl -sSL https://raw.githubusercontent.com/FlickYan/sts2-conquistador/claude/gracious-ptolemy-4jwzu5/scripts/run_colab_v9_07_llm_pipeline.py -o /content/run_v907.py && python3 /content/run_v907.py

Steps (each one is skipped when its output already exists, so re-running after a disconnect resumes):
  1. clone / update the repo branch into /content/sts2
  2. semantics: reuse data/semantics/card_semantics.json -> else pull it from the HF dataset repo
     -> else install vLLM nightly in an ISOLATED venv (training torch untouched), serve
     Qwen/Qwen4-35B-A3B-FP8 text-only, run scripts/build_card_semantics.py, stop vLLM, push the
     result (+ cache + report) to HF
  3. hand over to scripts/run_colab_v9_macro_ladder.py with --semantics + archetype exploration

Environment knobs (all optional except HF_TOKEN / STS2_HF_REPO):
  STS2_GIT_BRANCH        (default claude/gracious-ptolemy-4jwzu5)
  STS2_LLM_MODEL         (default Qwen/Qwen4-35B-A3B-FP8; 39.7 GB GPU + 20.5 GB host RAM)
  STS2_LLM_SAMPLES       (default 3)      STS2_LLM_CONCURRENCY (default 64)
  STS2_SKIP_LLM=1        -> skip step 2, train with Part B only (config core-card prior)
  STS2_LLM_ONLY=1        -> stop after step 2 (inspect the report before training)
  STS2_RUN_TAG           (default v9_07_sem_arch)   STS2_ARCH_EXPLORE_FRAC (default 0.67)
  plus every STS2_* knob of scripts/run_colab_v9_macro_ladder.py (ITERS, WORKERS, ...)
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/FlickYan/sts2-conquistador.git"
REPO_DIR = Path("/content/sts2")
VLLM_VENV = Path("/content/vllm-venv")
VLLM_LOG = Path("/content/vllm.log")
SEM_REL = "data/semantics/card_semantics.json"
HF_SEM_PREFIX = "semantics"

GIT_BRANCH = os.environ.get("STS2_GIT_BRANCH", "claude/gracious-ptolemy-4jwzu5").strip()
LLM_MODEL = os.environ.get("STS2_LLM_MODEL", "Qwen/Qwen4-35B-A3B-FP8").strip()
LLM_PORT = int(os.environ.get("STS2_LLM_PORT", "8000"))
LLM_SAMPLES = os.environ.get("STS2_LLM_SAMPLES", "3")
LLM_CONCURRENCY = os.environ.get("STS2_LLM_CONCURRENCY", "64")
LLM_READY_TIMEOUT_S = int(os.environ.get("STS2_LLM_READY_TIMEOUT_S", "4200"))
CHARACTER = os.environ.get("STS2_CHARACTER", "Ironclad")
SKIP_LLM = os.environ.get("STS2_SKIP_LLM", "") == "1"
LLM_ONLY = os.environ.get("STS2_LLM_ONLY", "") == "1"
HF_REPO = os.environ.get("STS2_HF_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()


def log(msg: str) -> None:
    print(f"[V9.07-PIPELINE] {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def gpu_info() -> tuple[str, int, int]:
    """(name, total_MiB, used_MiB) of GPU 0, or ("none", 0, 0)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()[0]
        name, tot, used = [x.strip() for x in out.split(",")]
        return name, int(tot), int(used)
    except Exception:
        return "none", 0, 0


def host_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return 0.0


def ensure_repo() -> None:
    if (REPO_DIR / ".git").exists():
        run(["git", "fetch", "--depth", "1", "origin", GIT_BRANCH], cwd=REPO_DIR)
        run(["git", "checkout", "-B", GIT_BRANCH, "FETCH_HEAD"], cwd=REPO_DIR)
    else:
        run(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, REPO_URL, str(REPO_DIR)])


# ---------------------------------------------------------------------------------------------
# HF persistence of the semantics artefacts (private dataset repo used by hf_sync.py)
# ---------------------------------------------------------------------------------------------

def hf_pull_semantics() -> bool:
    if not (HF_REPO and HF_TOKEN):
        return False
    try:
        from huggingface_hub import hf_hub_download

        for name in ("card_semantics.json", "card_semantics_report.md"):
            p = hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=f"{HF_SEM_PREFIX}/{name}", token=HF_TOKEN)
            dst = REPO_DIR / "data/semantics" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(p).read_bytes())
        log(f"pulled semantics from hf://{HF_REPO}/{HF_SEM_PREFIX}/")
        return True
    except Exception as exc:
        log(f"no semantics on HF yet ({type(exc).__name__})")
        return False


def hf_push_semantics() -> None:
    if not (HF_REPO and HF_TOKEN):
        log("HF_TOKEN / STS2_HF_REPO not set: semantics stay local only (lost if the runtime resets!)")
        return
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)
    for name in ("card_semantics.json", "card_semantics_report.md", "card_semantics.cache.jsonl"):
        p = REPO_DIR / "data/semantics" / name
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{HF_SEM_PREFIX}/{name}", repo_id=HF_REPO, repo_type="dataset")
    log(f"pushed semantics to hf://{HF_REPO}/{HF_SEM_PREFIX}/")


def hf_pull_cache() -> None:
    """Resume a half-finished LLM pass after a Colab disconnect."""
    if not (HF_REPO and HF_TOKEN):
        return
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=f"{HF_SEM_PREFIX}/card_semantics.cache.jsonl", token=HF_TOKEN)
        dst = REPO_DIR / "data/semantics/card_semantics.cache.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes(Path(p).read_bytes())
            log("restored LLM answer cache from HF")
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------
# vLLM (isolated venv so the training torch/CUDA stack is never touched)
# ---------------------------------------------------------------------------------------------

def ensure_vllm() -> Path:
    vllm_bin = VLLM_VENV / "bin/vllm"
    if vllm_bin.exists():
        return vllm_bin
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    run(["uv", "venv", str(VLLM_VENV), "--python", "3.12"])
    # Qwen4 needs vLLM >= 0.36.0 -> nightly wheel (vLLM recipe for Qwen/Qwen4-35B-A3B)
    run([
        "uv", "pip", "install", "--python", str(VLLM_VENV / "bin/python"), "-U", "vllm",
        "--torch-backend=auto", "--extra-index-url", "https://wheels.vllm.ai/nightly",
    ])
    return vllm_bin


def start_vllm(vllm_bin: Path, gpu_name: str) -> subprocess.Popen:
    hopper_or_newer = any(t in gpu_name.upper() for t in ("H100", "H200", "B200", "B300", "GB200", "GB300", "RTX PRO 6000"))
    cmd = [
        str(vllm_bin), "serve", LLM_MODEL,
        "--port", str(LLM_PORT),
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.88",
        "--disable-flashinfer-autotune",
        "--language-model-only",        # text-only: skip the vision encoder
        "--reasoning-parser", "qwen4",
    ]
    if hopper_or_newer:
        # Native NVFP4 K/V cache (QAT) + FP8 QSA indexer cache, as in the official vLLM recipe
        cmd += ["--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8"]
    env = os.environ.copy()
    env["VLLM_USE_RUST_FRONTEND"] = "1"
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = str(LLM_READY_TIMEOUT_S)  # first start JIT-compiles FlashInfer kernels
    if HF_TOKEN:
        env["HF_TOKEN"] = HF_TOKEN
    log("starting vLLM: " + " ".join(cmd) + f"  (log: {VLLM_LOG})")
    fh = VLLM_LOG.open("w")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)


def wait_vllm(proc: subprocess.Popen) -> str:
    url = f"http://127.0.0.1:{LLM_PORT}/v1/models"
    t0 = time.time()
    last = 0.0
    while time.time() - t0 < LLM_READY_TIMEOUT_S:
        if proc.poll() is not None:
            tail = "\n".join(VLLM_LOG.read_text(errors="replace").splitlines()[-80:])
            raise RuntimeError(f"vLLM exited with code {proc.returncode}. Last log lines:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                served = json.loads(r.read())["data"][0]["id"]
                log(f"vLLM ready after {time.time() - t0:.0f}s, serving {served}")
                return served
        except Exception:
            pass
        if time.time() - last > 60:
            last = time.time()
            tail = VLLM_LOG.read_text(errors="replace").splitlines()[-1:] if VLLM_LOG.exists() else []
            log(f"waiting for vLLM ({time.time() - t0:.0f}s) ... {tail[0][:160] if tail else ''}")
        time.sleep(5)
    raise RuntimeError(f"vLLM not ready after {LLM_READY_TIMEOUT_S}s (see {VLLM_LOG})")


def stop_vllm(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
    for _ in range(60):  # make sure the 40 GB of weights left the GPU before training starts
        _, _, used = gpu_info()
        if used < 2000:
            break
        time.sleep(2)
    log(f"vLLM stopped; GPU memory in use now {gpu_info()[2]} MiB")


def build_semantics(gpu_name: str) -> None:
    hf_pull_cache()
    vllm_bin = ensure_vllm()
    proc = start_vllm(vllm_bin, gpu_name)
    try:
        served = wait_vllm(proc)
        env = os.environ.copy()
        env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
        run([
            sys.executable, "-u", "scripts/build_card_semantics.py",
            "--base-url", f"http://127.0.0.1:{LLM_PORT}/v1",
            "--model", served,
            "--characters", CHARACTER,
            "--samples", LLM_SAMPLES,
            "--concurrency", LLM_CONCURRENCY,
        ], cwd=REPO_DIR, env=env)
    finally:
        stop_vllm(proc)
    hf_push_semantics()


def main() -> None:
    if not HF_REPO or not HF_TOKEN:
        raise RuntimeError("Set HF_TOKEN and STS2_HF_REPO first (training pulls the private game bundle from HF).")
    gpu_name, gpu_mib, _ = gpu_info()
    ram = host_ram_gb()
    log(f"GPU={gpu_name} ({gpu_mib / 1024:.0f} GB) host RAM={ram:.0f} GB branch={GIT_BRANCH}")
    ensure_repo()

    sem_path = REPO_DIR / SEM_REL
    if SKIP_LLM:
        log("STS2_SKIP_LLM=1 -> Part B only (archetype prior from configs/card_archetypes.json)")
        sem_arg = ""
    else:
        req_chars = {c.strip().upper() for c in CHARACTER.split(",") if c.strip()}
        need_build = True
        if sem_path.exists() or hf_pull_semantics():
            try:
                cur_sem = json.loads(sem_path.read_text(encoding="utf-8"))
                have_chars = {k.upper() for k in (cur_sem.get("archetypes") or {})}
                if req_chars.issubset(have_chars) and os.environ.get("STS2_FORCE_LLM", "") != "1":
                    need_build = False
                else:
                    log(f"existing semantics has {sorted(have_chars)}, missing {sorted(req_chars - have_chars)} -> running LLM")
            except Exception:
                need_build = True
        if need_build:
            if gpu_mib < 75 * 1024:
                raise RuntimeError(
                    f"{gpu_name} has {gpu_mib / 1024:.0f} GB; {LLM_MODEL} needs ~40 GB of weights + KV cache "
                    "(H100 80GB / A100 80GB). Switch the Colab runtime, or set STS2_SKIP_LLM=1 to train Part B only."
                )
            if not any(t in gpu_name.upper() for t in ("H100", "H200", "B200", "B300", "GB200", "GB300", "RTX PRO 6000")):
                log(f"WARNING: {gpu_name} is not in the official Qwen4 vLLM recipe (Hopper/Blackwell); serving may fail")
            if ram < 40:
                log(f"WARNING: only {ram:.0f} GB host RAM; Qwen4 keeps a 20.5 GB N-gram table in host memory (use High-RAM)")
            build_semantics(gpu_name)
        sem = json.loads(sem_path.read_text(encoding="utf-8"))
        log(f"semantics ready: model={sem.get('model')} cards={len(sem.get('cards', {}))} failed={len(sem.get('failed', []))}")
        log(f"review: {REPO_DIR / 'data/semantics/card_semantics_report.md'}")
        sem_arg = SEM_REL
    if LLM_ONLY:
        log("STS2_LLM_ONLY=1 -> stopping before training")
        return

    env = os.environ.copy()
    env.setdefault("STS2_GIT_BRANCH", GIT_BRANCH)
    env.setdefault("STS2_RUN_TAG", "v9_07_sem_arch" if sem_arg else "v9_07_arch_only")
    env.setdefault("STS2_ARCH_EXPLORE_FRAC", "0.67")
    if sem_arg:
        env.setdefault("STS2_SEMANTICS", sem_arg)
    log(
        f"launching Stage-B training: run_tag={env['STS2_RUN_TAG']} semantics={env.get('STS2_SEMANTICS', '-')} "
        f"arch_explore_frac={env['STS2_ARCH_EXPLORE_FRAC']}"
    )
    run([sys.executable, "-u", "scripts/run_colab_v9_macro_ladder.py"], cwd=REPO_DIR, env=env)


if __name__ == "__main__":
    main()
