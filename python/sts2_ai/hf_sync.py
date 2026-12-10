"""Hugging Face Private Dataset Relay for seamless cross-platform checkpoint & gamebin sync.

Enables <2 minute hopping between:
  - Local Apple Silicon Mac (MPS, $0 forever)
  - Kaggle Notebooks (30 hrs/wk free T4/P100 background sessions)
  - Modal ($30/mo free A10G sprints)

Copyright hygiene:
  - Proprietary `sts2.dll` & localization files are ONLY synced to a user-owned
    PRIVATE Hugging Face Dataset repo (`private=True`), NEVER to public git.
"""
from __future__ import annotations

import json
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Any


def _get_token(token: str | None = None) -> str | None:
    return token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _get_api(token: str | None = None) -> Any:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --hf-repo sync. Install with: pip install huggingface_hub"
        ) from exc
    return HfApi(token=_get_token(token))


def ensure_private_dataset_repo(repo_id: str, token: str | None = None) -> None:
    """Create the private HF dataset repo if it does not already exist."""
    api = _get_api(token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)


def _remote_run_prefix(run_tag: str, stage: str) -> str:
    return f"runs/ckpts_{run_tag}_{stage}"


def sync_pull_run_state(
    repo_id: str,
    run_tag: str,
    stage: str,
    local_dir: Path,
    fdr_dir: Path | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Pull latest state/checkpoints from HF Private Repo if remote is newer than local."""
    from huggingface_hub import hf_hub_download

    tok = _get_token(token)
    api = _get_api(tok)
    local_dir.mkdir(parents=True, exist_ok=True)

    prefix = _remote_run_prefix(run_tag, stage)
    try:
        remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except Exception as exc:
        print(f"[HF-SYNC] Could not list {repo_id}: {exc}", flush=True)
        return {"pulled": False, "reason": str(exc)}

    state_name = f"{run_tag}_state.json"
    remote_state = f"{prefix}/{state_name}"
    local_state = local_dir / state_name

    # Compare last_iter so we NEVER overwrite newer local progress with an older remote snapshot
    local_iter = -1
    if local_state.exists():
        try:
            local_iter = int(json.loads(local_state.read_text(encoding="utf-8")).get("last_iter", -1))
        except Exception:
            local_iter = -1

    remote_iter = -1
    if remote_state in remote_files:
        try:
            tmp_st = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=remote_state, token=tok))
            remote_iter = int(json.loads(tmp_st.read_text(encoding="utf-8")).get("last_iter", -1))
        except Exception as exc:
            print(f"[HF-SYNC] Warning reading remote state: {exc}", flush=True)

    if remote_iter <= local_iter:
        print(
            f"[HF-SYNC] Local is up-to-date (local_iter={local_iter}, remote_iter={remote_iter}); skipping pull.",
            flush=True,
        )
        return {"pulled": False, "local_iter": local_iter, "remote_iter": remote_iter}

    wanted = [
        f"{run_tag}_state.json",
        f"{run_tag}_latest.pt",
        f"{run_tag}_best.pt",
        f"{run_tag}_best_a10.pt",
        f"{run_tag}_soup.pt",
        f"sprint_{run_tag}_history.jsonl",
        f"{run_tag}_sil_buffer.npz",
    ]
    pulled_files: list[str] = []
    for fname in wanted:
        rpath = f"{prefix}/{fname}"
        if rpath in remote_files:
            dl = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rpath, token=tok))
            (local_dir / fname).write_bytes(dl.read_bytes())
            pulled_files.append(fname)

    # Pull shared FDR failure pool snapshot if present
    fdr_remote = f"{prefix}/fdr_pool.tar.gz"
    if fdr_dir is not None and fdr_remote in remote_files:
        try:
            fdr_dir.mkdir(parents=True, exist_ok=True)
            dl = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=fdr_remote, token=tok))
            with tarfile.open(dl, "r:gz") as tf:
                tf.extractall(fdr_dir)
            pulled_files.append("fdr_pool.tar.gz")
        except Exception as exc:
            print(f"[HF-SYNC] Non-fatal FDR pull error: {exc}", flush=True)

    print(f"[HF-SYNC] Pulled iter {remote_iter} from {repo_id}/{prefix}: {pulled_files}", flush=True)
    return {"pulled": True, "remote_iter": remote_iter, "files": pulled_files}


def sync_pull_init_ckpt(
    repo_id: str,
    remote_rel_path: str,
    local_dst: Path,
    token: str | None = None,
) -> Path:
    """Download a specific init checkpoint (e.g. `runs/ckpts_v42_a0/v42_best.pt`) from HF Private Repo."""
    from huggingface_hub import hf_hub_download

    tok = _get_token(token)
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    dl = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=remote_rel_path, token=tok))
    local_dst.write_bytes(dl.read_bytes())
    print(f"[HF-SYNC] Downloaded init ckpt {repo_id}/{remote_rel_path} -> {local_dst}", flush=True)
    return local_dst


def sync_push_run_state(
    repo_id: str,
    run_tag: str,
    stage: str,
    local_dir: Path,
    fdr_dir: Path | None = None,
    include_fdr: bool = False,
    token: str | None = None,
    commit_msg: str | None = None,
) -> bool:
    """Atomically push checkpoints + state + history to HF Private Repo in a single commit."""
    from huggingface_hub import CommitOperationAdd

    tok = _get_token(token)
    api = _get_api(tok)
    ensure_private_dataset_repo(repo_id, tok)

    prefix = _remote_run_prefix(run_tag, stage)
    ops: list[Any] = []
    push_names = [
        f"{run_tag}_state.json",
        f"{run_tag}_latest.pt",
        f"{run_tag}_best.pt",
        f"{run_tag}_best_a10.pt",
        f"{run_tag}_soup.pt",
        f"sprint_{run_tag}_history.jsonl",
    ]
    if include_fdr:
        push_names.append(f"{run_tag}_sil_buffer.npz")
    for fname in push_names:
        p = local_dir / fname
        if p.exists():
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix}/{fname}", path_or_fileobj=str(p)))

    tmp_fdr_tar: Path | None = None
    if include_fdr and fdr_dir is not None and fdr_dir.exists():
        fdr_files = sorted(fdr_dir.glob("*.json"))[:160]
        if fdr_files:
            fd, tname = tempfile.mkstemp(suffix=".tar.gz")
            os.close(fd)
            tmp_fdr_tar = Path(tname)
            with tarfile.open(tmp_fdr_tar, "w:gz") as tf:
                for fp in fdr_files:
                    tf.add(fp, arcname=fp.name)
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix}/fdr_pool.tar.gz", path_or_fileobj=str(tmp_fdr_tar)))

    if not ops:
        return False

    try:
        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message=commit_msg or f"sync {run_tag}_{stage}",
        )
        print(f"[HF-SYNC] Pushed {len(ops)} files -> {repo_id}/{prefix}", flush=True)
        return True
    except Exception as exc:
        print(f"[HF-SYNC] Warning: push failed (will retry next iter): {exc}", flush=True)
        return False
    finally:
        if tmp_fdr_tar is not None and tmp_fdr_tar.exists():
            try:
                tmp_fdr_tar.unlink()
            except Exception:
                pass


def sync_push_gamebin_bundle(
    repo_id: str,
    repo_root: Path,
    token: str | None = None,
) -> None:
    """Pack minimal headless runtime assets into `private/gamebin_bundle.tar.gz` on PRIVATE HF repo."""
    tok = _get_token(token)
    api = _get_api(tok)
    ensure_private_dataset_repo(repo_id, tok)

    fd, tname = tempfile.mkstemp(suffix=".tar.gz")
    os.close(fd)
    tar_p = Path(tname)
    try:
        added = 0
        with tarfile.open(tar_p, "w:gz") as tf:
            # 1. Patched game DLLs + localization
            for sub in ("gamebin/patched", "gamebin/localization_eng", "gamebin/localization_zhs"):
                src = repo_root / sub
                if src.exists():
                    tf.add(src, arcname=sub)
                    added += 1
            # 2. Pure-IL prebuilt Sts2Headless Release outputs (works on Linux x64/arm64 + macOS!)
            prebuilt_src = repo_root / "src/Sts2Headless/bin/Release/net9.0"
            if prebuilt_src.exists():
                for fname in (
                    "Sts2Headless.dll",
                    "Sts2Headless.deps.json",
                    "Sts2Headless.runtimeconfig.json",
                    "GodotSharp.dll",
                ):
                    fp = prebuilt_src / fname
                    if fp.exists():
                        tf.add(fp, arcname=f"prebuilt/{fname}")
                        added += 1
            # 3. Latest metadata export
            meta_p = repo_root / "data/meta/latest.json"
            if meta_p.exists():
                tf.add(meta_p, arcname="data/meta/latest.json")
                added += 1

        size_mb = tar_p.stat().st_size / (1024 * 1024)
        print(f"[HF-SYNC] Uploading private/gamebin_bundle.tar.gz ({size_mb:.1f} MB, {added} groups)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(tar_p),
            path_in_repo="private/gamebin_bundle.tar.gz",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Update private headless gamebin bundle",
        )
        print(f"[HF-SYNC] Uploaded gamebin bundle to private repo {repo_id}!", flush=True)
    finally:
        if tar_p.exists():
            tar_p.unlink()


def sync_pull_gamebin_bundle(
    repo_id: str,
    target_root: Path,
    token: str | None = None,
) -> Path:
    """Download & unpack `private/gamebin_bundle.tar.gz` into `target_root` (for Kaggle / fresh cloud boxes)."""
    from huggingface_hub import hf_hub_download

    tok = _get_token(token)
    target_root.mkdir(parents=True, exist_ok=True)
    marker = target_root / "prebuilt/Sts2Headless.dll"
    patched_dll = target_root / "gamebin/patched/sts2.dll"
    if marker.exists() and patched_dll.exists():
        print(f"[HF-SYNC] Gamebin bundle already unpacked at {target_root}", flush=True)
        return marker

    dl = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename="private/gamebin_bundle.tar.gz", token=tok))
    with tarfile.open(dl, "r:gz") as tf:
        tf.extractall(target_root)
    print(f"[HF-SYNC] Unpacked gamebin bundle -> {target_root}", flush=True)
    return marker
