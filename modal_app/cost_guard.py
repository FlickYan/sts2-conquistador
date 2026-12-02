"""Persistent Modal cloud spend estimator with $25 warning and $30 hard stop."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# Modal published on-demand unit rates (USD per second)
RATE_CPU_CORE_PER_SEC = 0.0000131      # ~$0.0472 / vCPU-hr
RATE_MEM_GIB_PER_SEC = 0.00000222      # ~$0.0080 / GiB-hr
RATE_A10G_PER_SEC = 0.000306           # ~$1.10 / GPU-hr

# Empirical overhead factor calibrated against Modal billing dashboard
# (covers container cold-start, scaledown idle window, orchestrator & volume I/O)
BILLING_OVERHEAD_MULTIPLIER = 2.0

WARN_BUDGET_USD = 25.0
HARD_STOP_BUDGET_USD = 30.0


class BudgetLimitExceeded(RuntimeError):
    """Raised before dispatching new cloud work once spend reaches HARD_STOP_BUDGET_USD."""


def estimate_job_cost_usd(
    wall_seconds: float,
    num_containers: int = 1,
    cpu_cores: float = 0.0,
    mem_gib: float = 0.0,
    gpu: str | None = None,
) -> float:
    per_sec = cpu_cores * RATE_CPU_CORE_PER_SEC + mem_gib * RATE_MEM_GIB_PER_SEC
    if gpu and gpu.upper() == "A10G":
        per_sec += RATE_A10G_PER_SEC
    return wall_seconds * num_containers * per_sec * BILLING_OVERHEAD_MULTIPLIER


def reconcile_actual_spend(ledger_path: Path, actual_usd: float, note: str = "reconciled with Modal billing") -> dict[str, Any]:
    """Snap ledger total up to actual Modal billing dashboard value so $25/$30 guards stay accurate."""
    ledger = load_ledger(ledger_path)
    prev = float(ledger.get("total_estimated_usd", 0.0))
    delta = round(actual_usd - prev, 5)
    ledger["total_estimated_usd"] = round(float(actual_usd), 5)
    ledger.setdefault("entries", []).append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job": "billing_reconciliation",
        "est_usd": delta,
        "notes": f"{note} (prev_est={prev:.4f} -> actual={actual_usd:.4f})",
    })
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    return ledger


def load_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        try:
            return json.loads(ledger_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "warn_budget_usd": WARN_BUDGET_USD,
        "hard_stop_budget_usd": HARD_STOP_BUDGET_USD,
        "total_estimated_usd": 0.0,
        "entries": [],
    }


def check_budget_before_run(ledger_path: Path, allow_over_limit: bool = False) -> dict[str, Any]:
    ledger = load_ledger(ledger_path)
    total = float(ledger.get("total_estimated_usd", 0.0))
    if total >= HARD_STOP_BUDGET_USD and not allow_over_limit:
        raise BudgetLimitExceeded(
            f"[BUDGET STOP] Estimated cumulative Modal spend is ${total:.2f} "
            f"(limit=${HARD_STOP_BUDGET_USD:.2f}). Stopping before launching new cloud jobs. "
            f"Review {ledger_path} and confirm with user before proceeding."
        )
    if total >= WARN_BUDGET_USD:
        print(
            f"[BUDGET WARNING] Estimated Modal spend reached ${total:.2f} / ${HARD_STOP_BUDGET_USD:.2f} "
            f"(remaining ~${max(0.0, HARD_STOP_BUDGET_USD - total):.2f})!"
        )
    return ledger


def record_job_cost(
    ledger_path: Path,
    job_name: str,
    wall_seconds: float,
    num_containers: int,
    cpu_cores: float,
    mem_gib: float,
    gpu: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    ledger = load_ledger(ledger_path)
    cost = estimate_job_cost_usd(wall_seconds, num_containers, cpu_cores, mem_gib, gpu)
    ledger["total_estimated_usd"] = round(float(ledger.get("total_estimated_usd", 0.0)) + cost, 5)
    ledger.setdefault("entries", []).append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job": job_name,
        "wall_s": round(wall_seconds, 2),
        "containers": num_containers,
        "cpu": cpu_cores,
        "mem_gib": mem_gib,
        "gpu": gpu,
        "est_usd": round(cost, 5),
        "notes": notes,
    })
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    total = ledger["total_estimated_usd"]
    print(
        f"[COST] {job_name}: +${cost:.4f} | Cumulative: ${total:.4f} / ${HARD_STOP_BUDGET_USD:.2f}"
    )
    if total >= WARN_BUDGET_USD:
        print(
            f"!!! [BUDGET ALERT] Cumulative Modal spend (${total:.2f}) crossed ${WARN_BUDGET_USD:.2f} warning threshold !!!"
        )
    return ledger
