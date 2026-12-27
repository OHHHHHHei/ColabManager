"""Compare eligible Colab accounts without reserving a queue slot or requesting a VM."""

from concurrent.futures import ThreadPoolExecutor
from statistics import median
from typing import Any

from . import gpuops, status
from .accounts import aliases
from .colab import Usage
from .jobs import Experiment, Run, reservations, runs, uncertain_requests
from .local import Problem, identifier


def _rates(records: list[Run]) -> dict[str, list[float]]:
    """Account burn is attributable to one model only with a single assignment."""
    rates: dict[str, list[float]] = {}

    def add(hardware: str | None, usage: Usage | None) -> None:
        if hardware and usage and usage.assignments == 1 and usage.cu_per_hour > 0:
            rates.setdefault(hardware, []).append(usage.cu_per_hour)

    for run in records:
        # Older records may only name the requested hardware. Never guess a fallback.
        only = None if run.spec.fallback_gpus else run.spec.hardware
        for session in run.previous:
            add(session.hardware or only, session.usage)
        if run.endpoint and run.failure != "hardware_mismatch":
            add(run.allocation.target or only, run.usage)
    return rates


def _estimate(spec: Experiment, usage: Usage, rates: list[float]) -> dict[str, Any]:
    """Apply the monitor's reserve and save policy to a historical rate, if known."""
    rate = median(rates) if rates else None
    uncertainty = "unknown"
    if rates:
        uncertainty = "single_sample" if len(rates) == 1 else "historical"
    projected = usage.model_copy(update={"cu_per_hour": rate or 0})
    save_in = spec.save_in(projected)
    if save_in is not None and spec.max_minutes is not None:
        save_in = min(save_in, spec.max_minutes)
    fits = None
    if spec.expected_minutes is not None:
        if spec.max_minutes is not None and spec.expected_minutes > spec.max_minutes:
            fits = False
        elif save_in is not None:
            fits = spec.expected_minutes <= save_in
    return {
        "samples": len(rates),
        "uncertainty": uncertainty,
        "cu_per_hour": rate,
        "expected_cu": rate * spec.expected_minutes / 60
        if rate and spec.expected_minutes
        else None,
        "observed_cu_per_hour_range": [min(rates), max(rates)] if len(rates) > 1 else None,
        "minutes_to_reserve": projected.minutes(spec.reserve_cu),
        "save_in_minutes": save_in,
        "fits_expected": fits,
    }


def _rank(spec: Experiment, row: dict[str, Any]) -> tuple[bool, bool, int, float]:
    """Prefer a predicted fit, then requested hardware order, then higher balance."""
    return (
        row["reason"] != "ready",
        spec.expected_minutes is not None and row["estimate"]["fits_expected"] is not True,
        spec.targets.index(row["hardware"]),
        -row["balance_cu"],
    )


def _candidate(
    spec: Experiment, alias: str, owner: str | None, rates: dict[str, list[float]]
) -> dict[str, Any]:
    row: dict[str, Any] = {"account": alias, "reserved_by": owner}
    if owner:
        return {**row, "reason": "busy"}
    reason, usage = status.availability(spec, status.snapshot(alias))
    if usage is None:
        return {**row, "reason": reason}
    targets = spec.eligible_targets(usage)
    row.update(balance_cu=usage.balance_cu, eligible_targets=targets)
    if reason != "ready":
        return {**row, "reason": reason}

    choices = []
    for hardware in targets:
        estimate = _estimate(spec, usage, rates.get(hardware, []))
        reason = "ready"
        if estimate["save_in_minutes"] == 0:
            reason = "low_budget"
        elif estimate["fits_expected"] is False:
            reason = "insufficient_runtime"
        choices.append({**row, "hardware": hardware, "estimate": estimate, "reason": reason})
    best = min(choices, key=lambda item: _rank(spec, item))
    skipped = choices[: targets.index(best["hardware"])]
    if skipped:
        best["skipped_targets"] = {
            item["hardware"]: "rate_unknown" if item["reason"] == "ready" else item["reason"]
            for item in skipped
        }
    return best


def _lab(spec: Experiment) -> dict[str, Any]:
    if not spec.lab:
        return {"error": "lab_not_configured"}
    host = spec.lab.host
    try:
        result = gpuops.invoke("status", "--server", host)
    except Problem as exc:
        return {"host": host, "error": exc.code}
    for row in result.get("servers", []):
        if row["server"]["id"] == host:
            return {
                "host": host,
                "online": row.get("online"),
                "worker_ready": row.get("worker", {}).get("ready"),
            }
    return {"host": host, "error": result.get("error_code") or "gpuops_unavailable"}


def route(
    spec: Experiment, accounts: list[str] | None = None, *, with_lab: bool = False
) -> dict[str, Any]:
    """Suggest a single allowed model. Eligibility is not a capacity observation."""
    selected = aliases() if accounts is None else [identifier(name) for name in accounts]
    if len(selected) != len(set(selected)):
        raise Problem("duplicate_account", "List each account only once.")
    records = runs()
    owners = reservations(records)
    rates = _rates(records)

    def inspect(alias: str) -> dict[str, Any]:
        return _candidate(spec, alias, owners.get(alias), rates)

    with ThreadPoolExecutor(max_workers=6) as pool:
        candidates = list(pool.map(inspect, selected))
    uncertain = uncertain_requests(records)
    for row in candidates:
        if row["account"] in uncertain:
            row["uncertain_run_ids"] = uncertain[row["account"]]
    ready = [row for row in candidates if row["reason"] == "ready"]
    best = min(ready, key=lambda item: _rank(spec, item), default=None)
    reason = "no_ready_account" if selected else "no_accounts"
    if best:
        if best["estimate"]["fits_expected"]:
            reason = "fits_expected"
        elif not best["estimate"]["samples"]:
            reason = "rate_unknown"
        else:
            reason = "hardware_preference"
    result = {
        "ok": True,
        "dry_run": True,
        "id": spec.id,
        "targets": spec.targets,
        "expected_minutes": spec.expected_minutes,
        "reserve_cu": spec.reserve_cu,
        "save_minutes": spec.save_minutes,
        "recommended_account": best["account"] if best else None,
        "recommended_hardware": best["hardware"] if best else None,
        "reason": reason,
        "candidates": candidates,
    }
    if with_lab:
        result["lab"] = _lab(spec)
    return result
