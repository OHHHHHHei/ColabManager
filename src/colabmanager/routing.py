"""Compare eligible Colab accounts without reserving a queue slot or requesting a VM."""

from concurrent.futures import ThreadPoolExecutor
from statistics import median
from typing import Any

from . import efficiency, gpuops, status
from .accounts import aliases
from .colab import Usage
from .jobs import Experiment, Run, reservations, runs, uncertain_requests
from .local import Problem, identifier


def _rates(records: list[Run]) -> dict[str, list[float]]:
    """Account burn is attributable to one model only with a single assignment."""
    rates: dict[str, list[float]] = {}

    for run in records:
        for model, session in efficiency.sessions(run):
            rate = session.measurements.rate(session.usage)
            if model and rate:
                rates.setdefault(model, []).append(rate)
    return rates


def _preferences(spec: Experiment, records: list[Run], objective: str) -> dict[str, Any]:
    """Change the preference order only when all requested models are comparable."""
    metric = efficiency.METRICS[objective]
    target = efficiency.workload(spec)
    peers = [run for run in records if efficiency.workload(run.spec) == target]
    groups = efficiency.benchmark(peers)["groups"]
    history = {group["hardware"]: group for group in groups}
    scores = {}
    for model in spec.targets:
        group = history.get(model, {})
        scores[model] = {
            "median": group.get(metric),
            "samples": group.get(f"{metric}_samples", 0),
            "range": group.get(f"{metric}_range"),
        }
    order = spec.targets
    if len(order) == 1:
        reason = "single_model"
    elif any(item["median"] is None for item in scores.values()):
        reason = "incomplete_history"
    else:
        order.sort(key=lambda model: scores[model]["median"])
        reason = "matched_history"
    return {
        "objective": objective,
        "metric": metric,
        "reason": reason,
        "order": order,
        "models": scores,
    }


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


def _rank(spec: Experiment, row: dict[str, Any], order: list[str]) -> tuple[bool, bool, int, float]:
    """Prefer a predicted fit, then requested hardware order, then higher balance."""
    return (
        row["reason"] != "ready",
        spec.expected_minutes is not None and row["estimate"]["fits_expected"] is not True,
        order.index(row["hardware"]),
        -row["balance_cu"],
    )


def _candidate(
    spec: Experiment, alias: str, owner: str | None, rates: dict[str, list[float]], order: list[str]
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
    best = min(choices, key=lambda item: _rank(spec, item, order))
    skipped = choices[: targets.index(best["hardware"])]
    if skipped:
        reasons = {}
        for item in skipped:
            why = item["reason"]
            if why == "ready":
                why = (
                    "rate_unknown"
                    if best["estimate"]["fits_expected"] and not item["estimate"]["fits_expected"]
                    else "benchmark_preference"
                )
            reasons[item["hardware"]] = why
        best["skipped_targets"] = reasons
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
    spec: Experiment,
    accounts: list[str] | None = None,
    *,
    with_lab: bool = False,
    optimize: str | None = None,
) -> dict[str, Any]:
    """Suggest a single allowed model. Eligibility is not a capacity observation."""
    selected = aliases() if accounts is None else [identifier(name) for name in accounts]
    if len(selected) != len(set(selected)):
        raise Problem("duplicate_account", "List each account only once.")
    records = runs()
    owners = reservations(records)
    rates = _rates(records)
    preferences = _preferences(spec, records, optimize) if optimize else None
    order = preferences["order"] if preferences else spec.targets

    def inspect(alias: str) -> dict[str, Any]:
        return _candidate(spec, alias, owners.get(alias), rates, order)

    with ThreadPoolExecutor(max_workers=6) as pool:
        candidates = list(pool.map(inspect, selected))
    uncertain = uncertain_requests(records)
    for row in candidates:
        if row["account"] in uncertain:
            row["uncertain_run_ids"] = uncertain[row["account"]]
    ready = [row for row in candidates if row["reason"] == "ready"]
    best = min(ready, key=lambda item: _rank(spec, item, order), default=None)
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
    if preferences:
        result["optimization"] = preferences
    if with_lab:
        result["lab"] = _lab(spec)
    return result
