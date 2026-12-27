"""Read-only snapshots. Failure on one account must not hide another."""

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import agent, gpuops
from .accounts import aliases
from .colab import Colab, Usage
from .jobs import TERMINAL, Experiment, Run, active_queue, reservations, runs
from .local import problem, timestamp
from .scheduler import CANCEL


def queue_info(run: Run) -> dict[str, Any]:
    entry = run.allocation
    # Older records have no observed wait interval.
    known = "allocation" in run.model_fields_set
    elapsed = (entry.finished_at or time.time()) - entry.entered_at
    result: dict[str, Any] = {
        "targets": run.spec.targets,
        "target": entry.target if known else run.spec.hardware,
        "attempts": entry.attempts if known else None,
        "reason": entry.reason,
        "waited_seconds": max(0, int(elapsed)) if known else None,
        "next_attempt_at": entry.next_attempt_at,
        "deadline": run.deadline if known else None,
        "cancel_requested": (run.folder / CANCEL).exists(),
    }
    if run.race_accounts:
        winner = run.account if run.endpoint else None
        result["winner"] = winner
        result["requests"] = {
            request.account: {
                "phase": "winner" if request.account == winner else request.phase,
                "target": request.allocation.target,
                "attempts": request.allocation.attempts,
                "reason": request.error or request.allocation.reason,
                "warning": request.warning,
                "next_attempt_at": request.allocation.next_attempt_at,
                "released": request.released,
            }
            for request in run.queue_entries()
        }
        result["attempts"] = sum(r["attempts"] for r in result["requests"].values())
    return result


def queue(account: str | None) -> dict[str, Any]:
    positions: dict[str, int] = {}
    rows = []
    for run in active_queue(runs()):
        if account and account != run.account:
            continue
        positions[run.account] = positions.get(run.account, 0) + 1
        rows.append(
            {
                "id": run.spec.id,
                "account": run.account,
                "phase": run.phase,
                "position": positions[run.account],
                **queue_info(run),
            }
        )
    return {"ok": True, "jobs": rows}


def snapshot(alias: str) -> dict[str, Any]:
    errors: dict[str, str] = {}
    row: dict[str, Any] = {
        "account": alias,
        "sampled_at": timestamp(),
        "usage": None,
        "budget_minutes": None,
        "instances": None,
        "errors": errors,
    }
    try:
        api = Colab(alias)
    except Exception as exc:
        errors["auth"] = problem(exc).code
        return row
    try:
        usage = api.usage()
        row["usage"] = usage.model_dump()
        row["budget_minutes"] = usage.minutes()
        if usage.eligible_gpus is None:
            errors["eligibility"] = "not_reported"
    except Exception as exc:
        errors["usage"] = problem(exc).code
    try:
        row["instances"] = [
            {"endpoint": vm.endpoint, "hardware": vm.hardware} for vm in api.instances().values()
        ]
    except Exception as exc:
        errors["instances"] = problem(exc).code
    finally:
        api.session.close()
    return row


def snapshots(selected: list[str]) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=6) as workers:
        return list(workers.map(snapshot, selected))


def availability(
    spec: Experiment, account: dict[str, Any], previous_rate: float | None = None
) -> tuple[str, Usage | None]:
    """Apply the same live checks to route previews and checkpoint recovery."""
    errors = account["errors"]
    if not account.get("usage"):
        return errors.get("auth") or errors.get("usage", "usage_unknown"), None
    usage = Usage.model_validate(account["usage"])
    reason = spec.availability(usage, previous_rate)
    if reason == "ready":
        if account["instances"] is None:
            reason = errors.get("instances", "instances_unknown")
        elif account["instances"]:
            reason = "busy"
    return reason, usage


def overview(args: Any) -> dict[str, Any]:
    selected = [args.account] if args.account else aliases()
    rows = snapshots(selected)
    records = runs()
    entries = [entry for entry in active_queue(records) if entry.account in selected]
    active_ids = {entry.spec.id for entry in entries}
    active = [
        run
        for run in records
        if run.spec.id in active_ids
        or (run.phase not in TERMINAL and run.account in selected and not run.race_accounts)
    ]
    owners = reservations(records)
    for row in rows:
        row["reserved_by"] = owners.get(row["account"])
        owned = {
            run.endpoint: run.spec.id
            for run in entries
            if run.account == row["account"] and not run.released
        }
        for vm in row["instances"] or []:
            vm["managed_run"] = owned.get(vm["endpoint"])
    result: dict[str, Any] = {
        "ok": all(not row["errors"] for row in rows),
        "accounts": rows,
        "jobs": [
            {
                "id": run.spec.id,
                "account": run.account,
                "phase": run.phase,
                "progress": run.progress,
                "error": run.error,
                "warning": run.warning,
                "notification_mode": agent.notification_mode(run),
                "updated_at": run.updated_at,
                "save_in_minutes": run.save_in_minutes,
                "queue": queue_info(run),
            }
            for run in active
        ],
    }
    if args.with_lab:
        lab = gpuops.fleet()
        result["lab"] = lab
        result["ok"] = result["ok"] and all(item["ok"] for item in lab.values())
    return result
