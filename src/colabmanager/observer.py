"""Read-only decisions shared by job, inbox and wait."""

import fcntl
import time
from datetime import datetime
from typing import Any

from . import actions, agent, followup, gpuops, recovery
from .jobs import TERMINAL, WAITING, Run

LAB_TERMINAL = {"succeeded", "failed", "cancelled"}
STARTUP_GRACE = 10  # A freshly submitted run can precede its detached monitor.
POLL_SECONDS = 2


def monitor_missing(run: Run) -> bool:
    """A quiet queue can hold a monitor lock through a long GPU backoff."""
    if time.time() - datetime.fromisoformat(run.updated_at).timestamp() < STARTUP_GRACE:
        return False
    try:
        with (run.folder / "monitor.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except FileNotFoundError:
        pass
    return True


def _decision(run: Run, row: dict[str, Any]) -> tuple[str, str, str | None]:
    """Return the next action, its owner and the reason for it."""
    if row["cleanup"] == "unknown":
        return "inspect_allocation", "agent", "allocation_unknown"
    if "reauth_accounts" in row:
        return "reauth", "user", "reauth_required"
    if run.error == "keyring_unavailable":
        return "unlock_keyring", "user", run.error
    if (run.phase not in TERMINAL or row["cleanup"] == "pending") and monitor_missing(run):
        return "watch", "agent", "monitor_missing"
    if row.get("observation_error"):
        return "inspect_lab", "agent", row["observation_error"]
    if run.phase == "lab_submitted" and row["status"] == "failed":
        return "inspect_failure", "agent", row.get("failure_reason") or "failed"
    if run.phase == "releasing" and (run.warning == "release_pending" or run.error):
        return "inspect_release", "agent", run.error or "release_pending"
    if row["terminal"] and run.phase not in {"succeeded", "cancelled", "lab_submitted"}:
        decision = recovery.advice(run)
        action = decision["next_action"]
        return action, "none" if action == "none" else "agent", decision["reason"]
    if row["terminal"]:
        return "none", "none", None
    if run.phase == "lab_submitted":
        return "wait", "gpuops", row["status"]
    if run.warning and run.error:
        return "inspect_failure", "agent", run.error
    return "wait", "monitor", run.allocation.reason or run.pause_reason or run.phase


def brief(run: Run, lab: dict[str, Any] | None = None) -> dict[str, Any]:
    """Report the trainer outcome separately from work remaining on other accounts."""
    entries = list(run.queue_entries())
    unknown = [e for e in entries if e.phase == "allocation_unknown"]
    draining = [
        e.account
        for e in entries
        if e.phase == "releasing" or (run.endpoint and e is not run and e.phase not in TERMINAL)
    ]
    cleanup = "released" if run.released else "active" if run.endpoint else "none"
    if unknown:
        cleanup = "unknown"
    elif draining:
        cleanup = "pending"
    row: dict[str, Any] = {
        "id": run.spec.id,
        "project": run.spec.project,
        "account": run.account if run.endpoint or not run.race_accounts else None,
        "status": run.phase,
        "cleanup": cleanup,
        "checkpoint_ready": run.checkpoint_ready,
        "notification_mode": agent.notification_mode(run),
        "updated_at": run.updated_at,
    }
    if handoff := followup.summary(run):
        row["followup"] = handoff
    if unknown:
        row["uncertain_accounts"] = [e.account for e in unknown]
        row["missing_request_ids"] = [e.account for e in unknown if not e.allocation.request_id]
    if draining:
        row["releasing_accounts"] = draining
    # A blocked contender needs no login while other contenders can still win.
    reauth = [
        e.account
        for e in entries
        if e.error == "reauth_required"
        and (e is run or run.phase == "blocked" or e.phase == "releasing")
    ]
    if reauth:
        row["reauth_accounts"] = reauth
    if run.spec.batch_id:
        row["batch_id"] = run.spec.batch_id
    if run.checkpoint_at:
        row.update(checkpoint_at=run.checkpoint_at, checkpoint_progress=run.checkpoint_progress)
    if run.checkpoint_sync:
        row["checkpoint_sync"] = run.checkpoint_sync.model_dump()
    if run.spec.checkpoint:
        row["effective_save_minutes"] = run.budget_spec.save_minutes
    if run.previous:
        row["source_checkpoint_progress"] = run.previous[-1].checkpoint_progress
        row["first_progress"] = run.first_progress
        if run.first_progress and run.first_progress.get("phase") == "restore":
            row["restored_step"] = run.first_progress["current"]
    if run.progress:
        row["colab_progress" if run.phase == "lab_submitted" else "progress"] = run.progress
    retries = [e.allocation.next_attempt_at for e in entries if e.phase in WAITING]
    if any(retries):
        row["next_attempt_at"] = min(t for t in retries if t is not None)
    terminal = run.phase in TERMINAL
    if run.phase == "lab_submitted":
        lab = lab or {}
        row["lab_run_id"] = run.lab_run_id
        row["server_id"] = run.spec.lab.host if run.spec.lab else None
        row["status"] = lab.get("status") or run.phase
        for key in ("exit_code", "observation_error", "failure_reason"):
            if lab.get(key) is not None:
                row[key] = lab[key]
        terminal = row["status"] in LAB_TERMINAL and not row.get("observation_error")
    elif run.exit_code is not None:
        row["exit_code"] = run.exit_code
    row["terminal"] = terminal and not draining
    row["next_action"], row["actor"], row["reason"] = _decision(run, row)
    row["needs_user"] = row["actor"] == "user"
    actions.annotate(run, row)
    return row


def snapshots(records: list[Run], *, with_lab: bool) -> list[dict[str, Any]]:
    lab = [r for r in records if r.phase == "lab_submitted"]
    remote = gpuops.observe_jobs(lab, 5) if with_lab and lab else {}
    for snapshot in remote.values():
        if not snapshot["status"] and not snapshot["observation_error"]:
            snapshot["observation_error"] = "gpuops_unavailable"
    return [brief(r, remote.get(r.spec.id)) for r in records]


def inbox(
    records: list[Run], *, with_lab: bool, include_completed: bool = False
) -> list[dict[str, Any]]:
    rows = snapshots(records, with_lab=with_lab)
    return [
        row
        for row in rows
        if row["actor"] in {"agent", "user"}
        and (include_completed or row["event_state"] != "completed")
    ]


def wait(ids: list[str], *, until: str, timeout: int | None) -> dict[str, Any]:
    """Observe the original IDs. Only the monitor can advance a Colab run."""
    deadline = time.monotonic() + timeout if timeout is not None else float("inf")
    snapshots: dict[str, dict[str, Any]] = {}
    names = list(dict.fromkeys(ids))
    error: str | None
    while True:
        records = [Run.load(name) for name in names]
        rows = [brief(r, snapshots.get(r.spec.id)) for r in records]
        pending = [row["id"] for row in rows if not row["terminal"]]
        action = any(
            row["actor"] in {"agent", "user"} and row["event_state"] in {"open", "needs_user"}
            for row in rows
        )
        remaining = deadline - time.monotonic()
        if any(row.get("observation_error") for row in rows):
            error = "observation_error"
            break
        if not pending or (until == "action" and action):
            failed = any(
                row["terminal"] and row["status"] not in {"succeeded", "paused"} for row in rows
            )
            error = "job_unsuccessful" if failed else None
            break
        if remaining <= 0:
            error = "wait_timeout"
            break

        lab = [
            r
            for r in records
            if r.phase == "lab_submitted"
            and snapshots.get(r.spec.id, {}).get("status") not in LAB_TERMINAL
        ]
        if not lab:
            time.sleep(min(POLL_SECONDS, remaining))
            continue
        # GPUOps blocks for the group. Recheck local work sooner in mixed groups.
        window = 5 if len(lab) < len(pending) else 30
        for name, update in gpuops.observe_jobs(lab, min(window, remaining)).items():
            if not update["status"] and name in snapshots:
                update["status"] = snapshots[name]["status"]
            snapshots[name] = update

    return {
        "ok": error is None,
        "error": error,
        "all_terminal": not pending,
        "pending_run_ids": pending,
        "jobs": rows,
    }
