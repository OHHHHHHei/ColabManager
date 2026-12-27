"""Diagnose locally and allow one explicit retry after an unexpected runtime loss."""

from typing import Any

from . import handoff, status
from .jobs import TERMINAL, Run, reservations, reserve_account, runs
from .local import Problem
from .remote import STOP
from .scheduler import UNCERTAIN

MAX_ATTEMPTS = 1


def _diagnose(run: Run) -> tuple[str, str, str]:
    """Return category, reason and a suggested next action. Never allocate here."""
    if run.phase == "allocation_unknown":
        return "allocation", "allocation_unknown", "inspect_allocation"
    if run.phase not in TERMINAL or run.phase == "lab_submitted":
        return "active", run.phase, "wait"
    if run.phase in {"succeeded", "cancelled"}:
        return "finished", run.phase, "none"
    if run.error in {"reauth_required", "keyring_unavailable"}:
        action = "reauth" if run.error == "reauth_required" else "unlock_keyring"
        return "access", run.error, action
    if run.phase == "timed_out":
        return "allocation", run.allocation.reason or run.error or run.phase, "inspect_queue"
    if run.phase == "blocked":
        return "allocation", run.error or run.phase, "inspect_failure"
    if run.phase == "failed" or run.failure:
        return "failure", run.failure or run.error or "trainer_exit", "inspect_failure"
    if run.pause_reason == "requested":
        return "pause", "requested", "none"
    if run.pause_reason == "budget":
        try:
            handoff.check_source(run)
        except Problem as exc:
            return "budget", exc.code, "inspect_checkpoint"
        return "budget", "budget", "plan"
    if run.phase == "paused" or run.pause_reason:
        return "pause", run.pause_reason or "paused", "inspect_checkpoint"
    if (run.folder / STOP).exists():
        return "pause", "requested", "none"

    # A known exit may mean only the final download was interrupted.
    if run.exit_code is not None:
        return "failure", "trainer_exited", "inspect_failure"
    if run.phase != "lost" or not run.released or run.error != "instance_lost":
        return "failure", run.error or run.phase, "inspect_failure"
    if run.warning and run.warning not in UNCERTAIN:
        return "failure", run.warning, "inspect_failure"
    for entry in run.queue_entries():
        if entry.phase == "allocation_unknown" or entry.phase not in TERMINAL:
            return "allocation", entry.phase, "inspect_allocation"
    if run.recovery_attempts >= MAX_ATTEMPTS:
        return "runtime", "recovery_limit", "inspect_failure"
    if not run.checkpoint_ready:
        return "checkpoint", "checkpoint_missing", "inspect_checkpoint"
    if not run.usage:
        return "budget", "usage_unknown", "inspect_failure"
    if run.usage.balance_cu <= run.budget_spec.minimum_balance(run.usage.cu_per_hour):
        return "budget", "low_budget", "inspect_failure"
    return "runtime", "instance_lost", "recover"


def advice(run: Run) -> dict[str, Any]:
    category, reason, action = _diagnose(run)
    owner = reservations(runs()).get(run.account) if action == "recover" else None
    if owner:
        category, reason, action = "allocation", "account_busy", "inspect_queue"
    return {
        "category": category,
        "reason": reason,
        "next_action": action,
        "can_recover": action == "recover",
        "recovery_attempts": run.recovery_attempts,
        "max_attempts": MAX_ATTEMPTS,
        "reserved_by": owner,
    }


def prepare(run: Run) -> Run:
    """Called under the monitor lock. The scheduler checks live usage before allocating."""
    decision = advice(run)
    if decision["reserved_by"]:
        raise Problem("account_busy", f"Account reserved by {decision['reserved_by']}.")
    if not decision["can_recover"]:
        raise Problem("recovery_not_allowed", f"Cannot recover this job: {decision['reason']}.")
    with reserve_account(run.account):
        assert run.usage
        reason, _ = status.availability(
            run.budget_spec, status.snapshot(run.account), run.usage.cu_per_hour
        )
        if reason != "ready":
            raise Problem(reason, f"Recovery on {run.account} deferred. The checkpoint is intact.")
        return handoff._resume_colab(run, run.account, recovery=True)
