"""Plan a budget handoff without allocating a VM. The agent chooses a destination."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from pydantic import BaseModel

from .colab import Colab, Usage
from .jobs import TERMINAL, Experiment, Run, SessionSummary, reservations, reserve_account, runs
from .local import Problem, problem
from .remote import STOP


class Candidate(BaseModel):
    account: str
    reason: str
    balance_cu: float | None = None
    reserved_by: str | None = None


class Plan(BaseModel):
    candidates: list[Candidate]
    minimum_balance_cu: float
    recommended_account: str | None = None
    lab_host: str | None = None


def inspect(alias: str, spec: Experiment, rate: float) -> Candidate:
    try:
        api = Colab(alias)
        with closing(api.session):
            usage = api.usage()
    except Exception as exc:
        return Candidate(account=alias, reason=problem(exc).code)
    return Candidate(
        account=alias,
        reason=spec.availability(usage, rate),
        balance_cu=usage.balance_cu,
    )


def check_source(run: Run) -> Usage:
    """Check local prerequisites without contacting any destination."""
    depleted = run.usage is not None and run.usage.balance_cu <= 0
    lost_on_budget = (
        run.phase == "lost"
        and run.exit_code in (None, 75)
        and run.pause_reason == "budget"
        and depleted
    )
    manual = run.phase == "paused" and run.pause_reason == "requested"
    if (
        not run.released
        or (run.phase != "paused" and not lost_on_budget)
        or not (manual or run.alternates)
    ):
        raise Problem("not_ready", "Expected a released pause with an authorized destination.")
    if run.race_accounts and any(
        entry.phase == "allocation_unknown" or entry.phase not in TERMINAL
        for entry in run.queue_entries()
    ):
        raise Problem("cleanup_incomplete", "Inspect pending allocations before resuming.")
    if not run.checkpoint_ready:
        raise Problem("checkpoint_missing", "No downloaded checkpoint to resume.")
    if not run.usage or run.pause_reason not in {"budget", "requested"}:
        raise Problem("not_transferable", "Check the pause reason and source account budget.")

    if depleted and not manual and not (run.spec.lab and run.pause_reason == "budget"):
        raise Problem(
            "not_transferable", "A depleted source requires a configured budget handoff to a lab."
        )
    return run.usage


def plan(run: Run) -> Plan:
    """Recheck a manual pause locally. A depleted budget pause may only move to the lab."""
    source = check_source(run)
    rate = source.cu_per_hour
    spec = run.budget_spec
    minimum = spec.minimum_balance(rate)
    if source.balance_cu <= 0 and run.pause_reason == "budget" and run.spec.lab:
        return Plan(candidates=[], minimum_balance_cu=minimum, lab_host=run.spec.lab.host)

    itinerary = [session.account for session in run.previous] + [run.account]
    remaining = [name for name in run.alternates if name not in itinerary and source.balance_cu > 0]
    if run.pause_reason == "requested":
        remaining.insert(0, run.account)
    owners = reservations(runs())

    def candidate(alias: str) -> Candidate:
        if alias in owners:
            return Candidate(account=alias, reason="busy", reserved_by=owners[alias])
        return inspect(alias, spec, rate)

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(candidate, remaining))

    result = Plan(candidates=rows, minimum_balance_cu=minimum)
    ready = [row for row in rows if row.reason == "ready"]
    if ready:
        result.recommended_account = max(ready, key=lambda row: row.balance_cu or 0).account
    elif (
        run.spec.lab
        and run.pause_reason == "budget"
        # A pause on the same account does not consume a budget destination.
        and all(
            session.reason == "budget" or session.account == following
            for session, following in zip(run.previous, itinerary[1:], strict=True)
        )
        and all(row.reason == "low_budget" for row in rows)
    ):
        result.lab_host = run.spec.lab.host
    return result


def prepare(run: Run, account: str | None) -> Run:
    """Called with the monitor lock. Retain the original inputs, ID and checkpoint."""
    options = plan(run)
    if account is None:
        if not options.lab_host:
            raise Problem("lab_unavailable", "Check the current plan before using the lab.")
        run.phase = "lab_pending"
        run.error = None
        run.notification = None
        run.save()
        return run
    if not any(row.account == account and row.reason == "ready" for row in options.candidates):
        raise Problem("account_unavailable", "Choose a ready account from the current plan.")

    with reserve_account(account):
        return _resume_colab(run, account)


def _resume_colab(run: Run, account: str, *, recovery: bool = False) -> Run:
    """Start a new session under the caller's run and account locks."""
    reason = "instance_lost" if recovery else run.pause_reason
    assert run.usage and reason
    session = SessionSummary(
        account=run.account,
        hardware=run.allocation.target or run.spec.hardware,
        milestones=run.milestones,
        measurements=run.measurements,
        waited_seconds=run.waited_seconds,
        ended_at=run.updated_at,
        usage=run.usage,
        progress=run.progress,
        checkpoint_at=run.checkpoint_at,
        checkpoint_sync=run.checkpoint_sync,
        checkpoint_progress=run.checkpoint_progress,
        first_progress=run.first_progress,
        reason=reason,
        notification=run.notification,
    )
    tail = run.folder / "tail.log"
    if tail.exists():
        number = 1 + sum(s.account == run.account for s in run.previous)
        suffix = f"-{number}" if number > 1 else ""
        tail.replace(run.folder / f"session-{run.account}{suffix}.log")
    (run.folder / STOP).unlink(missing_ok=True)
    resumed = Run(
        spec=run.spec,
        account=account,
        alternates=run.alternates,
        previous=[*run.previous, session],
        created_at=run.created_at,
        recovery_attempts=run.recovery_attempts + int(recovery),
    )
    resumed.save()
    return resumed
