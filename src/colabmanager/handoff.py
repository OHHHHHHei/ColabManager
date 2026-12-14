"""Plan a budget handoff without allocating a VM. The agent chooses a destination."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from pydantic import BaseModel

from .colab import Colab, Usage
from .jobs import Experiment, Run, SessionSummary, reservations, reserve_account, runs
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


def availability(spec: Experiment, usage: Usage, rate: float) -> str:
    """Allow time for saving at the previous session's observed hourly rate."""
    if usage.balance_cu <= spec.minimum_balance(rate):
        return "low_budget"
    if usage.assignments:
        return "busy"
    if spec.hardware != "CPU":
        if usage.eligible_gpus is None:
            return "eligibility_unknown"
        excluded = usage.ineligible_gpus or []
        if spec.hardware not in usage.eligible_gpus or spec.hardware in excluded:
            return "hardware_ineligible"
    return "ready"


def inspect(alias: str, spec: Experiment, rate: float) -> Candidate:
    try:
        api = Colab(alias)
        with closing(api.session):
            usage = api.usage()
    except Exception as exc:
        return Candidate(account=alias, reason=problem(exc).code)
    return Candidate(
        account=alias,
        reason=availability(spec, usage, rate),
        balance_cu=usage.balance_cu,
    )


def plan(run: Run) -> Plan:
    """A depleted source can only hand off a saved budget pause to the lab."""
    depleted = run.usage is not None and run.usage.balance_cu <= 0
    lost_on_budget = (
        run.phase == "lost"
        and run.exit_code in (None, 75)
        and run.pause_reason == "budget"
        and depleted
    )
    if not run.released or not run.alternates or (run.phase != "paused" and not lost_on_budget):
        raise Problem("not_ready", "Expected a released pause with configured alternates.")
    checkpoint = run.spec.checkpoint
    if (
        not checkpoint
        or run.checkpoint_version is None
        or not (run.artifacts / checkpoint).is_file()
    ):
        raise Problem("checkpoint_missing", "No downloaded checkpoint to resume.")
    if not run.usage or run.pause_reason not in {"budget", "requested"}:
        raise Problem("not_transferable", "Check the pause reason and source account budget.")

    rate = run.usage.cu_per_hour
    minimum = run.spec.minimum_balance(rate)
    if depleted:
        if run.spec.lab and run.pause_reason == "budget":
            return Plan(candidates=[], minimum_balance_cu=minimum, lab_host=run.spec.lab.host)
        raise Problem(
            "not_transferable", "A depleted source requires a configured budget handoff to a lab."
        )

    used = {session.account for session in run.previous}
    used.add(run.account)
    remaining = [name for name in run.alternates if name not in used]
    owners = reservations(runs())

    def candidate(alias: str) -> Candidate:
        if alias in owners:
            return Candidate(account=alias, reason="busy", reserved_by=owners[alias])
        return inspect(alias, run.spec, rate)

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(candidate, remaining))

    result = Plan(candidates=rows, minimum_balance_cu=minimum)
    ready = [row for row in rows if row.reason == "ready"]
    if ready:
        result.recommended_account = max(ready, key=lambda row: row.balance_cu or 0).account
    elif (
        run.spec.lab
        and run.pause_reason == "budget"
        and all(session.reason == "budget" for session in run.previous)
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


def _resume_colab(run: Run, account: str) -> Run:
    assert run.usage and run.pause_reason
    session = SessionSummary(
        account=run.account,
        ended_at=run.updated_at,
        usage=run.usage,
        progress=run.progress,
        reason=run.pause_reason,
        notification=run.notification,
    )
    tail = run.folder / "tail.log"
    if tail.exists():
        tail.replace(run.folder / f"session-{run.account}.log")
    (run.folder / STOP).unlink(missing_ok=True)
    resumed = Run(
        spec=run.spec,
        account=account,
        alternates=run.alternates,
        previous=[*run.previous, session],
        created_at=run.created_at,
    )
    resumed.save()
    return resumed
