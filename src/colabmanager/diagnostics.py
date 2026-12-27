"""Read local evidence first. Live checks never allocate, release or retry work."""

from typing import Any

from . import gpuops, observer, recovery, status
from .accounts import aliases
from .jobs import Run, SessionSummary
from .local import Problem
from .scheduler import UNCERTAIN


def events(run: Run) -> list[dict[str, Any]]:
    """Each session retains its first visit to a stage and latest checkpoint."""
    result = []
    sessions: list[SessionSummary | Run] = [*run.previous, run]
    for index, session in enumerate(sessions, start=1):
        base = {"session": index, "account": session.account}
        times = dict(session.milestones)
        if session.checkpoint_at:
            times["checkpoint"] = session.checkpoint_at
        for event, at in sorted(times.items(), key=lambda item: item[1]):
            entry = {**base, "event": event, "at": at}
            if event == "checkpoint":
                entry["progress"] = session.checkpoint_progress
                if session.checkpoint_sync:
                    entry["checkpoint_sync"] = session.checkpoint_sync.model_dump()
            result.append(entry)
    return result


def diagnosis(run: Run, row: dict[str, Any]) -> dict[str, Any]:
    """Keep the observer's precedence for access, monitor and cleanup issues."""
    advice = recovery.advice(run)
    category = advice["category"]
    if row["next_action"] == "review":
        category = "decision"
    elif row["needs_user"]:
        category = "access"
    elif row["next_action"] == "watch":
        category = "monitor"
    elif row["cleanup"] in {"pending", "unknown"}:
        category = "cleanup"
    elif row.get("observation_error"):
        category = "observation"
    elif run.error in UNCERTAIN or run.error == "http_429":
        category = "network"
    elif row["status"] == "failed":
        category = (
            "artifacts" if run.error in {"output_missing", "checkpoint_missing"} else "trainer"
        )
    elif run.phase == "lab_submitted":
        category = "lab"
    return {
        **row,
        "category": category,
        "can_recover": row["next_action"] == "recover",
        "recovery_attempts": run.recovery_attempts,
        "max_attempts": advice["max_attempts"],
    }


def _lab_health() -> list[dict[str, Any]]:
    try:
        report = gpuops.invoke("doctor", "--timeout", "5")
    except Problem as exc:
        return [{"error": exc.code}]
    if not report.get("servers"):
        return [{"error": report.get("error_code") or "no_servers"}]
    return [
        {
            "server_id": item["server"]["id"],
            "online": item["online"],
            "telemetry_ok": (item.get("data") or {}).get("telemetry_ok"),
            "error": item.get("error_code") or (item.get("data") or {}).get("error_code"),
        }
        for item in report["servers"]
    ]


def _live_recovery(run: Run, job: dict[str, Any], snapshot: dict[str, Any]) -> None:
    """A live preflight may rule out a locally recoverable checkpoint."""
    assert run.usage
    reason, _ = status.availability(run.budget_spec, snapshot, run.usage.cu_per_hour)
    if reason == "ready":
        return
    job.update(can_recover=False, reason=reason, next_action="inspect_queue", category="allocation")
    if reason in {"reauth_required", "keyring_unavailable"}:
        job.update(category="access", needs_user=True, actor="user")
        if reason == "reauth_required":
            job.update(next_action="reauth", reauth_accounts=[run.account])
        else:
            job.update(next_action="unlock_keyring")


def _account_health(item: dict[str, Any], entries: list[Run]) -> dict[str, Any]:
    instances = item["instances"]
    missing = None
    if instances is not None:
        observed = {vm["endpoint"] for vm in instances}
        missing = [
            e.spec.id
            for e in entries
            if e.account == item["account"]
            and e.endpoint
            and not e.released
            and e.endpoint not in observed
        ]
    return {
        "account": item["account"],
        "errors": item["errors"],
        "instances": len(instances) if instances is not None else None,
        "missing_run_ids": missing,
    }


def doctor(
    records: list[Run], *, live: bool, with_lab: bool, scoped: bool, account: str | None = None
) -> dict[str, Any]:
    result: dict[str, Any] = {"ok": True}
    snapshots = {}
    if live:
        entries = [entry for run in records for entry in run.queue_entries()]
        names = sorted({entry.account for entry in entries}) if scoped else aliases()
        snapshots = {s["account"]: s for s in status.snapshots([account] if account else names)}
        result["accounts"] = [_account_health(item, entries) for item in snapshots.values()]
    if with_lab:
        result["lab"] = _lab_health()

    jobs = []
    rows = observer.snapshots(records, with_lab=with_lab)
    for run, row in zip(records, rows, strict=True):
        if not scoped and row["actor"] == "none":
            continue
        job = diagnosis(run, row)
        if job["can_recover"] and run.account in snapshots:
            _live_recovery(run, job, snapshots[run.account])
        jobs.append(job)
    result["jobs"] = jobs
    result["attention"] = [
        job["id"]
        for job in jobs
        if job["actor"] in {"user", "agent"} and job.get("event_state") != "completed"
    ]
    return result
