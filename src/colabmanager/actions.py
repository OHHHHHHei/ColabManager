"""Local receipts for specific observations, independent of the monitor's run record."""

import fcntl
import json
from typing import Any

from .jobs import Run
from .local import Problem, timestamp, write_json


def receipts(run: Run) -> dict[str, dict[str, Any]]:
    path = run.folder / "actions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def annotate(run: Run, row: dict[str, Any]) -> None:
    """Keep an event stable across reads but distinct across sessions and causes."""
    if not row["terminal"] and row["actor"] not in {"agent", "user"}:
        return
    action = row["next_action"]
    # During a GPUOps outage wait may retain an older status than a new read.
    status = run.phase if action == "inspect_lab" else row["status"]
    parts = [run.spec.id, str(len(run.previous) + 1), status, action]
    if action == "watch":
        parts.append(run.updated_at)
    elif action == "inspect_allocation":
        parts.extend(sorted(row.get("uncertain_accounts", [])))
    elif action == "reauth":
        parts.extend(sorted(row["reauth_accounts"]))
    elif (run.phase != "lab_submitted" or action == "inspect_lab") and row["reason"]:
        parts.append(row["reason"])
    event_id = ":".join(parts)
    row["event_id"] = event_id
    receipt = receipts(run).get(event_id, {})
    row["event_state"] = receipt.get("state", "open")
    if receipt.get("summary"):
        row["summary"] = receipt["summary"]
    if row["event_state"] == "needs_user":
        row.update(actor="user", needs_user=True, next_action="review")


def update(
    run: Run, event_id: str, *, current: str | None, summary: str | None, needs_user: bool
) -> dict[str, Any]:
    """Record the first receipt once. A prior receipt can be completed after resume."""
    if summary is not None and not summary.strip():
        raise Problem("empty_summary", "Describe the result or pending decision.")
    with (run.folder / "actions.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        items = receipts(run)
        if event_id != current and event_id not in items:
            raise Problem("stale_event", "Read the current job before acting.")
        first = event_id not in items
        item = items.setdefault(event_id, {"state": "acknowledged", "acknowledged_at": timestamp()})
        if summary is not None:
            item.update(
                state="needs_user" if needs_user else "completed",
                summary=summary.strip(),
                completed_at=timestamp(),
            )
        if first or summary is not None:
            write_json(run.folder / "actions.json", items)
    return {"ok": True, "event_id": event_id, "first_receipt": first, **item}
