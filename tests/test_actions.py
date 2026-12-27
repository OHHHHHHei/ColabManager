"""Handling an observation changes who needs to act, never what happened."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import cli, engine, gpuops, handoff, observer
from colabmanager.colab import Usage
from colabmanager.jobs import Contender, Run
from colabmanager.local import Problem

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu.json"


def command(*args: str) -> dict:
    parsed = cli.parser().parse_args([*args, "--json"])
    return parsed.handler(parsed)


def test_receipt_preserves_evidence_and_escalation() -> None:
    run = Run.prepare(EXAMPLE, "one")
    run.phase = "allocation_unknown"
    run.save()
    event = command("inbox")["jobs"][0]["event_id"]
    assert command("acknowledge", event)["first_receipt"]
    assert not command("acknowledge", event)["first_receipt"]
    assert command("inbox")["jobs"][0]["event_state"] == "acknowledged"
    command("complete", event, "--summary", "Confirm ownership", "--needs-user")
    row = command("inbox")["jobs"][0]
    assert row["actor"] == "user" and row["needs_user"] and row["next_action"] == "review"
    command("complete", event, "--summary", "Inspected on controller")
    assert not command("inbox")["jobs"]
    row = command("inbox", "--include-completed")["jobs"][0]
    assert row["cleanup"] == "unknown" and row["missing_request_ids"] == ["one"]
    assert not Run.load(run.spec.id).released
    assert (
        command("events", run.spec.id)["decisions"][event]["summary"] == "Inspected on controller"
    )


@pytest.mark.parametrize("complete", [False, True])
def test_old_incident_does_not_starve_lab_wait(
    monkeypatch: pytest.MonkeyPatch, complete: bool
) -> None:
    run = Run.prepare(EXAMPLE, "one", "old")
    run.phase = "failed"
    run.save()
    lab = Run.prepare(EXAMPLE, "two", "lab")
    lab.phase = "lab_submitted"
    lab.save()
    query = Mock(return_value={"lab": {"status": "succeeded", "observation_error": None}})
    monkeypatch.setattr(gpuops, "observe_jobs", query)
    first = observer.wait(["old", "lab"], until="action", timeout=5)
    assert first["pending_run_ids"] == ["lab"]
    query.assert_not_called()
    event = first["jobs"][0]["event_id"]
    command("acknowledge", event)
    if complete:
        command("complete", event, "--summary", "Failure reviewed")
    final = observer.wait(["old", "lab"], until="action", timeout=5)
    query.assert_called_once()
    assert final["all_terminal"] and final["error"] == "job_unsuccessful"
    assert [row["status"] for row in final["jobs"]] == ["failed", "succeeded"]


def test_manual_resume_same_account_and_fresh_incident(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Run.prepare(EXAMPLE, "one", "paused")
    run.pause_reason, run.checkpoint_version, run.exit_code = "requested", 1, 75
    run.usage = Usage(balance_cu=20, cu_per_hour=1, assignments=0)
    (run.artifacts / "checkpoint.json").write_text('{"step":3}')
    engine.released(run)
    event = observer.brief(run)["event_id"]
    command("acknowledge", event)
    candidate = handoff.Candidate(account="one", reason="busy")
    monkeypatch.setattr(handoff, "inspect", lambda *_: candidate)
    spawn = Mock()
    monkeypatch.setattr(engine, "spawn_monitor", spawn)
    with pytest.raises(Problem, match="ready account"):
        command("resume", "paused", "--same-account")
    spawn.assert_not_called()
    candidate.reason = "ready"
    assert command("plan", "paused")["recommended_account"] == "one"
    assert command("resume", "paused", "--same-account")["account"] == "one"
    spawn.assert_called_once_with("paused")
    resumed = Run.load("paused")
    assert resumed.previous[0].reason == "requested" and resumed.phase == "queued"
    assert (resumed.artifacts / "checkpoint.json").exists()
    resumed.phase = "failed"
    resumed.save()
    command("complete", event, "--summary", "Resumed")
    new = command("inbox")["jobs"][0]
    assert new["event_state"] == "open" and new["event_id"] != event
    with pytest.raises(Problem, match="current job"):
        command("acknowledge", "paused:obsolete")
    with pytest.raises(Problem, match="Describe"):
        command("complete", new["event_id"], "--summary", "   ")


def test_login_receipt_only_applies_to_affected_accounts() -> None:
    run = Run.prepare(EXAMPLE, "one", race=["two", "three"])
    run.endpoint, run.phase = "winner", "running"
    run.save()
    first = Contender.read(run, "two")
    first.phase, first.error = "releasing", "reauth_required"
    first.save()
    second = Contender.read(run, "three")
    second.phase = "releasing"
    second.save()
    event = command("inbox")["jobs"][0]["event_id"]
    command("complete", event, "--summary", "Account two restored")
    first.phase, first.error = "cancelled", None
    first.save()
    second.error = "reauth_required"
    second.save()
    row = command("inbox")["jobs"][0]
    assert row["reauth_accounts"] == ["three"]
    assert row["event_id"] != event and row["event_state"] == "open"
    assert observer.wait([run.spec.id], until="action", timeout=0)["ok"]


def test_lab_outage_receipt_is_independent_of_cached_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Run.prepare(EXAMPLE, "one", "lab")
    run.phase = "lab_submitted"
    run.save()
    running = {"status": "running", "observation_error": None}
    outage = {"status": None, "observation_error": "gpuops_unavailable"}
    query = Mock(side_effect=[{"lab": running}, {"lab": outage.copy()}, {"lab": outage.copy()}])
    monkeypatch.setattr(gpuops, "observe_jobs", query)
    row = observer.wait(["lab"], until="action", timeout=3)["jobs"][0]
    assert row["status"] == "running" and row["next_action"] == "inspect_lab"
    assert command("acknowledge", row["event_id"])["first_receipt"]
