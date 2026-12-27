"""The same saved evidence must lead to the same action for every reader."""

import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import engine, gpuops, guard, observer
from colabmanager.colab import Usage
from colabmanager.jobs import Contender, Run
from colabmanager.remote import STOP

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
OLD = "2025-01-01T00:00:00+00:00"


def test_old_gpu_backoff_uses_lock_not_age() -> None:
    run = Run.prepare(EXAMPLES / "cpu.json", "one", gpu="A100")
    run.phase = "waiting_gpu"
    run.allocation.reason = "capacity_unavailable"
    run.allocation.next_attempt_at = time.time() + 900
    assert observer.brief(run)["next_action"] == "wait"
    run.updated_at = OLD
    assert observer.brief(run)["next_action"] == "watch"
    assert not (run.folder / "monitor.lock").exists()
    with engine.locked_run(run.spec.id):
        row = observer.brief(run)
        assert row["reason"] == "capacity_unavailable"
        assert row["next_attempt_at"] == run.allocation.next_attempt_at
        assert observer.inbox([run], with_lab=False) == []
    assert observer.brief(run)["reason"] == "monitor_missing"


def test_user_pause_with_lab_stays_paused_even_at_budget_threshold() -> None:
    run = Run.prepare(EXAMPLES / "lab.json", "one")
    run.phase = "running"
    run.save_in_minutes = 0
    (run.folder / STOP).touch()
    guard.check(run, Mock())
    run.checkpoint_version, run.exit_code = 1, 75
    (run.artifacts / "checkpoint.json").write_text('{"step": 10}')
    engine.released(run)
    assert run.pause_reason == "requested" and run.phase == "paused"
    assert observer.inbox([run], with_lab=False) == []


def test_budget_recommendation_requires_usable_local_checkpoint_and_destination() -> None:
    run = Run.prepare(EXAMPLES / "lab.json", "one", alternates=["two"])
    run.usage = Usage(balance_cu=0, cu_per_hour=2, assignments=1)
    run.pause_reason, run.checkpoint_version = "budget", 1
    engine.released(run, lost=True)
    assert observer.brief(run)["reason"] == "checkpoint_missing"
    (run.artifacts / "checkpoint.json").write_text('{"step": 10}')
    assert observer.brief(run)["next_action"] == "plan"
    run.spec.lab = None
    assert observer.brief(run)["next_action"] == "inspect_checkpoint"


def test_race_result_keeps_unresolved_account_visible() -> None:
    run = Run.prepare(EXAMPLES / "cpu.json", "one", race=["two"])
    run.endpoint, run.exit_code = "winner", 0
    engine.released(run)
    loser = Contender.read(run, "two")
    loser.phase = "allocation_unknown"
    loser.save()
    (row,) = observer.inbox([run], with_lab=False)
    assert row["status"] == "succeeded" and row["cleanup"] == "unknown"
    assert row["next_action"] == "inspect_allocation"
    assert row["uncertain_accounts"] == row["missing_request_ids"] == ["two"]
    loser.phase, loser.endpoint = "releasing", "late"
    loser.save()
    run.updated_at = OLD
    assert observer.brief(run)["next_action"] == "watch"
    with engine.locked_run(run.spec.id):
        row = observer.brief(run)
        assert row["cleanup"] == "pending" and not row["terminal"]
        assert row["next_action"] == "wait"
    loser.failure = "cancelled"
    engine.released(loser)
    assert observer.brief(run)["cleanup"] == "released"
    assert observer.inbox([run], with_lab=False) == []


def test_reauth_breaks_action_wait_without_claiming_other_jobs_finished() -> None:
    training = Run.prepare(EXAMPLES / "cpu.json", "one", "training")
    blocked = Run.prepare(EXAMPLES / "cpu.json", "two", "blocked")
    blocked.phase, blocked.error = "blocked", "reauth_required"
    blocked.save()
    ids = [training.spec.id, blocked.spec.id, training.spec.id]
    result = observer.wait(ids, until="action", timeout=0)
    assert result["error"] == "job_unsuccessful" and result["pending_run_ids"] == ["training"]
    active, auth = result["jobs"]
    assert active["actor"] == "monitor" and not active["needs_user"]
    assert auth["account"] == "two" and auth["next_action"] == "reauth"
    assert auth["actor"] == "user" and auth["needs_user"]
    assert observer.wait(ids, until="terminal", timeout=0)["error"] == "wait_timeout"


def test_race_names_expired_logins_when_no_other_candidate_can_win() -> None:
    run = Run.prepare(EXAMPLES / "cpu.json", "one", race=["two", "three"])
    run.phase = "allocating"
    for alias in ("one", "two"):
        entry = Contender.read(run, alias)
        entry.phase, entry.error = "blocked", "reauth_required"
        entry.save()
    assert observer.inbox([run], with_lab=False) == []
    last = Contender.read(run, "three")
    last.phase, last.error = "blocked", "reserve_reached"
    last.save()
    run.phase, run.error = "blocked", "no_available_account"
    (row,) = observer.inbox([run], with_lab=False)
    assert row["account"] is None and row["reauth_accounts"] == ["one", "two"]
    assert row["needs_user"] and row["next_action"] == "reauth"


def lab_job() -> Run:
    run = Run.prepare(EXAMPLES / "lab.json", "lab", "local-id")
    run.phase, run.lab_run_id = "lab_submitted", "local-id.lab1"
    run.released = True
    run.save()
    return run


def test_lab_acceptance_is_pending_and_observation_failure_preserves_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab = lab_job()
    observe = Mock(
        side_effect=[
            {"local-id": {"status": "running", "observation_error": None}},
            {"local-id": {"status": None, "observation_error": "gpuops_unavailable"}},
        ]
    )
    monkeypatch.setattr(gpuops, "observe_jobs", observe)
    assert observer.inbox([lab], with_lab=False) == []
    assert observer.wait(["local-id"], until="action", timeout=0)["pending_run_ids"] == ["local-id"]
    observe.assert_not_called()
    result = observer.wait(["local-id"], until="action", timeout=10)
    assert not result["all_terminal"] and result["error"] == "observation_error"
    (row,) = result["jobs"]
    assert row["status"] == "running" and row["lab_run_id"] == "local-id.lab1"
    assert row["next_action"] == "inspect_lab" and row["observation_error"] == "gpuops_unavailable"
    assert Run.load("local-id") == lab


def test_mixed_wait_refreshes_colab_after_gpuops_and_keeps_local_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local = Run.prepare(EXAMPLES / "cpu.json", "one", "local")
    lab = lab_job()

    def finish(records: list[Run], timeout: float) -> dict:
        assert records == [lab] and 0 < timeout <= 5
        local.exit_code = 0
        engine.released(local)
        return {"local-id": {"status": "succeeded", "exit_code": 0}}

    monkeypatch.setattr(gpuops, "observe_jobs", finish)
    result = observer.wait(["local", "local-id"], until="action", timeout=30)
    assert result["ok"] and result["all_terminal"]
    assert [row["id"] for row in result["jobs"]] == ["local", "local-id"]
    assert all(row["status"] == "succeeded" for row in result["jobs"])
