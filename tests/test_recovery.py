"""Local evidence, refusal cases and a real CPU checkpoint replay."""

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import diagnostics, engine, handoff, observer, recovery, remote, status
from colabmanager.colab import Usage
from colabmanager.jobs import Contender, Lab, Run
from colabmanager.local import Problem

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu.json"


def receipt(*steps: int, version: int) -> dict:
    log = []
    for step in steps:
        sample = dict(
            phase="training", current=step, total=16, elapsed_seconds=step, timestamp=step
        )
        log.append("GPUOPS_PROGRESS " + json.dumps(sample))
    return dict(
        log="\n".join(log), checkpoint_version=version, exit_code=None, stop_requested=False
    )


@pytest.fixture
def lost(monkeypatch: pytest.MonkeyPatch) -> Run:
    monkeypatch.setattr(
        status,
        "snapshot",
        lambda account: {
            "account": account,
            "usage": Usage(balance_cu=20, cu_per_hour=0, assignments=0).model_dump(),
            "instances": [],
            "errors": {},
        },
    )
    run = Run.prepare(EXAMPLE, "alpha", alternates=["beta"])
    run.endpoint, run.phase = "old", "running"
    run.usage = Usage(currentBalance=20, consumptionRateHourly=4, assignmentsCount=1)
    vm = Mock()
    vm.download.side_effect = lambda name, path: path.write_text('{"step":15}')
    engine.collect(run, vm, receipt(14, 15, version=1))
    engine.collect(run, vm, receipt(16, version=1))
    vm.download.assert_called_once()
    engine.released(run, lost=True)
    return Run.load(run.spec.id)


def test_one_recovery_uploads_the_saved_checkpoint_and_runs_cpu_trainer(
    lost: Run, tmp_path: Path
) -> None:
    assert recovery.advice(lost)["can_recover"]
    assert Run.load(lost.spec.id) == lost
    with engine.locked_run(lost.spec.id) as current:
        run = recovery.prepare(current)
    assert run.account == lost.account and run.spec == lost.spec and run.alternates == ["beta"]
    assert run.recovery_attempts == 1 and run.checkpoint_at is None and run.first_progress is None
    (old,) = run.previous
    assert old.hardware == "CPU" and old.reason == "instance_lost"
    assert old.milestones == lost.milestones and "lost" not in run.milestones
    assert old.first_progress and old.first_progress["current"] == 14
    assert (
        old.checkpoint_at and old.checkpoint_progress and old.checkpoint_progress["current"] == 15
    )
    assert old.progress and old.progress["current"] == 16

    work = tmp_path / "new-vm"
    work.mkdir()
    api, vm = Mock(), Mock()
    api.usage.return_value = Usage(currentBalance=18, consumptionRateHourly=0, assignmentsCount=0)
    api.allocate.return_value = vm
    vm.hardware, vm.endpoint = "CPU", "new"
    vm.upload.side_effect = lambda source, name: shutil.copyfile(source, work / name)
    vm.download.side_effect = lambda name, path: shutil.copyfile(work / name, path)
    vm.execute.side_effect = lambda code: exec(code.replace("'/content'", repr(str(work))), {})
    done = engine.start(run, api)
    assert done is not None
    done.result(timeout=10)
    record = json.loads((work / remote.RECEIPT).read_text())
    assert "Starting from step 15" in record["log"]
    engine.collect(run, vm, record)
    engine.released(run)
    assert run.phase == "succeeded" and run.progress and run.progress["current"] == 16
    assert observer.brief(run)["restored_step"] == 15
    assert json.loads((run.artifacts / "result.json").read_text()) == {"completed": 16}


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"phase": "failed", "error": None, "exit_code": 1}, "trainer_exit"),
        ({"exit_code": 0}, "trainer_exited"),
        ({"pause_reason": "requested"}, "requested"),
        ({"phase": "blocked", "error": "reauth_required"}, "reauth_required"),
        ({"phase": "blocked", "error": "allocation_refused"}, "allocation_refused"),
        ({"phase": "allocation_unknown"}, "allocation_unknown"),
        ({"usage": None}, "usage_unknown"),
        ({"recovery_attempts": 1}, "recovery_limit"),
    ],
)
def test_refused_recovery_never_starts_a_new_session(lost: Run, changes: dict, reason: str) -> None:
    run = lost.model_copy(update=changes)
    assert recovery.advice(run)["reason"] == reason
    with pytest.raises(Problem, match=reason):
        recovery.prepare(run)
    assert Run.load(lost.spec.id) == lost


def test_missing_file_and_failed_download_do_not_create_evidence(lost: Run) -> None:
    (lost.artifacts / "checkpoint.json").unlink()
    vm = Mock()
    vm.download.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        engine.collect(lost, vm, receipt(16, version=2))
    assert (
        lost.checkpoint_version == 1
        and lost.checkpoint_progress == Run.load(lost.spec.id).checkpoint_progress
    )
    assert recovery.advice(lost)["reason"] == "checkpoint_missing"


def test_unknown_race_loser_blocks_recovery() -> None:
    run = Run.prepare(EXAMPLE, "alpha", race=["beta"])
    run.endpoint = "winner"
    loser = Contender.read(run, "beta")
    loser.phase = "allocation_unknown"
    loser.save()
    engine.released(run, lost=True)
    assert recovery.advice(run)["next_action"] == "inspect_allocation"


def test_scheduler_rechecks_budget_after_local_approval(lost: Run) -> None:
    run = recovery.prepare(lost)
    api = Mock()
    api.usage.return_value = Usage(currentBalance=2, consumptionRateHourly=0, assignmentsCount=0)
    engine.start(run, api)
    api.allocate.assert_not_called()
    assert run.phase == "blocked" and run.error == "low_budget"


def test_reserved_account_keeps_attempt_and_checkpoint_intact(lost: Run) -> None:
    Run.prepare(EXAMPLE, lost.account, "other")
    assert not recovery.advice(lost)["can_recover"]
    with pytest.raises(Problem, match="other"):
        recovery.prepare(lost)
    assert Run.load(lost.spec.id) == lost and lost.checkpoint_ready


def test_failed_login_preserves_checkpoint_and_attempt(
    lost: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        status,
        "snapshot",
        lambda account: {
            "account": account,
            "usage": None,
            "instances": None,
            "errors": {"auth": "reauth_required"},
        },
    )
    report = diagnostics.doctor([lost], live=True, with_lab=False, scoped=True)
    (row,) = report["jobs"]
    assert row["next_action"] == "reauth" and row["needs_user"] and not row["can_recover"]
    with pytest.raises(Problem) as exc:
        recovery.prepare(lost)
    assert exc.value.code == "reauth_required"
    assert Run.load(lost.spec.id) == lost and lost.checkpoint_ready


def test_subsequent_budget_handoff_preserves_both_sessions(
    lost: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    lost.spec.lab = Lab(host="node", directory="/tmp/work")
    run = recovery.prepare(lost)
    (run.folder / "tail.log").write_text("second session")
    run.usage = Usage(currentBalance=1.5, consumptionRateHourly=4, assignmentsCount=1)
    run.exit_code, run.checkpoint_version, run.pause_reason = 75, 2, "budget"
    engine.released(run)
    candidate = handoff.Candidate(account="beta", reason="low_budget", balance_cu=0)
    monkeypatch.setattr(handoff, "inspect", Mock(return_value=candidate))
    assert handoff.plan(run).lab_host == "node"
    candidate.reason, candidate.balance_cu = "ready", 10
    resumed = handoff.prepare(run, "beta")
    assert resumed.recovery_attempts == 1 and resumed.account == "beta"
    assert [s.reason for s in resumed.previous] == ["instance_lost", "budget"]
    assert "GPUOPS_PROGRESS" in (resumed.folder / "session-alpha.log").read_text()
    assert (resumed.folder / "session-alpha-2.log").read_text() == "second session"
