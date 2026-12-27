"""Watch real run records against scripted Colab receipts and a controllable clock."""

import json
import subprocess
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import agent, engine, guard, remote
from colabmanager.colab import Usage
from colabmanager.jobs import Run
from colabmanager.local import Problem

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def receipt(step: int = 1, code: int | None = None) -> dict:
    sample = {
        "phase": "fit",
        "current": step,
        "total": 100,
        "timestamp": time.time(),
        "elapsed_seconds": time.time(),
    }
    return {
        "log": "GPUOPS_PROGRESS " + json.dumps(sample),
        "checkpoint_version": 1,
        "exit_code": code,
        "stop_requested": False,
    }


@pytest.fixture
def run() -> Run:
    job = Run.prepare(EXAMPLES / "cpu.json", "one", thread="mock-thread")
    job.phase, job.endpoint = "running", "managed"
    job.spec.poll_seconds = 60
    job.save()
    return job


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    client.usage.return_value = Usage(balance_cu=20, cu_per_hour=4, assignments=1)
    live = {"managed": client.vm, "external": client.external}
    client.instances.side_effect = lambda: live
    client.release.side_effect = live.pop
    monkeypatch.setattr(engine, "Colab", lambda alias: client)
    monkeypatch.setattr(
        agent.subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0))
    )
    now = [1000.0]

    def advance(seconds: float) -> None:
        now[0] += seconds
        if now[0] > 4600:
            pytest.fail("Monitor exceeded 60 polling intervals")

    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", advance)
    return client


@pytest.mark.parametrize(
    ("case", "reason", "polls"),
    [
        ("stall", "stop_timeout", 36),
        ("ignores_stop", "stop_timeout", 6),
        ("missing_output", "output_missing", 3),
        ("missing_checkpoint", "checkpoint_missing", 3),
        ("missing_receipt", "stop_timeout", 36),
    ],
)
def test_unresponsive_or_incomplete_job_releases_and_notifies(
    run: Run, api: Mock, case: str, reason: str, polls: int
) -> None:
    if case in {"ignores_stop", "missing_checkpoint"}:
        api.usage.return_value.balance_cu = 1

    def download(name: str, path: Path) -> None:
        if name == remote.RECEIPT:
            if case == "missing_receipt":
                raise FileNotFoundError
            record = receipt()
            if case == "missing_checkpoint":
                record.update(exit_code=75, checkpoint_version=None)
            elif case == "missing_output":
                record["exit_code"] = 0
            path.write_text(json.dumps(record))
        elif name == "checkpoint.json":
            path.write_text('{"step":1}')
        else:
            raise FileNotFoundError

    api.vm.download.side_effect = download
    result = engine.watch(run.spec.id)
    assert result.phase == "failed" and result.error == reason and result.released
    assert result.notification == "queued"
    assert api.usage.call_count == polls
    api.release.assert_called_once_with("managed")
    assert not api.external.mock_calls
    if case in {"stall", "missing_receipt"}:
        assert result.warning == "progress_stalled" and result.warning_notification == "queued"
        api.vm.upload.assert_called_once()
    if case in {"missing_output", "ignores_stop", "stall"}:
        assert (result.artifacts / "checkpoint.json").exists()


def test_partial_artifact_retry_can_recover(run: Run, api: Mock) -> None:
    run.spec.outputs.append("second.json")
    run.save()
    attempts = []

    def download(name: str, path: Path) -> None:
        if name == remote.RECEIPT:
            path.write_text(json.dumps(receipt(code=0)))
        else:
            attempts.append(name)
            if attempts == ["checkpoint.json", "result.json"]:
                raise FileNotFoundError
            path.write_text("ok")

    api.vm.download.side_effect = download
    result = engine.watch(run.spec.id)
    assert result.phase == "succeeded" and result.error is None
    assert attempts[:3] == ["checkpoint.json", "result.json", "second.json"]
    assert result.sync_attempts == 1 and result.warning is None


def test_broken_receipt_channel_still_obeys_stop_deadline(run: Run, api: Mock) -> None:
    api.usage.return_value.balance_cu = 1
    api.vm.download.side_effect = TimeoutError()
    result = engine.watch(run.spec.id)
    assert result.error == "stop_timeout" and result.released
    assert result.warning_notification == "queued"
    api.vm.upload.assert_called_once()
    api.release.assert_called_once_with("managed")


@pytest.mark.parametrize("mode", ["off", "alerts", "all"])
def test_stall_allows_cooperative_save_before_release(run: Run, api: Mock, mode: str) -> None:
    agent.configure(run, mode)

    def download(name: str, path: Path) -> None:
        if name == remote.RECEIPT:
            path.write_text(json.dumps(receipt(code=75 if api.vm.upload.called else None)))
        elif name == "checkpoint.json":
            path.write_text('{"step":1}')
        else:
            raise FileNotFoundError

    api.vm.download.side_effect = download
    result = engine.watch(run.spec.id)
    assert result.phase == "paused" and result.released
    assert result.pause_reason == "stalled" and result.error is None
    assert (run.artifacts / "checkpoint.json").is_file()
    assert result.warning == "progress_stalled"
    assert (
        result.warning_notification == result.notification == (None if mode == "off" else "queued")
    )
    assert agent.subprocess.run.call_count == (0 if mode == "off" else 2)
    api.release.assert_called_once_with("managed")


def test_clock_is_reset_by_real_steps_and_retained_across_restart(run: Run, api: Mock) -> None:
    guard.observe(run, receipt(1))
    time.sleep(1200)
    guard.observe(run, receipt(2))
    run.save()
    run = Run.load(run.spec.id)
    time.sleep(110)
    guard.observe(run, receipt(2))
    guard.check(run, api.vm)
    assert run.phase == "running"
    time.sleep(1700)
    guard.check(run, api.vm)
    assert run.phase == "saving" and run.pause_reason == "stalled"
    run.save()
    run = Run.load(run.spec.id)
    time.sleep(301)
    guard.check(run, api.vm)
    assert run.phase == "releasing"


def test_quiet_trainer_opt_out_does_not_disable_budget(run: Run, api: Mock) -> None:
    run.spec.stall_minutes = None
    run.last_activity = 0
    time.sleep(3000)
    guard.check(run, api.vm)
    assert not api.vm.upload.called
    run.save_in_minutes = 0
    guard.check(run, api.vm)
    assert run.phase == "saving" and run.pause_reason == "budget"


def test_unconfirmed_release_warns_and_retries_without_false_success(run: Run, api: Mock) -> None:
    run.phase, run.exit_code = "releasing", 0
    run.save()
    api.instances.side_effect = [{"managed": api.vm}, {"managed": api.vm}, {}]
    api.release.side_effect = [Problem("network_error", "offline"), None]
    result = engine.watch(run.spec.id)
    assert result.released and result.phase == "succeeded"
    assert api.release.call_count == 2
    assert result.warning_notification == "queued"


def test_supervisor_terminates_uncooperative_child(tmp_path: Path) -> None:
    remote.supervise(
        str(tmp_path), ["-c", "import time; time.sleep(60)"], None, 0.001, grace_minutes=0.001
    )
    result = json.loads((tmp_path / remote.RECEIPT).read_text())
    assert result["forced"] and result["stop_requested"] and result["exit_code"] != 0
