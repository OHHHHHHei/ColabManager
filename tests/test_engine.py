import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from colabmanager import engine, remote
from colabmanager.colab import Usage
from colabmanager.jobs import Experiment, Lab, Run
from colabmanager.local import Problem
from colabmanager.progress import PREFIX, progress

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def run() -> Run:
    return Run.prepare(EXAMPLES / "cpu.json", "alpha")


def usage(balance: float, rate: float) -> Usage:
    return Usage(balance_cu=balance, cu_per_hour=rate, assignments=1)


def test_budget_uses_the_whole_account_and_reserve(run: Run) -> None:
    assert run.spec.save_in(usage(9, 6)) == 65
    assert run.spec.save_in(usage(9, 0)) is None
    assert run.spec.save_in(usage(1, 0)) == 0
    assert run.spec.save_in(usage(2, 6)) == 0


def test_preflight_does_not_allocate_on_low_balance(run: Run) -> None:
    api = Mock()
    api.usage.return_value = usage(1, 0)
    engine.start(run, api)
    api.allocate.assert_not_called()
    assert run.phase == "blocked"


def test_duplicate_local_id_is_rejected(run: Run) -> None:
    with pytest.raises(Problem, match="existing run"):
        Run.prepare(EXAMPLES / "cpu.json", "beta")
    assert Run.load(run.spec.id).account == "alpha"


@pytest.mark.parametrize(
    "bad",
    [
        {"inputs": ["../secret"]},
        {"outputs": ["counter.py"]},
        {"inputs": ["colabmgr-save"]},
        {"lab": {"host": "auto", "directory": "/tmp"}},
        {"lab": {"host": "node", "directory": "/tmp"}},
        {"poll_seconds": -1},
    ],
)
def test_invalid_experiment(bad: dict) -> None:
    with pytest.raises(ValidationError):
        Experiment.model_validate({"id": "x", "script": "counter.py", **bad})


def test_progress_respects_stale_observations_and_new_phases() -> None:
    def line(count: int, age: int = 0, phase: str = "train") -> str:
        return (
            PREFIX
            + json.dumps(
                {
                    "phase": phase,
                    "current": count,
                    "total": 20,
                    "elapsed_seconds": float(count * 3),
                    "timestamp": time.time() - age,
                }
            )
            + "\n"
        )

    assert progress(line(1) + line(3))["phase_eta_seconds"] == 51
    assert progress(line(1) + line(3, 660))["phase_eta_seconds"] is None
    assert progress(line(1) + line(3, phase="eval"))["phase_eta_seconds"] is None
    assert progress("ordinary log") is None


def observation(code: int | None, version: int | None = None) -> dict:
    return {
        "exit_code": code,
        "log": "output",
        "checkpoint_version": version,
        "stop_requested": False,
    }


def test_low_budget_requests_save_without_releasing(run: Run) -> None:
    run.phase, run.endpoint = "running", "mine"
    api, vm = Mock(), Mock()
    api.usage.return_value = usage(1.1, 8)
    api.instances.return_value = {"mine": vm}
    vm.download.side_effect = FileNotFoundError
    engine.tick(run, api, None)
    vm.upload.assert_called_once_with(run.folder / remote.STOP, remote.STOP)
    api.release.assert_not_called()
    assert run.phase == "saving"


def test_exit_and_outputs_precede_release(run: Run) -> None:
    run.endpoint, run.phase = "mine", "running"
    vm, other, api = Mock(), Mock(), Mock()
    api.instances.side_effect = [{"mine": vm, "external": other}, {"external": other}]
    api.usage.return_value = usage(8, 2)
    events = []

    def copy(name: str, path: Path) -> None:
        events.append(name)
        path.write_text(json.dumps(observation(0, 21)))

    vm.download.side_effect = copy
    api.release.side_effect = lambda endpoint: events.append(endpoint)
    engine.tick(run, api, None)
    assert events == [remote.RECEIPT, "checkpoint.json", "result.json", "mine"]
    assert not other.mock_calls
    assert run.phase == "succeeded" and run.released


def test_failed_download_preserves_session_for_recovery(run: Run) -> None:
    api, vm = Mock(), Mock()
    run.endpoint, run.phase = "mine", "saving"
    api.instances.return_value = {"mine": vm}
    (run.folder / "receipt.json").write_text(json.dumps(observation(75, 99)))
    vm.download.side_effect = [None, TimeoutError()]
    with pytest.raises(TimeoutError):
        engine.tick(run, api, None)
    assert Run.load(run.spec.id).phase == "syncing"
    api.release.assert_not_called()


def test_lost_vm_only_hands_off_a_saved_checkpoint(run: Run) -> None:
    run.spec.lab = Lab(host="node", directory="/tmp/test")
    run.phase = "running"
    engine.released(run, lost=True)
    assert run.phase == "lost"
    run.checkpoint_version = 123
    engine.released(run, lost=True)
    assert run.phase == "lab_pending"


def test_remote_supervisor_executes_example_and_pauses(run: Run) -> None:
    work = run.folder / "inputs"
    (work / remote.STOP).touch()
    code = engine.payload(run.spec).replace("'/content'", repr(str(work)))
    exec(code, {})
    receipt = json.loads((work / remote.RECEIPT).read_text())
    assert receipt["exit_code"] == 75
    assert receipt["checkpoint_version"] is not None
    assert progress(receipt["log"])["current"] == 1
    assert json.loads((work / "checkpoint.json").read_text()) == {"step": 1}
