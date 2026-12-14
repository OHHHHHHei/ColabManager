import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import engine, gpuops
from colabmanager.jobs import Run
from colabmanager.local import Problem

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def paused() -> Run:
    run = Run.prepare(EXAMPLES / "lab.json", "demo")
    run.phase = "lab_pending"
    run.released = True
    run.exit_code = 75
    run.checkpoint_version = 1
    (run.artifacts / "checkpoint.json").write_text('{"step":1}')
    run.save()
    return run


def test_lab_manifest_uses_explicit_placement_and_resume() -> None:
    run = Run.prepare(EXAMPLES / "lab.json", "demo")
    job = gpuops.manifest(run)
    assert job["working_directory"].endswith("/counter-resume")
    assert job["resources"] == {
        "host": "gpu-server",
        "gpu_count": 1,
        "memory_mib": 16,
        "exclusive": False,
    }
    assert job["command"][-2:] == ["--resume", "checkpoint.json"]


def test_transfer_only_stages_requested_files(paused: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gpuops,
        "invoke",
        Mock(return_value={"servers": [{"id": "gpu-server", "ssh_host": "workstation"}]}),
    )
    runner = Mock()
    monkeypatch.setattr(subprocess, "run", runner)
    gpuops.transfer(paused, gpuops.manifest(paused))
    mkdir, copy = [c.args[0] for c in runner.call_args_list]
    assert mkdir[:3] == ["ssh", "-oBatchMode=yes", "workstation"]
    assert copy[2:-1] == [
        str(paused.folder / "inputs" / "counter.py"),
        str(paused.artifacts / "checkpoint.json"),
    ]
    assert copy[-1].startswith("workstation:")


def test_uncertain_acceptance_reuses_saved_identity(
    paused: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    transfer = Mock()
    invoke = Mock(
        side_effect=[
            {"valid": True},
            {"submission_state": "unknown"},
            {"submission_state": "accepted"},
        ]
    )
    monkeypatch.setattr(gpuops, "transfer", transfer)
    monkeypatch.setattr(gpuops, "invoke", invoke)
    gpuops.handoff(paused)
    saved = Run.load(paused.spec.id)
    assert saved.phase == "lab_unknown"
    gpuops.handoff(saved)
    assert saved.phase == "lab_submitted"
    assert invoke.call_args.args == ("reconcile", "counter-resume.lab1")
    transfer.assert_called_once()


def test_transfer_failure_keeps_checkpoint_and_does_not_submit(
    paused: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    invoke = Mock(return_value={"valid": True})
    monkeypatch.setattr(gpuops, "invoke", invoke)
    monkeypatch.setattr(gpuops, "transfer", Mock(side_effect=Problem("transfer_failed", "offline")))
    with pytest.raises(Problem):
        gpuops.handoff(paused)
    assert invoke.call_count == 1
    assert Run.load(paused.spec.id).phase == "lab_pending"
    assert json.loads((paused.artifacts / "checkpoint.json").read_text()) == {"step": 1}


def test_status_normalizes_gpuops_list_response(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = subprocess.CompletedProcess([], 1, stdout='[{"online":false}]')
    monkeypatch.setattr(subprocess, "run", Mock(return_value=raw))
    assert gpuops.invoke("status") == {"ok": False, "servers": [{"online": False}]}


def test_monitor_recovers_an_ambiguous_submission(
    paused: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = Mock(
        side_effect=[
            {"valid": True},
            Problem("gpuops_unavailable", "timeout"),
            {"submission_state": "accepted"},
        ]
    )
    monkeypatch.setattr(gpuops, "invoke", responses)
    monkeypatch.setattr(gpuops, "transfer", Mock())
    monkeypatch.setattr(engine.time, "sleep", Mock())
    result = engine.watch(paused.spec.id)
    assert result.phase == "lab_submitted"
    assert [c.args[0] for c in responses.call_args_list] == ["validate", "submit", "reconcile"]
