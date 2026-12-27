import json
import subprocess
from threading import Barrier
from unittest.mock import Mock

import pytest

from colabmanager import gpuops
from colabmanager.jobs import Experiment, Lab, Run


def submitted(name: str, host: str = "lab-a") -> Run:
    spec = Experiment(
        id=name,
        script="train.py",
        checkpoint="model.pt",
        lab=Lab(host=host, directory="/work"),
    )
    return Run(spec=spec, account="demo", phase="lab_submitted", lab_run_id=f"remote-{name}")


def test_lab_handoff_preserves_experiment_project() -> None:
    run = submitted("a")
    assert gpuops.manifest(run)["project"] == "colabmanager"
    run.spec.project = "speech"
    assert gpuops.manifest(run)["project"] == "speech"


def test_timeout_preserves_partial_results_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = [submitted("a"), submitted("b")]
    result = {
        "ok": False,
        "error_code": "wait_timeout",
        "jobs": [
            {"server_id": "lab-a", "run_id": "remote-b", "status": "queued"},
            {"server_id": "lab-a", "run_id": "remote-a", "status": "succeeded", "exit_code": 0},
        ],
    }
    runner = Mock(return_value=subprocess.CompletedProcess([], 124, json.dumps(result)))
    monkeypatch.setattr(subprocess, "run", runner)

    jobs = gpuops.observe_jobs(runs, timeout=5)

    assert runner.call_count == 1
    assert runner.call_args.args[0] == [
        "gpuops",
        "wait",
        "remote-a",
        "remote-b",
        "--server",
        "lab-a",
        "--timeout",
        "4",
        "--fail-fast",
        "--json",
    ]
    assert runner.call_args.kwargs["timeout"] == 5
    assert jobs["a"] == {
        "server_id": "lab-a",
        "run_id": "remote-a",
        "status": "succeeded",
        "exit_code": 0,
        "observation_error": None,
    }
    assert jobs["b"]["status"] == "queued"
    assert jobs["b"]["observation_error"] is None
    assert all(run.phase == "lab_submitted" and not run.folder.exists() for run in runs)


def test_servers_share_one_wait_window(monkeypatch: pytest.MonkeyPatch) -> None:
    started = Barrier(2, timeout=3)

    def invoke(*args: str, timeout: float) -> dict[str, object]:
        started.wait()
        server = args[args.index("--server") + 1]
        if server == "lab-b":
            return {"ok": False, "error_code": "host_unavailable"}
        return {
            "ok": False,
            "error_code": "job_unsuccessful",
            "jobs": [
                {
                    "server_id": server,
                    "run_id": "remote-a",
                    "status": "failed",
                    "exit_code": 7,
                    "failure_reason": "process exited with code 7",
                },
                {"server_id": server, "run_id": "remote-b", "status": "running"},
                {
                    "server_id": server,
                    "run_id": "remote-c",
                    "status": None,
                    "observation_error": "offline",
                },
            ],
        }

    monkeypatch.setattr(gpuops, "invoke", invoke)
    runs = [submitted("a"), submitted("b"), submitted("c"), submitted("d", "lab-b")]
    jobs = gpuops.observe_jobs(runs, 5)
    assert jobs["a"]["status"] == "failed"
    assert jobs["a"]["observation_error"] is None
    assert jobs["a"]["exit_code"] == 7
    assert jobs["a"]["failure_reason"] == "process exited with code 7"
    assert jobs["b"]["status"] == "running"
    assert jobs["b"]["observation_error"] is None
    assert jobs["c"]["status"] is None
    assert jobs["c"]["observation_error"] == "gpuops_unavailable"
    assert jobs["d"]["observation_error"] == "host_unavailable"


def test_observation_errors_do_not_hide_last_seen_state(monkeypatch: pytest.MonkeyPatch) -> None:
    row = {
        "server_id": "lab-a",
        "run_id": "remote-a",
        "status": "running",
        "observation_error": "private SSH diagnostics",
    }
    result = {"ok": False, "error_code": "wait_timeout", "jobs": [row]}
    monkeypatch.setattr(gpuops, "invoke", Mock(return_value=result))
    job = gpuops.observe_jobs([submitted("a")], 5)["a"]
    assert job["status"] == "running"
    assert job["observation_error"] == "gpuops_unavailable"
    assert "private" not in json.dumps(job)


def test_expired_slice_does_not_imply_job_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Mock(side_effect=subprocess.TimeoutExpired("gpuops", 0.3))
    monkeypatch.setattr(subprocess, "run", runner)
    job = gpuops.observe_jobs([submitted("a")], 0.3)["a"]
    assert runner.call_args.kwargs["timeout"] == 0.3
    assert job["status"] is None and job["observation_error"] is None


def test_missing_identity_never_guesses_a_destination(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_id, bad_host = submitted("a"), submitted("b")
    bad_id.lab_run_id = None
    bad_host.spec.lab = None
    invoke = Mock()
    monkeypatch.setattr(gpuops, "invoke", invoke)
    jobs = gpuops.observe_jobs([bad_id, bad_host], 5)
    assert jobs["a"]["observation_error"] == "missing_run_id"
    assert jobs["b"]["observation_error"] == "lab_not_configured"
    invoke.assert_not_called()
