"""Offline experiment summaries, including handoffs to a simulated GPUOps host."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from colabmanager import gpuops
from colabmanager.jobs import Experiment, Lab, Run
from colabmanager.recap import MAX_RESULT_BYTES, recap


def experiment(name: str, seed: int | None = 0, content: str | None = None) -> Run:
    spec = Experiment(
        id=name,
        project="speech",
        batch_id="trial",
        purpose="validation",
        variant="base",
        seed=seed,
        script="train.py",
        args=["private-argument"],
        result_path="summary.json",
        checkpoint="model.pt",
        lab=Lab(host="lab", directory="/work"),
    )
    run = Run(spec=spec, account="demo", phase="succeeded", exit_code=0)
    if content is not None:
        run.artifacts.mkdir(parents=True)
        (run.artifacts / "summary.json").write_text(content)
    return run


def test_only_independent_seeds_of_the_same_setting_are_aggregated() -> None:
    records = [
        experiment("a", 0, '{"loss":0, "note":"private-note"}'),
        experiment("b", 1, '{"metrics":{"loss":0.5,"private":99}}'),
        experiment("c", 2, '{"loss":2}'),
        experiment("d", 2, '{"loss":3}'),
        experiment("e", None, '{"loss":4}'),
    ]
    for field in ("project", "purpose", "batch_id", "variant"):
        other = experiment(field, 3, '{"loss":10}')
        setattr(other.spec, field, "other")
        records.append(other)
    result = recap(records, metric="loss")
    assert result["ok"]
    assert result["groups"] == [
        {
            "project": "speech",
            "batch_id": "trial",
            "purpose": "validation",
            "variant": "base",
            "seeds": [0, 1],
            "n": 2,
            "min": 0,
            "max": 0.5,
            "mean": 0.25,
        }
    ]
    assert [row["comparison"] for row in result["jobs"]] == [
        "included",
        "included",
        "duplicate_seed",
        "duplicate_seed",
        "missing_metadata",
        *(["single_seed"] * 4),
    ]
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize(
    ("content", "status"),
    [
        ("{", "invalid_json"),
        ('{"accuracy":1}', "missing"),
        ('{"loss":"private"}', "invalid_number"),
        ('{"loss":true}', "invalid_number"),
        ('{"loss":NaN}', "invalid_number"),
        ('{"loss":1e400}', "invalid_number"),
        (" " * MAX_RESULT_BYTES + "x", "too_large"),
    ],
)
def test_metric_limits_leave_successful_execution_intact(content: str, status: str) -> None:
    row = recap([experiment("a", content=content)], metric="loss")["jobs"][0]
    assert row["status"] == "succeeded" and row["result_status"] == "present"
    assert row["metric_status"] == status
    assert "value" not in row and "private" not in json.dumps(row, allow_nan=False)


def test_failed_or_undeclared_outputs_are_never_scored() -> None:
    failed = experiment("failed", content='{"loss":12}')
    failed.phase, failed.exit_code = "failed", 1
    legacy = Run(spec=Experiment(id="old", script="old.py"), account="demo", phase="succeeded")
    result = recap([failed, experiment("missing"), legacy], metric="loss")
    assert result["ok"] and result["counts"] == {"failed": 1, "succeeded": 2}
    assert [row["result_status"] for row in result["jobs"]] == ["present", "missing", "undeclared"]
    assert not any("value" in row for row in result["jobs"])
    assert legacy.spec.outputs == [] and failed.spec.outputs == ["summary.json"]
    assert gpuops.manifest(failed)["metadata"] == {
        "colabmanager.batch_id": "trial",
        "purpose": "validation",
        "variant": "base",
        "seed": "0",
        "result_path": "summary.json",
    }


def lab_run() -> Run:
    run = experiment("forwarded", content='{"loss":123}')
    run.phase, run.lab_run_id, run.exit_code = "lab_submitted", "remote-id", 75
    return run


def test_declared_lab_result_is_read_only_on_request(monkeypatch: pytest.MonkeyPatch) -> None:
    run = lab_run()
    result = {"status": "updated", "path": "/work/forwarded/summary.json", "size_bytes": 11}
    lab = {
        "server_id": "lab",
        "run_id": "remote-id",
        "status": "succeeded",
        "exit_code": 0,
        "observation": {"result": result},
    }
    invoke = Mock(
        side_effect=[
            {"jobs": [lab]},
            {"jobs": [lab]},
            {"servers": [{"id": "lab", "ssh_host": "demo-node"}]},
        ]
    )
    ssh = Mock(return_value=subprocess.CompletedProcess([], 0, b'{"loss":42}'))
    monkeypatch.setattr(gpuops, "invoke", invoke)
    monkeypatch.setattr(subprocess, "run", ssh)

    summary = recap([run])["jobs"][0]
    assert summary["result_status"] == "updated" and summary["metric_status"] == "not_requested"
    assert "--full" in invoke.call_args.args
    ssh.assert_not_called()
    row = recap([run], metric="loss")["jobs"][0]
    assert row["lab_run_id"] == "remote-id" and row["server_id"] == "lab"
    assert row["value"] == 42 and row["exit_code"] == 0
    assert ssh.call_args.args[0] == [
        "ssh",
        "-oBatchMode=yes",
        "demo-node",
        "head",
        "-c",
        str(MAX_RESULT_BYTES + 1),
        "--",
        "/work/forwarded/summary.json",
    ]
    assert "/work" not in json.dumps(row)


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ("changed_after_finish", None),
        ("stale", None),
        ("reused", None),
        ("wrong_path", "result_path_mismatch"),
        ("offline", "gpuops_unavailable"),
    ],
)
def test_lab_results_require_attribution(
    state: str, error: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = lab_run()
    info = {
        "status": state if state in {"changed_after_finish", "stale"} else "updated",
        "path": "/private" if state == "wrong_path" else gpuops.result_path(run),
        "size_bytes": 11,
    }
    lab = {
        "server_id": "lab",
        "run_id": "remote-id",
        "status": "succeeded",
        "observation": {"result": info},
        "result_path_reused": state == "reused",
        "observation_error": "private" if state == "offline" else None,
    }
    monkeypatch.setattr(gpuops, "invoke", Mock(return_value={"jobs": [lab]}))
    reader = Mock()
    monkeypatch.setattr(gpuops, "read_result", reader)
    result = recap([run], metric="loss")
    row = result["jobs"][0]
    assert result["ok"] is (error is None)
    assert row["observation_error"] == error
    assert row["result_status"] == (state if error is None else "unavailable")
    assert "value" not in row and "private" not in json.dumps(result)
    reader.assert_not_called()
