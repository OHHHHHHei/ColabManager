import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import cli
from colabmanager.colab import Usage
from colabmanager.handoff import Candidate
from colabmanager.jobs import Run

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def command(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, *args: str) -> dict:
    monkeypatch.setattr(sys, "argv", ["colabmgr", *args, "--json"])
    code = cli.main()
    result = json.loads(capsys.readouterr().out)
    assert code == (0 if result["ok"] else 1)
    return result


def test_local_workflow(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    result = command(monkeypatch, capsys, "validate", str(EXAMPLES / "cpu.json"))
    assert result["ok"]
    run = Run.prepare(EXAMPLES / "cpu.json", "demo", "first")
    run.phase = "running"
    run.save()
    assert command(monkeypatch, capsys, "history")["jobs"][0]["id"] == "first"
    assert command(monkeypatch, capsys, "job", "first")["status"] == "running"
    assert command(monkeypatch, capsys, "pause", "first")["save_requested"]
    assert (run.folder / cli.STOP).exists()
    assert command(monkeypatch, capsys, "account", "remove", "demo")["error"] == "active_runs"


def test_input_error_reports_field_without_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"id":"demo","script":"train.py","hardware":"private-value"}')
    result = command(monkeypatch, capsys, "validate", str(path))
    assert result["error"] == "invalid_manifest"
    assert "hardware" in result["message"]
    assert "private-value" not in str(result)


def test_job_shows_current_lab_status_and_logs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    run = Run.prepare(EXAMPLES / "lab.json", "demo")
    run.phase = "lab_submitted"
    run.lab_run_id = "demo.lab1"
    run.save()
    monkeypatch.setattr(
        cli.gpuops,
        "invoke",
        lambda *args: {
            "ok": True,
            "job": {"status": "succeeded"},
            "content": "Starting from step 1",
        },
    )
    assert command(monkeypatch, capsys, "job", run.spec.id)["status"] == "succeeded"
    assert command(monkeypatch, capsys, "logs", run.spec.id)["log"] == "Starting from step 1"


def test_agent_workflow(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    for name in ("alpha", "beta", "gamma"):
        profile = cli.accounts.profile(name)
        profile.parent.mkdir(exist_ok=True)
        profile.touch()
    started = []
    monkeypatch.setattr(cli.engine, "spawn_monitor", started.append)
    args = (
        "submit",
        str(EXAMPLES / "cpu.json"),
        "--account",
        "alpha",
        "--alternates",
        "beta",
        "gamma",
        "--notify",
    )
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    assert command(monkeypatch, capsys, *args)["error"] == "unbound_agent"
    monkeypatch.setenv("CODEX_THREAD_ID", "test-thread")
    monkeypatch.setattr(cli.agent.shutil, "which", lambda _: "codex")
    result = command(monkeypatch, capsys, *args)
    run = Run.load(result["id"])
    assert started == [run.spec.id]
    assert (run.folder / "codex-thread").read_text() == "test-thread"
    assert command(monkeypatch, capsys, "plan", run.spec.id)["error"] == "not_ready"

    run.usage = Usage(balance_cu=2, cu_per_hour=4, assignments=1)
    run.pause_reason, run.exit_code, run.checkpoint_version = "budget", 75, 2
    (run.artifacts / "checkpoint.json").write_text('{"step": 2}')
    cli.engine.released(run)
    monkeypatch.setattr(
        cli.handoff,
        "inspect",
        lambda alias, *_: Candidate(account=alias, reason="ready", balance_cu=100),
    )
    assert command(monkeypatch, capsys, "plan", run.spec.id)["recommended_account"] == "beta"
    resume = ("resume", run.spec.id, "--account", "beta")
    assert command(monkeypatch, capsys, *resume)["account"] == "beta"
    assert command(monkeypatch, capsys, *resume)["error"] == "not_ready"
    assert started == [run.spec.id, run.spec.id]


def test_zero_balance_can_reach_gpuops_without_colab_access(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    run = Run.prepare(EXAMPLES / "lab.json", "alpha", alternates=["beta", "gamma"])
    run.usage = Usage(balance_cu=0, cu_per_hour=1, assignments=1)
    run.pause_reason, run.exit_code, run.checkpoint_version = "budget", 75, 5
    (run.artifacts / "checkpoint.json").write_text('{"step":5}')
    cli.engine.released(run)
    client = Mock()
    submit = Mock(side_effect=[{"valid": True}, {"submission_state": "accepted"}])
    transfer = Mock()
    monkeypatch.setattr(cli.engine, "Colab", client)
    monkeypatch.setattr(cli.handoff, "Colab", client)
    monkeypatch.setattr(cli.gpuops, "invoke", submit)
    monkeypatch.setattr(cli.gpuops, "transfer", transfer)
    plan = command(monkeypatch, capsys, "plan", run.spec.id)
    assert plan["lab_host"] == "gpu-server" and not plan["candidates"]
    result = command(monkeypatch, capsys, "resume", run.spec.id, "--lab", "--foreground")
    assert result["status"] == "lab_submitted"
    client.assert_not_called()
    assert transfer.call_args.args[1]["command"][-2:] == ["--resume", "checkpoint.json"]
    assert submit.call_args.args[-1] == f"{run.spec.id}.lab1"
