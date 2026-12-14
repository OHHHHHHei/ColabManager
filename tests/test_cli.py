import json
import sys
from pathlib import Path

import pytest

from colabmanager import cli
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
