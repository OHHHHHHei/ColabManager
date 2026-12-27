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
    assert result["notification_mode"] == "all"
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
    command(monkeypatch, capsys, "notifications", run.spec.id, "off")
    resume = ("resume", run.spec.id, "--account", "beta")
    resumed = command(monkeypatch, capsys, *resume)
    assert resumed["account"] == "beta" and resumed["notification_mode"] == "off"
    assert command(monkeypatch, capsys, *resume)["error"] == "not_ready"
    assert started == [run.spec.id, run.spec.id]


@pytest.mark.parametrize("flags", [(), ("--no-notify",)])
def test_silent_submit_needs_no_codex_and_still_monitors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, flags: tuple[str, ...]
) -> None:
    profile = cli.accounts.profile("alpha")
    profile.parent.mkdir()
    profile.touch()
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    started = []
    monkeypatch.setattr(cli.engine, "spawn_monitor", started.append)
    args = ("submit", str(EXAMPLES / "cpu.json"), "--account", "alpha")
    result = command(monkeypatch, capsys, *args, *flags)
    assert result["notification_mode"] == "off" and started == [result["id"]]
    run = Run.load(result["id"])
    assert not (run.folder / "codex-thread").exists()
    notices = ("notifications", run.spec.id)
    assert command(monkeypatch, capsys, *notices, "alerts")["error"] == "unbound_agent"
    assert command(monkeypatch, capsys, *notices)["notification_mode"] == "off"


def test_notifications_change_during_monitoring_without_rebinding(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    profile = cli.accounts.profile("alpha")
    profile.parent.mkdir()
    profile.touch()
    monkeypatch.setenv("CODEX_THREAD_ID", "original-thread")
    monkeypatch.setattr(cli.agent.shutil, "which", lambda _: "codex")
    monkeypatch.setattr(cli.engine, "spawn_monitor", Mock())
    send = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(cli.agent.subprocess, "run", send)
    args = ("submit", str(EXAMPLES / "cpu.json"), "--account", "alpha", "--gpu", "T4")
    result = command(monkeypatch, capsys, *args, "--notify-alerts")
    assert result["notification_mode"] == "alerts"
    notices = ("notifications", result["id"])
    with cli.engine.locked_run(result["id"]) as live:
        cli.agent.started(live)
        send.assert_not_called()
        cli.agent.warn(live, "progress_stalled")
        send.assert_called_once()
        monkeypatch.setenv("CODEX_THREAD_ID", "unrelated")
        assert command(monkeypatch, capsys, *notices, "off")["notification_mode"] == "off"
        live.phase, live.pause_reason = "paused", "budget"
        live.save()
        cli.agent.notify(live)
        send.assert_called_once()
        snapshot = command(monkeypatch, capsys, "job", live.spec.id)
        assert snapshot["notification_mode"] == "off" and snapshot["run"]["warning"]
        assert "original-thread" not in str(snapshot)
        command(monkeypatch, capsys, *notices, "all")
        assert command(monkeypatch, capsys, *notices)["notification_mode"] == "all"
        send.assert_called_once()
        cli.agent.notify(live)
        assert send.call_count == 2
        assert send.call_args.args[0][3] == "original-thread"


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


def test_gpu_queue_commands(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    profile = cli.accounts.profile("alpha")
    profile.parent.mkdir()
    profile.touch()
    monkeypatch.setattr(cli.engine, "spawn_monitor", Mock())
    path = str(EXAMPLES / "cpu.json")
    check = command(monkeypatch, capsys, "validate", path, "--gpu", "g4,a100")
    assert check["wait_seconds"] == 6 * 3600
    assert check["experiment"]["fallback_gpus"] == ["A100"]
    for flag, value in (("--gpu", "A100,A100"), ("--gpu", "nope"), ("--wait", "-1")):
        assert not command(monkeypatch, capsys, "validate", path, flag, value)["ok"]

    def submit(name: str, duration: str) -> dict:
        return command(
            monkeypatch,
            capsys,
            "submit",
            path,
            "--account",
            "alpha",
            "--run-id",
            name,
            "--gpu",
            "G4",
            "--wait",
            duration,
        )

    assert submit("first", "1h")["phase"] == "queued"
    assert submit("next", "30m")["phase"] == "waiting_account"
    assert submit("now", "0")["error"] == "account_busy"
    items = command(monkeypatch, capsys, "queue", "--account", "alpha")["jobs"]
    assert [item["id"] for item in items] == ["first", "next"]
    assert items[1]["targets"] == ["G4"]
    assert command(monkeypatch, capsys, "cancel", "first")["phase"] == "cancelled"
    assert command(monkeypatch, capsys, "queue")["jobs"][0]["id"] == "next"
    assert command(monkeypatch, capsys, "job", "next")["run"]["spec"]["wait_seconds"] == 1800


def test_race_submits_one_job_and_protects_all_logins(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    names = ["alpha", "beta", "gamma"]
    for name in names:
        profile = cli.accounts.profile(name)
        profile.parent.mkdir(exist_ok=True)
        profile.touch()
    started = []
    monkeypatch.setattr(cli.engine, "spawn_monitor", started.append)
    args = ("submit", str(EXAMPLES / "cpu.json"), "--gpu", "T4", "--race")
    assert command(monkeypatch, capsys, *args, "alpha")["error"] == "invalid_race"
    assert command(monkeypatch, capsys, *args, "alpha", "alpha")["error"] == "duplicate_account"
    assert command(monkeypatch, capsys, *args, "alpha", "missing")["error"] == "unknown_account"

    result = command(monkeypatch, capsys, *args, *names)
    assert result["accounts"] == names and started == [result["id"]]
    info = command(monkeypatch, capsys, "job", result["id"])["queue"]
    assert not info["winner"] and list(info["requests"]) == names
    assert command(monkeypatch, capsys, "account", "remove", "beta")["error"] == "active_runs"
    assert command(monkeypatch, capsys, "cancel", result["id"])["phase"] == "cancelled"
    assert not command(monkeypatch, capsys, "queue")["jobs"]


def test_inbox_and_history_share_filters(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    manifest = EXAMPLES / "cpu.json"
    for i in range(5):
        run = Run.prepare(manifest, f"account-{i}", f"run-{i}")
        run.phase = "blocked" if i != 1 else "timed_out"
        run.spec.project = "speech" if i != 2 else "other"
        run.save()
        if i == 3:
            run.updated_at = "2020-01-01T00:00:00+00:00"
            (run.folder / "run.json").write_text(run.model_dump_json())
    for name in ("inbox", "history"):
        args = (name, "--project", "speech", "--since", "7d", "--status", "blocked")
        rows = command(monkeypatch, capsys, *args)["jobs"]
        assert {r["id"] for r in rows} == {"run-0", "run-4"}
        (row,) = command(monkeypatch, capsys, *args, "--account", "account-4")["jobs"]
        assert row["id"] == "run-4" and row["project"] == "speech"


def test_lab_job_unreachable_and_inbox_preserve_local_state(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    run = Run.prepare(EXAMPLES / "lab.json", "demo")
    run.phase, run.lab_run_id = "lab_submitted", "demo.lab1"
    run.save()
    invoke = Mock(side_effect=cli.Problem("gpuops_unavailable", "private-message"))
    monkeypatch.setattr(cli.gpuops, "invoke", invoke)
    assert not command(monkeypatch, capsys, "inbox")["jobs"]
    invoke.assert_not_called()
    brief = command(monkeypatch, capsys, "job", run.spec.id, "--brief")
    assert not brief["ok"]
    (item,) = command(monkeypatch, capsys, "inbox", "--with-lab")["jobs"]
    for row in (brief, item):
        assert "private-message" not in str(row)
        assert row["status"] == "lab_submitted" and not row["terminal"]
        assert row["observation_error"] == "gpuops_unavailable"
        assert row["next_action"] == "inspect_lab"


def test_logs_forward_gpuops_tail_or_use_colab_cursor(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    run = Run.prepare(EXAMPLES / "lab.json", "demo")
    run.phase, run.lab_run_id = "lab_submitted", "demo.lab1"
    run.save()
    (run.folder / "tail.log").write_text("Colab")
    invoke = Mock(return_value={"ok": True, "content": "end", "truncated": True})
    monkeypatch.setattr(cli.gpuops, "invoke", invoke)
    args = ("logs", run.spec.id)
    lab = command(monkeypatch, capsys, *args, "--tail-bytes", "3")
    assert lab["log"] == "end" and lab["truncated"]
    local = command(monkeypatch, capsys, *args, "--colab", "--offset", "2", "--tail-bytes", "3")
    assert local["log"] == "lab" and local["next_offset"] == 5 and not local["truncated"]
    for flags in [("--tail-bytes", "0"), ("--offset", "1"), ("--colab", "--offset", "-1")]:
        assert not command(monkeypatch, capsys, *args, *flags)["ok"]
    invoke.assert_called_once_with(
        "logs", "demo.lab1", "--server", "gpu-server", "--tail-bytes", "3"
    )
