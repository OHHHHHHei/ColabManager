"""No live sessions or GPUOps services are used in these tests."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import agent, cli, engine, followup, gpuops
from colabmanager.jobs import Run

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "lab.json"


def command(*args: str) -> dict:
    parsed = cli.parser().parse_args([*args, "--json"])
    return parsed.handler(parsed)


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Run:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    for key, _ in followup.SESSIONS.values():
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("CLAUDE_CODE_ENTRYPOINT", raising=False)
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=AssertionError("unexpected command")))
    return Run.prepare(EXAMPLE, "demo", "trial")


def test_default_handoff_is_shared_and_silent(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(cli.Problem, match="--owner"):
        command("followup", "register", "trial", "--action", "review")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "private-session")
    args = ("followup", "register", "trial", "--action", "review", "--context", "local notes")
    item = command(*args)
    assert item["owner"] == "claude-code" and item["delivery"] == "silent"
    assert command(*args) == item
    assert command("followup", "list") == {"ok": True, "followups": [followup.summary(run)]}
    brief = command("job", "trial", "--brief")
    assert brief["followup"] == followup.summary(run)
    assert "local notes" not in str(brief)
    monkeypatch.setenv("CODEX_THREAD_ID", "another-session")
    with pytest.raises(cli.Problem, match="--owner"):
        command(*args)
    with pytest.raises(cli.Problem, match="transfer"):
        command(*args, "--owner", "codex")
    with engine.locked_run("trial"):
        command("followup", "transfer", "trial", "--owner", "antigravity")
        assert Run.load("trial") == run
    shown = command("followup", "show", "trial")
    assert shown["action"] == "review" and shown["context"] == "local notes"
    assert shown["owner"] == "antigravity" and "session" not in str(shown)
    run.phase, run.lab_run_id = "lab_submitted", "trial.lab1"
    run.save()
    engine.watch("trial")
    assert command("followup", "stop", "trial")["delivery"] == "stopped"
    assert Run.load("trial") == run


def test_codex_wake_is_bound_once_and_transfer_unbinds(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_THREAD_ID", "first-thread")
    monkeypatch.setattr(agent.shutil, "which", lambda _: "codex")
    queue = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", queue)
    args = ("followup", "register", "trial", "--action", "private task", "--wake")
    command("notifications", "trial", "alerts")
    with pytest.raises(cli.Problem, match="notifications trial off"):
        command(*args)
    assert agent.notification_mode(run) == "alerts"
    command("notifications", "trial", "off")
    command(*args)
    with pytest.raises(cli.Problem, match="followup stop"):
        command("notifications", "trial", "all")
    monkeypatch.setenv("CODEX_THREAD_ID", "second-thread")
    command("followup", "transfer", "trial", "--wake")
    run.phase = "succeeded"
    run.save()
    engine.watch("trial")
    engine.watch("trial")
    assert command(*args)["delivery"] == "queued"
    queue.assert_called_once()
    argv = queue.call_args.args[0]
    assert argv[:5] == ["codex", "queue", "--thread", "second-thread", "--message"]
    assert "followup show trial" in argv[-1] and "private task" not in argv[-1]
    command("followup", "stop", "trial")
    command("notifications", "trial", "alerts")
    assert (run.folder / "codex-thread").read_text() == "second-thread"


def test_existing_terminal_does_not_need_a_new_monitor(
    run: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    run.phase = "failed"
    run.save()
    monkeypatch.setenv("CODEX_THREAD_ID", "secret")
    monkeypatch.setattr(agent.shutil, "which", lambda _: "codex")
    queue = Mock(side_effect=subprocess.TimeoutExpired("codex", 30))
    monkeypatch.setattr(subprocess, "run", queue)
    args = ["colabmgr", "followup", "register", "trial", "--action", "inspect", "--wake", "--json"]
    monkeypatch.setattr(sys, "argv", args)
    assert cli.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result["error"] == "delivery_unknown" and "secret" not in str(result)
    engine.watch("trial")
    queue.assert_called_once()


@pytest.mark.parametrize("owner", ["claude-code", "antigravity"])
def test_lab_registration_uses_gpuops_and_stops_before_transfer(
    run: Run, monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    key, harness = followup.SESSIONS[owner]
    monkeypatch.setenv(key, "private-session")
    args = ("followup", "register", "trial", "--action", "review", "--context", "private notes")
    with pytest.raises(cli.Problem, match="wait"):
        command(*args, "--wake")
    if owner == "claude-code":
        with pytest.raises(cli.Problem, match="desktop"):
            command(*args, "--wake-on-lab")
        monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "claude-desktop")
    command(*args, "--wake-on-lab")
    run.phase = "paused"
    run.save()
    engine.watch("trial")
    run.phase, run.lab_run_id = "lab_submitted", "accepted-lab-id"
    run.save()
    invoke = Mock(
        side_effect=[
            {"ok": True, "groups": [], "followups": []},
            {"ok": True, "id": "only-group"},
            {"ok": False},
            {"ok": True},
        ]
    )
    monkeypatch.setattr(gpuops, "invoke", invoke)
    engine.watch("trial")
    engine.watch("trial")
    summary = followup.summary(run)
    assert summary and summary["delivery"] == "delegated" and "private" not in str(summary)
    check, register = invoke.call_args_list
    assert check.args == ("followup", "list", "--run-id", "accepted-lab-id")
    assert register.args == ("followup", "register", "-")
    document = register.kwargs["document"]
    assert document["jobs"] == [{"run_id": "accepted-lab-id", "server_id": "gpu-server"}]
    assert document["target"]["harness"] == harness
    assert document["target"]["session_id"] == "private-session"
    assert document["notify"] == "none" and "private notes" not in str(document)
    transfer = ("followup", "transfer", "trial", "--owner", "codex")
    with pytest.raises(cli.Problem, match="Stop"):
        command(*transfer)
    assert command("followup", "show", "trial")["owner"] == owner
    assert command(*transfer)["delivery"] == "silent"
    assert invoke.call_args.args == ("followup", "stop", "only-group")
    assert Run.load("trial").phase == "lab_submitted"


def test_existing_gpuops_followup_stays_under_its_original_owner(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.phase, run.lab_run_id = "lab_submitted", "existing"
    run.save()
    monkeypatch.setenv("ANTIGRAVITY_CONVERSATION_ID", "test")
    invoke = Mock(
        return_value={"ok": True, "groups": [{"active": True, "resume": True}], "followups": []}
    )
    monkeypatch.setattr(gpuops, "invoke", invoke)
    result = command("followup", "register", "trial", "--action", "review", "--wake-on-lab")
    assert result["error"] == "gpuops_followup_active"
    command("followup", "stop", "trial")
    invoke.assert_called_once_with("followup", "list", "--run-id", "existing")


def test_monitor_delegates_to_new_chat_after_transfer(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent.shutil, "which", lambda _: "codex")
    monkeypatch.setenv("CODEX_THREAD_ID", "original-chat")
    command("followup", "register", "trial", "--action", "review", "--wake")
    monkeypatch.setenv("CODEX_THREAD_ID", "new-chat")
    command("followup", "transfer", "trial", "--wake")
    # The monitor was launched by the original chat.
    monkeypatch.setenv("CODEX_THREAD_ID", "original-chat")
    run.phase, run.lab_run_id = "lab_submitted", "trial.lab1"
    run.save()
    responses = [{"ok": True, "groups": [], "followups": []}, {"ok": True, "id": "group"}]
    calls = Mock(side_effect=[subprocess.CompletedProcess([], 0, json.dumps(r)) for r in responses])
    monkeypatch.setattr(subprocess, "run", calls)
    followup.dispatch(run)
    registration = calls.call_args.kwargs
    assert "CODEX_THREAD_ID" not in registration["env"]
    assert json.loads(registration["input"])["target"]["session_id"] == "new-chat"
    assert agent.current_thread() == "original-chat"
    assert command("followup", "show", "trial")["delivery"] == "delegated"
