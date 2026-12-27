"""One local follow-up owner per experiment. The monitor still owns run.json."""

import argparse
import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from . import agent, gpuops
from .jobs import TERMINAL, Run, runs
from .local import Problem, write_json

SESSIONS = {
    "codex": ("CODEX_THREAD_ID", "codex-desktop"),
    "claude-code": ("CLAUDE_CODE_SESSION_ID", "claude-desktop"),
    "antigravity": ("ANTIGRAVITY_CONVERSATION_ID", "antigravity"),
}


class Followup(BaseModel):
    owner: str
    action: str
    context: str | None
    mode: str
    target: dict[str, str] | None = None
    delivery: str = "waiting"
    attempted: str | None = None
    group_id: str | None = None
    error: str | None = None

    def save(self, run: Run) -> None:
        write_json(run.folder / "followup.json", self.model_dump())

    def view(self, run: Run) -> dict[str, Any]:
        fields = {"owner", "mode", "delivery", "group_id", "error"}
        return {
            "id": run.spec.id,
            "phase": run.phase,
            **self.model_dump(include=fields, exclude_none=True),
        }


def _read(run: Run) -> Followup | None:
    path = run.folder / "followup.json"
    return Followup.model_validate_json(path.read_bytes()) if path.exists() else None


@contextmanager
def _locked(run: Run) -> Iterator[Followup | None]:
    # Registration and monitor completion can happen together, including on short CPU jobs.
    with (run.folder / "followup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield _read(run)


def summary(run: Run) -> dict[str, Any] | None:
    """Safe for shared inboxes. Only show prints the task and its local context."""
    item = _read(run)
    return item.view(run) if item else None


def configure_notifications(run: Run, mode: agent.NotificationMode) -> None:
    with _locked(run) as item:
        if mode != "off" and item and item.delivery != "stopped":
            raise Problem("followup_active", f"Run colabmgr followup stop {run.spec.id} first.")
        agent.configure(run, mode)


def _owner(owner: str | None) -> str:
    if owner:
        return owner
    detected = [name for name, (key, _) in SESSIONS.items() if os.getenv(key)]
    if len(detected) != 1:
        raise Problem("ambiguous_owner", "Specify --owner codex, claude-code or antigravity.")
    return detected[0]


def _target(owner: str, mode: str) -> dict[str, str] | None:
    if mode == "silent":
        return None
    if mode == "wake" and owner != "codex":
        raise Problem("unsupported_wake", "Use wait locally or --wake-on-lab from a desktop chat.")
    key, harness = SESSIONS[owner]
    session = agent.current_thread() if owner == "codex" else os.getenv(key)
    if not session or (
        owner == "claude-code" and os.getenv("CLAUDE_CODE_ENTRYPOINT") != "claude-desktop"
    ):
        raise Problem("unbound_agent", "Run from the intended desktop conversation or omit wake.")
    target = {"harness": harness, "session_id": session}
    if owner != "antigravity":
        target["workspace"] = str(Path.cwd())
    return target


def _delegate(run: Run, item: Followup, message: str) -> None:
    """Let GPUOps own the only completion route once it has accepted the job."""
    if not run.spec.lab or not run.lab_run_id:
        raise Problem("missing_lab_job", "Check the GPUOps submission before registering.")
    previous = gpuops.invoke("followup", "list", "--run-id", run.lab_run_id)
    if not previous.get("ok"):
        raise Problem("gpuops_unavailable", "Check GPUOps follow-up support.")
    if any(
        row["active"] and row["resume"] for row in [*previous["groups"], *previous["followups"]]
    ):
        raise Problem("gpuops_followup_active", "Inspect the existing GPUOps follow-up.")
    document = {
        "api_version": "gpuops.followup/v1",
        "name": f"colabmanager-{uuid4()}",
        "jobs": [{"server_id": run.spec.lab.host, "run_id": run.lab_run_id}],
        "target": item.target,
        "action": message,
        "context": {"colabmanager_run_id": run.spec.id},
        "notify": "none",
        "resume": True,
    }
    # A long-lived monitor can still have the previous owner's chat in its environment.
    # The new owner bound the explicit target when requesting a wake.
    env = os.environ.copy()
    for key, _ in SESSIONS.values():
        env.pop(key, None)
    result = gpuops.invoke("followup", "register", "-", document=document, env=env)
    if not result.get("ok") or not result.get("id"):
        raise Problem("gpuops_registration_failed", "Check GPUOps follow-up registration.")
    item.group_id = result["id"]
    item.delivery = "delegated"
    if result.get("background_error"):
        item.error = "gpuops_background_error"


def _deliver(run: Run, item: Followup) -> None:
    if run.phase not in TERMINAL or not item.target or item.delivery == "stopped":
        return
    if item.mode == "lab" and run.phase != "lab_submitted":
        return
    # Handoffs reuse the experiment ID. Reattaching to the same pause must not queue twice.
    key = f"{len(run.previous)}:{run.phase}"
    if key == item.attempted:
        return
    item.attempted, item.delivery, item.error = key, "unknown", None
    item.save(run)
    message = (
        f"[ColabManager] Check colabmgr followup show {run.spec.id} --json and "
        f"colabmgr job {run.spec.id} --brief --json. Verify current ownership before acting."
    )
    if run.phase == "lab_submitted":
        try:
            _delegate(run, item, message)
        except Problem as exc:
            item.delivery, item.error = "failed", exc.code
    else:
        item.delivery = agent.queue(item.target["session_id"], message)
    item.save(run)


def dispatch(run: Run) -> None:
    """Run after monitoring ends. Silent handoffs never start another service."""
    if (run.folder / "followup.json").exists():
        with _locked(run) as item:
            if item:
                _deliver(run, item)


def _stop(run: Run, item: Followup) -> None:
    if item.delivery == "stopped":
        return
    if item.group_id:
        result = gpuops.invoke("followup", "stop", item.group_id)
        if not result.get("ok"):
            raise Problem("gpuops_stop_failed", "Stop the GPUOps follow-up before transferring.")
    item.delivery, item.target, item.error = "stopped", None, None
    item.save(run)


def _change(run: Run, args: argparse.Namespace) -> None:
    with _locked(run) as old:
        run = Run.load(run.spec.id)
        if args.operation != "register" and old is None:
            raise Problem("no_followup", "Register this experiment first.")
        if args.operation == "stop" and old:
            _stop(run, old)
            return
        if agent.notification_mode(run) != "off":
            raise Problem(
                "notifications_active", f"Run colabmgr notifications {run.spec.id} off first."
            )
        owner = _owner(args.owner)
        if args.mode == "lab" and not run.spec.lab:
            raise Problem("lab_not_configured", "This experiment has no GPUOps destination.")
        action, context = args.action, args.context
        if args.operation == "transfer" and old:
            action = old.action if action is None else action
            context = old.context if context is None else context
        if not action or not action.strip():
            raise Problem("missing_action", "Supply a non-empty follow-up action.")
        item = Followup(
            owner=owner,
            action=action,
            context=context,
            mode=args.mode,
            target=_target(owner, args.mode),
            delivery="silent" if args.mode == "silent" else "waiting",
        )
        if old and old.delivery != "stopped":
            fields = {"owner", "action", "context", "mode", "target"}
            if item.model_dump(include=fields) == old.model_dump(include=fields):
                return
            if args.operation != "transfer":
                raise Problem(
                    "followup_active", "Use followup transfer to change the owner or task."
                )
            _stop(run, old)
        # A later opt-in to ordinary alerts should bind its caller, never the previous owner.
        (run.folder / "codex-thread").unlink(missing_ok=True)
        item.save(run)
        _deliver(run, item)


def command(args: argparse.Namespace) -> dict[str, Any]:
    if args.operation == "list":
        entries = [entry for run in runs() if (entry := summary(run))]
        return {"ok": True, "followups": entries}
    run = Run.load(args.id)
    if args.operation != "show":
        _change(run, args)
    item = _read(run)
    if item is None:
        raise Problem("no_followup", "Register this experiment first.")
    result = {"ok": True, **item.view(run)}
    if args.operation == "show":
        result.update(action=item.action, context=item.context)
    elif item.delivery in {"failed", "unknown"} or item.error:
        result.update(ok=False, error=item.error or f"delivery_{item.delivery}")
    return result


def add_parser(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(handler=command)
    actions = parser.add_subparsers(required=True, dest="operation")
    for name in ("register", "list", "show", "transfer", "stop"):
        cmd = actions.add_parser(name)
        cmd.add_argument("--json", action="store_true")
        if name != "list":
            cmd.add_argument("id", metavar="ID")
        if name in {"register", "transfer"}:
            cmd.add_argument("--owner", choices=SESSIONS)
            cmd.add_argument("--action", required=name == "register")
            cmd.add_argument("--context", help="Local handoff notes")
            wake = cmd.add_mutually_exclusive_group()
            wake.add_argument(
                "--wake",
                dest="mode",
                action="store_const",
                const="wake",
                help="Queue this Codex chat on a terminal result or pause",
            )
            wake.add_argument(
                "--wake-on-lab",
                dest="mode",
                action="store_const",
                const="lab",
                help="Only wake this desktop chat via GPUOps after lab handoff",
            )
            cmd.set_defaults(mode="silent")
