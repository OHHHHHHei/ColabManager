"""Manage Colab accounts, experiments and GPUOps handoffs."""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, get_args

from . import accounts, agent, engine, gpuops, handoff, logs, observer, status
from .jobs import Experiment, Phase, Run, reservations, runs
from .local import Problem, problem
from .remote import STOP


def wait_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    match = re.fullmatch(r"([0-9]+)([smhd]?)", value.lower())
    if not match:
        raise Problem("invalid_wait", "Use a duration like 30m, 6h, 7d or 0.")
    return int(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]


def account_command(args: argparse.Namespace) -> dict[str, object]:
    if args.action == "list":
        return {"ok": True, "accounts": accounts.aliases()}
    if args.action == "remove":
        if args.alias in reservations(runs()):
            raise Problem("active_runs", "Finish monitoring active runs before removing the login.")
        accounts.forget(args.alias)
        return {"ok": True, "removed": args.alias}
    renew = args.action == "login"
    for alias in args.aliases:
        if accounts.profile(alias).exists() != renew:
            action = "login" if not renew else "add"
            raise Problem("account_state", f"Use colabmgr account {action} {alias}.")
        print(f"\nGoogle Colab account · {alias}", file=sys.stderr)
        accounts.register(alias, accounts.authorize(), renew=renew)
        print(f"Saved {alias} in the system keyring.", file=sys.stderr)
    return {"ok": True, "accounts": args.aliases}


def submit(args: argparse.Namespace) -> Run:
    if args.race and len(args.race) < 2:
        raise Problem("invalid_race", "Use --race with at least two accounts.")
    first, *others = args.race or [args.account]
    for alias in [first, *others, *args.alternates]:
        if not accounts.profile(alias).exists():
            raise Problem("unknown_account", f"Register {alias} before starting this experiment.")
    run = Run.prepare(
        args.manifest.resolve(),
        first,
        args.run_id,
        race=others,
        alternates=args.alternates,
        thread=agent.current_thread() if args.notification_mode != "off" else None,
        gpu=args.gpu,
        wait=wait_seconds(args.wait),
    )
    agent.configure(run, args.notification_mode)
    return run


def recent_runs(args: argparse.Namespace) -> list[Run]:
    since = wait_seconds(args.since)
    cutoff = time.time() - since if since is not None else 0
    records = [
        run
        for run in runs()
        if (not args.project or run.spec.project == args.project)
        and (not args.status or run.phase == args.status)
        and datetime.fromisoformat(run.updated_at).timestamp() >= cutoff
        and (
            not args.account
            or run.account == args.account
            or args.account in run.race_accounts
            or any(s.account == args.account for s in run.previous)
        )
    ]
    return sorted(records, key=lambda r: r.created_at, reverse=True)


def read_logs(run: Run, args: argparse.Namespace) -> dict[str, object]:
    if args.tail_bytes is not None and not 1 <= args.tail_bytes <= 1048576:
        raise Problem("invalid_tail_bytes", "Use --tail-bytes between 1 and 1048576.")
    if args.offset is not None and args.offset < 0:
        raise Problem("invalid_offset", "Use a nonnegative --offset.")
    if run.phase == "lab_submitted" and run.spec.lab and not args.colab:
        if args.offset is not None:
            raise Problem("invalid_offset", "Use --tail-bytes for GPUOps or --colab for offsets.")
        extra = ["--tail-bytes", str(args.tail_bytes)] if args.tail_bytes else []
        lab = gpuops.invoke("logs", str(run.lab_run_id), "--server", run.spec.lab.host, *extra)
        return {
            "ok": lab["ok"],
            "id": run.spec.id,
            "log": lab.get("content", ""),
            "truncated": lab.get("truncated", False),
            "error": lab.get("error_code"),
            "lab_run_id": run.lab_run_id,
        }
    data = logs.read(run, tail_bytes=args.tail_bytes, offset=args.offset)
    return {"ok": True, "id": run.spec.id, **data}


def job_result(run: Run, args: argparse.Namespace) -> dict[str, Any]:
    ok = args.command == "job" or run.phase in {"succeeded", "paused", "lab_submitted"}
    lab = None
    observation = None
    if run.phase == "lab_submitted" and run.spec.lab and args.command == "job":
        try:
            lab = gpuops.invoke("job", str(run.lab_run_id), "--server", run.spec.lab.host)
        except Problem as exc:
            lab = {"ok": False, "error_code": exc.code}
        ok = lab["ok"]
        observation = dict(lab.get("job") or {})
        if not ok:
            observation["observation_error"] = lab.get("error_code") or "gpuops_unavailable"
    result = {"ok": ok, **observer.brief(run, observation)}
    if args.command == "job" and args.brief:
        return result
    if lab is not None:
        result["lab"] = lab
    result.update(run=run.model_dump(), queue=status.queue_info(run), artifacts=str(run.artifacts))
    return result


def run_command(args: argparse.Namespace) -> dict[str, object]:
    if args.command == "validate":
        spec = Experiment.read(args.manifest, args.gpu, wait_seconds(args.wait))
        return {"ok": True, "experiment": spec.model_dump(), "wait_seconds": spec.wait_limit}
    if args.command == "queue":
        return status.queue(args.account)
    if args.command == "wait":
        return observer.wait(args.ids, until=args.until, timeout=wait_seconds(args.timeout))
    if args.command == "inbox":
        return {"ok": True, "jobs": observer.inbox(recent_runs(args), with_lab=args.with_lab)}
    if args.command == "notifications":
        run = Run.load(args.id)
        if args.mode:
            agent.configure(run, args.mode)
        return {"ok": True, "id": run.spec.id, "notification_mode": agent.notification_mode(run)}
    if args.command == "cancel":
        run = engine.cancel(args.id)
        return {"ok": True, "id": run.spec.id, "phase": run.phase, "cancel_requested": True}
    if args.command == "history":
        return {
            "ok": True,
            "jobs": [
                {
                    "id": r.spec.id,
                    "project": r.spec.project,
                    "updated_at": r.updated_at,
                    "account": r.account,
                    "phase": r.phase,
                    "created_at": r.created_at,
                    "error": r.error,
                    "warning": r.warning,
                    "warning_notification": r.warning_notification,
                    "notification_mode": agent.notification_mode(r),
                    "notification": r.notification,
                    "pause_reason": r.pause_reason,
                    "lab_run_id": r.lab_run_id,
                }
                for r in recent_runs(args)
            ],
        }
    if args.command == "plan":
        run = Run.load(args.id)
        options = handoff.plan(run)
        return {
            "ok": True,
            "id": run.spec.id,
            "account": run.account,
            "reason": run.pause_reason,
            "progress": run.progress,
            "checkpoint": str(run.artifacts / str(run.spec.checkpoint)),
            **options.model_dump(),
        }
    if args.command in {"submit", "resume"}:
        if args.command == "submit":
            run = submit(args)
        else:
            with engine.locked_run(args.id) as paused:
                run = handoff.prepare(paused, args.account)
        if not args.foreground:
            engine.spawn_monitor(run.spec.id)
            accepted: dict[str, object] = {
                "ok": True,
                "id": run.spec.id,
                "phase": run.phase,
                "notification_mode": agent.notification_mode(run),
            }
            if run.race_accounts:
                accepted["accounts"] = run.race_accounts
            else:
                accepted["account"] = run.account
            return accepted
        run = engine.watch(run.spec.id)
    elif args.command == "watch":
        run = engine.watch(args.id)
    else:
        run = Run.load(args.id)
    if args.command == "pause":
        if run.phase not in {"running", "saving"} or not run.spec.checkpoint:
            raise Problem("not_pausable", "Pause requires a running checkpoint-capable trainer.")
        (run.folder / STOP).touch()
        return {"ok": True, "id": run.spec.id, "save_requested": True}
    if args.command == "logs":
        return read_logs(run, args)
    return job_result(run, args)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="colabmgr", description=__doc__)
    cli.add_argument("--version", action="version", version=version("colabmanager"))
    commands = cli.add_subparsers(required=True, dest="command")
    overview = commands.add_parser("status", help="Inspect accounts without allocating a runtime")
    overview.add_argument("--account")
    overview.add_argument("--with-lab", action="store_true")
    overview.add_argument("--json", action="store_true")
    overview.set_defaults(handler=status.overview)
    account = commands.add_parser("account", help="Manage local Google account aliases")
    account.set_defaults(handler=account_command)
    actions = account.add_subparsers(required=True, dest="action")
    remove = actions.add_parser("remove", help="Forget a local login without touching VMs")
    remove.add_argument("alias")
    remove.add_argument("--json", action="store_true")
    for name in ("add", "login", "list"):
        action = actions.add_parser(name)
        if name != "list":
            action.add_argument("aliases", nargs="+", metavar="ALIAS")
        action.add_argument("--json", action="store_true")
    for name, help_text in {
        "validate": "Check an experiment manifest offline",
        "submit": "Start a new dedicated Colab experiment",
        "queue": "List local Colab jobs in per-account order, including the active owner",
        "notifications": "Read or change chat notifications without restarting a job",
        "cancel": "Cancel a waiting or allocating experiment without stopping active training",
        "watch": "Resume monitoring an existing run in the foreground",
        "wait": "Observe one or more jobs without taking over their monitors",
        "inbox": "List runs needing agent or user action",
        "job": "Read the current run record and GPUOps handoff",
        "history": "List local runs, newest first",
        "logs": "Read bounded output for the current execution",
        "pause": "Request a cooperative save and exit",
        "plan": "Inspect authorized destinations for a saved pause without allocating",
        "resume": "Resume a released checkpoint on a chosen account or the fallback lab",
    }.items():
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--json", action="store_true")
        if name in {"validate", "submit"}:
            cmd.add_argument("manifest", type=Path)
            cmd.add_argument("--gpu", help="Exact GPU or ordered choices, e.g. G4,A100")
            cmd.add_argument(
                "--wait", help="Queue duration, e.g. 30m, 6h (GPU default), 0 to disable"
            )
        elif name in {"history", "inbox", "queue"}:
            cmd.add_argument("--account")
            if name != "queue":
                cmd.add_argument("--project")
                cmd.add_argument("--status", choices=get_args(Phase), metavar="PHASE")
                cmd.add_argument("--since", help="Updated within this duration, e.g. 12h or 7d")
            if name == "inbox":
                cmd.add_argument("--with-lab", action="store_true", help="Also query GPUOps")
        elif name == "wait":
            cmd.add_argument("ids", nargs="+", metavar="ID")
            cmd.add_argument("--until", choices=("action", "terminal"), default="action")
            cmd.add_argument("--timeout", help="Observer deadline, e.g. 30m. 0 reads locally once")
        else:
            cmd.add_argument("id")
        if name == "job":
            cmd.add_argument("--brief", action="store_true", help="Omit full run and queue details")
        if name == "submit":
            accounts_group = cmd.add_mutually_exclusive_group(required=True)
            accounts_group.add_argument("--account")
            accounts_group.add_argument(
                "--race",
                nargs="+",
                metavar="ALIAS",
                help="Request GPUs concurrently and run once on the first successful account",
            )
            cmd.add_argument(
                "--alternates",
                nargs="+",
                default=[],
                metavar="ALIAS",
                help="Authorize agent handoff to these accounts before the lab",
            )
            notices = cmd.add_mutually_exclusive_group()
            notices.add_argument(
                "--notify",
                dest="notification_mode",
                action="store_const",
                const="all",
                help="Send Codex alerts and GPU launch notices",
            )
            notices.add_argument(
                "--notify-alerts",
                dest="notification_mode",
                action="store_const",
                const="alerts",
                help="Notify Codex on warnings, pauses, timeouts and failures only",
            )
            notices.add_argument(
                "--no-notify",
                dest="notification_mode",
                action="store_const",
                const="off",
                help="Monitor silently and retain all local status and warnings (default)",
            )
            cmd.set_defaults(notification_mode="off")
            cmd.add_argument("--run-id", help="Override the experiment ID for a new run")
        if name == "notifications":
            cmd.add_argument("mode", nargs="?", choices=get_args(agent.NotificationMode))
        if name == "resume":
            target = cmd.add_mutually_exclusive_group(required=True)
            target.add_argument("--account", help="A ready alias reported by plan")
            target.add_argument("--lab", action="store_true", help="Use the planned GPUOps host")
        if name in {"submit", "resume"}:
            cmd.add_argument("--foreground", action="store_true")
        if name == "logs":
            cmd.add_argument("--colab", action="store_true", help="Read the original Colab log")
            cmd.add_argument("--tail-bytes", type=int, help="Bound the returned console tail")
            cmd.add_argument("--offset", type=int, help="Read after this Colab session byte offset")
        cmd.set_defaults(handler=run_command)
    return cli


def main() -> int:
    os.umask(0o077)
    os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "30")
    # The monitor owns retry timing so it can honor cancellation and the queue deadline.
    os.environ.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
    args = parser().parse_args()
    try:
        result = args.handler(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        error = problem(exc)
        result = {"ok": False, "error": error.code, "message": str(error)}
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
    if args.command == "wait" and result.get("error") == "wait_timeout":
        return 124
    return 0 if result["ok"] else 1
