"""Command-line entry point."""

import argparse
import json
import os
import sys
from importlib.metadata import version

from . import accounts, status
from .local import Problem, problem


def account_command(args: argparse.Namespace) -> dict[str, object]:
    if args.action == "list":
        return {"ok": True, "accounts": accounts.aliases()}
    renew = args.action == "login"
    for alias in args.aliases:
        if accounts.profile(alias).exists() != renew:
            action = "login" if not renew else "add"
            raise Problem("account_state", f"Use colabmgr account {action} {alias}.")
        print(f"\nGoogle Colab account · {alias}", file=sys.stderr)
        accounts.register(alias, accounts.authorize(), renew=renew)
        print(f"Saved {alias} in the system keyring.", file=sys.stderr)
    return {"ok": True, "accounts": args.aliases}


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="colabmgr", description=__doc__)
    cli.add_argument("--version", action="version", version=version("colabmanager"))
    commands = cli.add_subparsers(required=True, dest="command")
    overview = commands.add_parser("status", help="Inspect accounts without allocating a runtime")
    overview.add_argument("--account")
    overview.add_argument("--json", action="store_true")
    overview.set_defaults(handler=status.overview)
    account = commands.add_parser("account", help="Manage local Google account aliases")
    account.set_defaults(handler=account_command)
    actions = account.add_subparsers(required=True, dest="action")
    for name in ("add", "login", "list"):
        action = actions.add_parser(name)
        if name != "list":
            action.add_argument("aliases", nargs="+", metavar="ALIAS")
        action.add_argument("--json", action="store_true")
    return cli


def main() -> int:
    os.umask(0o077)
    os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "30")
    args = parser().parse_args()
    try:
        result = args.handler(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        error = problem(exc)
        result = {"ok": False, "error": error.code, "message": str(error)}
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
    return 0 if result["ok"] else 1
