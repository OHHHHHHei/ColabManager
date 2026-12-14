"""Read-only snapshots. Failure on one account must not hide another."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .accounts import aliases
from .colab import Colab
from .local import problem, timestamp


def snapshot(alias: str) -> dict[str, Any]:
    errors: dict[str, str] = {}
    row: dict[str, Any] = {
        "account": alias,
        "sampled_at": timestamp(),
        "usage": None,
        "budget_minutes": None,
        "instances": None,
        "errors": errors,
    }
    try:
        api = Colab(alias)
    except Exception as exc:
        errors["auth"] = problem(exc).code
        return row
    try:
        usage = api.usage()
        row["usage"] = usage.model_dump()
        row["budget_minutes"] = usage.minutes()
        if usage.eligible_gpus is None:
            errors["eligibility"] = "not_reported"
    except Exception as exc:
        errors["usage"] = problem(exc).code
    try:
        row["instances"] = [
            {"endpoint": vm.endpoint, "hardware": vm.hardware} for vm in api.instances().values()
        ]
    except Exception as exc:
        errors["instances"] = problem(exc).code
    finally:
        api.session.close()
    return row


def overview(args: Any) -> dict[str, Any]:
    selected = [args.account] if args.account else aliases()
    with ThreadPoolExecutor(max_workers=6) as workers:
        rows = list(workers.map(snapshot, selected))
    return {"ok": all(not row["errors"] for row in rows), "accounts": rows}
