"""A batch groups existing experiment IDs. Scheduling stays with the individual monitors."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import accounts, engine
from .jobs import Experiment, Run, reservations, run_dir, runs, uncertain_requests
from .local import Problem, identifier, problem


def summaries(records: list[Run]) -> list[dict[str, Any]]:
    groups: dict[str, list[Run]] = defaultdict(list)
    for run in records:
        if run.spec.batch_id:
            groups[run.spec.batch_id].append(run)
    return [
        {
            "id": name,
            "projects": sorted({r.spec.project for r in group}),
            "run_ids": [r.spec.id for r in group],
            "phases": dict(Counter(r.phase for r in group)),
        }
        for name, group in groups.items()
    ]


def submit(
    batch_id: str, manifests: list[Path], aliases: list[str], *, wait: int | None, dry_run: bool
) -> dict[str, Any]:
    """Validate the group before starting any member. Report partial acceptance explicitly."""
    identifier(batch_id)
    if len(aliases) == 1:
        aliases = aliases * len(manifests)
    if len(aliases) != len(manifests):
        raise Problem("account_count", "Choose one alias for all jobs or one per manifest.")

    jobs = []
    seen: set[str] = set()
    records = runs()
    busy = set(reservations(records))
    uncertain = uncertain_requests(records)
    for path, alias in zip(manifests, aliases, strict=True):
        spec = Experiment.read(path, wait=wait)
        if spec.batch_id and spec.batch_id != batch_id:
            raise Problem("batch_mismatch", f"{spec.id} already names another batch.")
        if spec.id in seen or run_dir(spec.id).exists():
            raise Problem("run_exists", f"Use a fresh experiment ID for {spec.id}.")
        registered = accounts.profile(alias).exists()
        if not registered and not dry_run:
            raise Problem("unknown_account", f"Register {alias} before submitting.")
        if alias in busy and not spec.wait_limit:
            raise Problem(
                "account_busy", f"Set --wait for jobs queued behind other work on {alias}."
            )
        seen.add(spec.id)
        busy.add(alias)
        jobs.append(
            {"id": spec.id, "account": alias, "targets": spec.targets, "registered": registered}
        )
        if alias in uncertain:
            jobs[-1]["uncertain_run_ids"] = uncertain[alias]

    result: dict[str, Any] = {"ok": True, "batch_id": batch_id, "dry_run": dry_run, "jobs": jobs}
    if dry_run:
        return result
    for index, (path, alias) in enumerate(zip(manifests, aliases, strict=True)):
        try:
            run = Run.prepare(path.resolve(), alias, batch_id=batch_id, wait=wait)
            jobs[index]["phase"] = run.phase
            engine.spawn_monitor(run.spec.id)
        except Exception as exc:
            result.update(
                ok=False,
                error=problem(exc).code,
                failed_id=jobs[index]["id"],
                not_started=[job["id"] for job in jobs[index + 1 :]],
            )
            break
    return result
