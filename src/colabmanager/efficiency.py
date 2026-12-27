"""Estimate Colab costs and compare like-for-like training progress from saved runs."""

from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime
from statistics import median
from typing import Any

from pydantic import ValidationError

from .jobs import Experiment, Run, SessionSummary
from .measurements import TRAINING
from .progress import Sample

type Session = SessionSummary | Run
type Row = dict[str, Any]
WORKLOAD = ("project", "script", "purpose", "variant")
METRICS = {"cost": "cu_per_1k_steps", "time": "seconds_per_1k_steps"}


def sessions(run: Run) -> Iterator[tuple[str | None, Session]]:
    """Each handoff starts a fresh clock. Never infer a fallback from the primary model."""
    only = None if run.spec.fallback_gpus else run.spec.hardware
    for prior in run.previous:
        yield prior.hardware or only, prior
    assigned = run.endpoint and run.failure != "hardware_mismatch"
    yield (run.allocation.target or only) if assigned else None, run


def _training(session: Session) -> tuple[int | None, float | None]:
    first = session.measurements.first_training
    last = session.measurements.last_training
    if first is None:
        # Older controllers recorded the first and last report across all phases.
        try:
            first = Sample.model_validate(session.first_progress)
            last = Sample.model_validate(session.progress)
        except ValidationError:
            return None, None
    if (
        not last
        or first.phase not in TRAINING
        or (first.phase, first.total) != (last.phase, last.total)
    ):
        return None, None
    steps = last.current - first.current
    elapsed = last.elapsed_seconds - first.elapsed_seconds
    if steps <= 0 or elapsed <= 0:
        return None, None
    return steps, elapsed


def _runtime(session: Session, lost: bool) -> float | None:
    """Stop at the last observed sample on loss, never at the later discovery time."""
    start = session.milestones.get("staging")
    released = session.milestones.get("released")
    end = session.measurements.sampled_at
    if released and not lost:
        end = datetime.fromisoformat(released).timestamp()
    if not start or end is None:
        return None
    seconds = end - datetime.fromisoformat(start).timestamp()
    return seconds if seconds > 0 else None


def _session(hardware: str | None, session: Session) -> Row:
    meter = session.measurements
    if isinstance(session, Run):
        lost = meter.lost or session.phase == "lost" or session.error == "instance_lost"
        finished = session.released and (
            "running" in session.milestones or session.exit_code is not None or lost
        )
    else:
        lost = meter.lost or session.reason == "instance_lost"
        finished = True
    seconds = _runtime(session, lost)
    rate = meter.rate(session.usage) if hardware else None
    steps, elapsed = _training(session)
    per_1k = elapsed * 1000 / steps if elapsed and steps else None
    if meter.shared or (session.usage and session.usage.assignments > 1):
        uncertainty = "shared_account"
    elif rate is None:
        uncertainty = "rate_unknown"
    elif seconds is None:
        uncertainty = "duration_unknown"
    elif lost or not finished:
        uncertainty = "last_observation"
    else:
        uncertainty = "single_sample" if meter.rate_samples <= 1 else "sample_mean"
    return {
        "account": session.account,
        "hardware": hardware,
        "queue_seconds": session.waited_seconds,
        "runtime_seconds": seconds,
        "cu_per_hour": rate,
        "rate_samples": meter.rate_samples or int(rate is not None),
        "estimated_cu": rate * seconds / 3600 if rate and seconds else None,
        "uncertainty": uncertainty,
        "interrupted": lost if finished else None,
        "training_seconds": elapsed,
        "observed_steps": steps,
        "seconds_per_1k_steps": per_1k,
        "cu_per_1k_steps": per_1k * rate / 3600 if per_1k and rate else None,
    }


def _totals(rows: list[Row]) -> Row:
    """Sum only observed values and expose coverage instead of filling gaps with zero."""
    finished = [r["interrupted"] for r in rows if r["interrupted"] is not None]
    result: Row = {
        "sessions": len(rows),
        "finished_sessions": len(finished),
        "interruptions": sum(finished),
        "interruption_rate": sum(finished) / len(finished) if finished else None,
    }
    for key in ("estimated_cu", "training_seconds", "queue_seconds"):
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = sum(values) if values else None
        result[f"{key}_samples"] = len(values)
    return result


def cost(records: list[Run]) -> Row:
    jobs = []
    projects: dict[str, list[Row]] = defaultdict(list)
    for run in records:
        rows = [_session(model, session) for model, session in sessions(run)]
        jobs.append(
            {
                "id": run.spec.id,
                "project": run.spec.project,
                "status": run.phase,
                **_totals(rows),
                "details": rows,
            }
        )
        projects[run.spec.project].extend(rows)
    return {
        "ok": True,
        "scope": "colab",
        "total": _totals([row for rows in projects.values() for row in rows]),
        "projects": [{"project": name, **_totals(rows)} for name, rows in projects.items()],
        "jobs": jobs,
    }


def workload(spec: Experiment) -> tuple[Any, ...]:
    """Match declared settings, inputs and arguments, allowing declared seed changes."""
    args: list[str] = []
    for value in spec.args:
        if spec.seed is not None and value == f"--seed={spec.seed}":
            args.append("--seed=*")
        elif spec.seed is not None and args and args[-1] == "--seed" and value == str(spec.seed):
            args[-1] = "--seed=*"
        else:
            args.append(value)
    labels = tuple(getattr(spec, field) for field in WORKLOAD)
    return (*labels, tuple(spec.inputs), tuple(args))


def benchmark(records: list[Run]) -> Row:
    """Compare completed sessions in the same declared workload, across seeds."""
    grouped: dict[tuple[tuple[Any, ...], str], list[Row]] = defaultdict(list)
    for run in records:
        for model, session in sessions(run):
            if model is None:
                continue
            row = _session(model, session)
            if row["interrupted"] is not None:
                row["id"] = run.spec.id
                grouped[workload(run.spec), model].append(row)

    groups = []
    for (key, model), rows in grouped.items():
        group: Row = {
            **dict(zip(WORKLOAD, key[: len(WORKLOAD)], strict=True)),
            "hardware": model,
            "run_ids": list(dict.fromkeys(row["id"] for row in rows)),
            **_totals(rows),
        }
        for metric in METRICS.values():
            values = [row[metric] for row in rows if row[metric] is not None]
            group[metric] = median(values) if values else None
            group[f"{metric}_samples"] = len(values)
            group[f"{metric}_range"] = [min(values), max(values)] if len(values) > 1 else None
        groups.append(group)
    return {"ok": True, "scope": "colab", "groups": groups}
