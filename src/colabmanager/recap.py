"""Summarize declared experiment results without inferring a winner."""

import json
import math
from collections import Counter, defaultdict
from statistics import mean
from typing import Any

from . import gpuops
from .jobs import TERMINAL, Run
from .local import Problem

MAX_RESULT_BYTES = 64 * 1024
GROUP_FIELDS = ("project", "batch_id", "purpose", "variant")
type Row = dict[str, Any]


def _metric(data: bytes, name: str) -> tuple[str, int | float | None]:
    """Only a named finite scalar can leave the result file."""
    if len(data) > MAX_RESULT_BYTES:
        return "too_large", None
    try:
        document = json.loads(data)
    except (ValueError, RecursionError):
        return "invalid_json", None
    values = document.get("metrics", document) if isinstance(document, dict) else None
    if not isinstance(values, dict) or name not in values:
        return "missing", None
    value = values[name]
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return "ok", value
    except OverflowError:
        pass
    return "invalid_number", None


def _result(run: Run, lab: Row | None, metric: str | None, row: Row) -> None:
    """Check file provenance first. A lab handoff must never read an earlier Colab output."""
    name = run.spec.result_path
    if not name:
        row["result_status"] = "undeclared"
        return
    if row["observation_error"]:
        return
    if lab is not None:
        info = lab.get("result", {})
        if lab.get("result_path_reused"):
            row["result_status"] = "reused"
            return
        if not info or info.get("status") == "unavailable":
            row["observation_error"] = "result_unavailable"
            return
        if info.get("path") != gpuops.result_path(run):
            row["observation_error"] = "result_path_mismatch"
            return
        row["result_status"] = info["status"]
        if info["status"] != "updated":
            return
        size = info.get("size_bytes")
    else:
        if run.phase not in TERMINAL:
            row["result_status"] = "pending"
            return
        path = run.artifacts / name
        size = path.stat().st_size if path.is_file() else None
        row["result_status"] = "present" if size is not None else "missing"

    if metric is None or row["status"] != "succeeded":
        return
    if size is None:
        row["metric_status"] = "no_file"
        return
    if size > MAX_RESULT_BYTES:
        row["metric_status"] = "too_large"
        return
    if lab is not None:
        data = gpuops.read_result(run, MAX_RESULT_BYTES + 1)
    else:
        with path.open("rb") as stream:
            data = stream.read(MAX_RESULT_BYTES + 1)
    row["metric_status"], value = _metric(data, metric)
    if value is not None:
        row["value"] = value


def _job(run: Run, lab: Row | None, metric: str | None) -> Row:
    row: Row = {
        **run.spec.model_dump(include={"id", *GROUP_FIELDS, "seed"}),
        "status": run.phase,
        "exit_code": run.exit_code,
        "observation_error": None,
        "result_status": "unavailable",
        "metric_status": "not_requested" if metric is None else "not_evaluated",
    }
    if lab is not None:
        row.update(
            server_id=lab["server_id"],
            lab_run_id=lab["run_id"],
            status=lab["status"] or run.phase,
            exit_code=lab.get("exit_code"),
            observation_error=lab["observation_error"],
        )
        if not lab["status"] and not row["observation_error"]:
            row["observation_error"] = "gpuops_unavailable"
    try:
        _result(run, lab, metric, row)
    except (OSError, Problem) as exc:
        row["observation_error"] = exc.code if isinstance(exc, Problem) else "result_unavailable"
    return row


def _groups(rows: list[Row]) -> list[Row]:
    """Summarize independent seeds within a single declared experimental setting."""
    by_setting: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for row in rows:
        if "value" not in row:
            continue
        key = tuple(row[field] for field in GROUP_FIELDS)
        if row["seed"] is None or not all(value and value.strip() for value in key):
            row["comparison"] = "missing_metadata"
            continue
        by_setting[key].append(row)

    groups = []
    for key, jobs in by_setting.items():
        counts = Counter(job["seed"] for job in jobs)
        unique = [job for job in jobs if counts[job["seed"]] == 1]
        for job in jobs:
            if counts[job["seed"]] > 1:
                job["comparison"] = "duplicate_seed"
            else:
                job["comparison"] = "included" if len(unique) > 1 else "single_seed"
        if len(unique) < 2:
            continue
        values = [job["value"] for job in unique]
        groups.append(
            {
                **dict(zip(GROUP_FIELDS, key, strict=True)),
                "n": len(values),
                "seeds": sorted(job["seed"] for job in unique),
                "mean": mean(values),
                "min": min(values),
                "max": max(values),
            }
        )
    return groups


def recap(records: list[Run], *, metric: str | None = None) -> dict[str, Any]:
    """Return per-run execution, artifact and metric evidence for the selected records."""
    lab = [run for run in records if run.phase == "lab_submitted"]
    snapshots = gpuops.observe_jobs(lab, 5, with_results=True) if lab else {}
    rows = [_job(run, snapshots.get(run.spec.id), metric) for run in records]
    ok = not any(row["observation_error"] for row in rows)
    return {
        "ok": ok,
        "error": None if ok else "observation_error",
        "counts": dict(Counter(row["status"] for row in rows)),
        "metric": metric,
        "groups": _groups(rows),
        "jobs": rows,
    }
