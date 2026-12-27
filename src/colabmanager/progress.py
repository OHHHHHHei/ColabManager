"""Interpret progress reported by a trainer using GPUOps' stdout convention."""

import json
import time
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

PREFIX = "GPUOPS_PROGRESS "


class Sample(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, strict=True)
    phase: str
    current: int = Field(ge=0)
    total: int | None = Field(gt=0)
    elapsed_seconds: float = Field(ge=0)
    timestamp: float


def reports(tail: str) -> Iterator[Sample]:
    for line in tail.splitlines():
        if not line.startswith(PREFIX):
            continue
        try:
            yield Sample.model_validate(json.loads(line[len(PREFIX) :]))
        except (ValueError, ValidationError):
            continue


def progress(tail: str | list[Sample]) -> dict[str, Any] | None:
    previous: Sample | None = None
    latest: Sample | None = None
    for current in reports(tail) if isinstance(tail, str) else tail:
        if latest and (current.phase, current.total) == (latest.phase, latest.total):
            if (
                current.current > latest.current
                and current.elapsed_seconds > latest.elapsed_seconds
            ):
                previous = latest
            elif (
                current.current < latest.current or current.elapsed_seconds < latest.elapsed_seconds
            ):
                previous = None
        else:
            previous = None
        latest = current
    if not latest:
        return None
    eta = None
    if (
        previous
        and latest.total
        and latest.total > latest.current
        and -5 <= time.time() - latest.timestamp <= 600
    ):
        elapsed = latest.elapsed_seconds - previous.elapsed_seconds
        eta = (latest.total - latest.current) * elapsed / (latest.current - previous.current)
    return {**latest.model_dump(), "phase_eta_seconds": eta}
