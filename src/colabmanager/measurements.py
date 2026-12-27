"""Small per-session measurements retained across checkpoint handoffs."""

import time

from pydantic import BaseModel

from .colab import Usage
from .progress import Sample

TRAINING = {"train", "training", "fit"}


class Measurements(BaseModel):
    """Retain aggregate observations rather than a history of monitor polls."""

    sampled_at: float | None = None
    rate_samples: int = 0
    mean_rate: float = 0
    shared: bool = False
    lost: bool = False
    first_training: Sample | None = None
    last_training: Sample | None = None

    def observe_usage(self, usage: Usage) -> None:
        self.sampled_at = time.time()
        if usage.assignments > 1:
            self.shared = True
        if usage.assignments == 1 and usage.cu_per_hour > 0:
            self.rate_samples += 1
            self.mean_rate += (usage.cu_per_hour - self.mean_rate) / self.rate_samples

    def rate(self, usage: Usage | None) -> float | None:
        """A legacy session can have just the final account sample."""
        if self.shared or (usage and usage.assignments > 1):
            return None
        if self.rate_samples:
            return self.mean_rate
        if usage and usage.assignments == 1 and usage.cu_per_hour > 0:
            return usage.cu_per_hour
        return None

    def observe_training(self, samples: list[Sample]) -> None:
        # A rolling log can repeat earlier reports and end with validation output.
        for sample in samples:
            if sample.phase not in TRAINING:
                continue
            if self.first_training is None:
                self.first_training = sample
            if self.last_training is None or sample.current > self.last_training.current:
                self.last_training = sample
