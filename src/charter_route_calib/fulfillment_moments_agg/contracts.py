"""Contracts for single-pass fulfillment and delay moment statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


class MomentsError(ValueError):
    """Raised when non-finite values or negative weights enter moment updates."""


@dataclass(frozen=True)
class MomentState:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_value: float | None = None
    max_value: float | None = None
    weight_sum: float = 0.0
    weighted_mean: float = 0.0
    weighted_m2: float = 0.0

    @property
    def population_variance(self) -> float:
        if self.count <= 0:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def sample_variance(self) -> float:
        if self.count <= 1:
            return 0.0
        return max(0.0, self.m2 / (self.count - 1))

    @property
    def std_dev(self) -> float:
        return math.sqrt(self.population_variance)

    @property
    def sample_std_dev(self) -> float:
        return math.sqrt(self.sample_variance)

    @property
    def weighted_variance(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return max(0.0, self.weighted_m2 / self.weight_sum)

    def is_constant(self, tol: float = 1e-12) -> bool:
        return self.count > 0 and self.population_variance <= tol * tol

    def safe_zscore(self, value: float, tol: float = 1e-12) -> float:
        if not math.isfinite(value):
            raise MomentsError("cannot compute z-score for non-finite value")
        if self.count <= 1 or self.std_dev <= tol:
            return 0.0
        return (value - self.mean) / self.std_dev

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "population_variance": self.population_variance,
            "sample_variance": self.sample_variance,
            "std_dev": self.std_dev,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "weight_sum": self.weight_sum,
            "weighted_mean": self.weighted_mean,
            "weighted_variance": self.weighted_variance,
        }


@dataclass(frozen=True)
class CorridorMomentReport:
    corridor_id: str
    carrier_id: str | None
    fulfillment_moments: MomentState
    delay_moments: MomentState
    feature_moments: dict[str, MomentState] = field(default_factory=dict)
    event_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "carrier_id": self.carrier_id,
            "event_count": self.event_count,
            "fulfillment_moments": self.fulfillment_moments.to_dict(),
            "delay_moments": self.delay_moments.to_dict(),
            "feature_moments": {k: v.to_dict() for k, v in sorted(self.feature_moments.items())},
        }
