"""Contracts for sliding-window fulfillment distribution drift monitoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DriftMonitorError(ValueError):
    """Raised when drift evaluation receives invalid time window parameters."""


class DriftSeverity(str, Enum):
    NORMAL = "normal"
    WARN = "warn"
    ALERT = "alert"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True)
class BucketSummary:
    bucket_index: int
    start_ts: float
    end_ts: float
    receipt_count: int
    ontime_count: int
    ontime_rate: float | None
    mean_delay_min: float
    is_empty: bool
    is_degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_index": self.bucket_index,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "receipt_count": self.receipt_count,
            "ontime_count": self.ontime_count,
            "ontime_rate": self.ontime_rate,
            "mean_delay_min": self.mean_delay_min,
            "is_empty": self.is_empty,
            "is_degenerate": self.is_degenerate,
        }


@dataclass(frozen=True)
class CorridorDriftReport:
    corridor_id: str
    policy_version: int
    revision_epoch: int
    as_of_ts_utc: float
    window_receipt_count: int
    active_ontime_rate: float | None
    baseline_ontime_rate: float | None
    distribution_divergence: float
    mean_shift_z: float
    severity: DriftSeverity
    degenerate_bucket_count: int
    empty_bucket_count: int
    baseline_available: bool
    causal_mode: bool
    buckets: list[BucketSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "policy_version": self.policy_version,
            "revision_epoch": self.revision_epoch,
            "as_of_ts_utc": self.as_of_ts_utc,
            "window_receipt_count": self.window_receipt_count,
            "active_ontime_rate": self.active_ontime_rate,
            "baseline_ontime_rate": self.baseline_ontime_rate,
            "distribution_divergence": self.distribution_divergence,
            "mean_shift_z": self.mean_shift_z,
            "severity": self.severity.value,
            "degenerate_bucket_count": self.degenerate_bucket_count,
            "empty_bucket_count": self.empty_bucket_count,
            "baseline_available": self.baseline_available,
            "causal_mode": self.causal_mode,
            "buckets": [b.to_dict() for b in self.buckets],
        }
