"""Data contracts for charter exposure streams, late receipts, and missingness states."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MissingnessState(str, Enum):
    OBSERVED = "observed"
    MISSING_NOT_MEASURED = "missing_not_measured"
    SENSOR_STUCK_SENTINEL = "sensor_stuck_sentinel"


class EventKind(str, Enum):
    EXPOSURE = "exposure"
    RECEIPT = "receipt"
    WITHDRAWAL = "withdrawal"


class IntakeValidationError(ValueError):
    """Raised when an incoming charter event violates structural or causal rules."""


@dataclass(frozen=True)
class FeatureMeasurement:
    name: str
    value: float | None
    state: MissingnessState
    source_unit: str
    canonical_unit: str
    raw_token: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "state": self.state.value,
            "source_unit": self.source_unit,
            "canonical_unit": self.canonical_unit,
            "raw_token": self.raw_token,
        }


@dataclass(frozen=True)
class NormalizedCharterEvent:
    event_id: str
    corridor_id: str
    carrier_id: str
    slot_position: int
    event_kind: EventKind
    event_ts_utc: float
    arrival_ts_utc: float
    is_late_arrival: bool
    on_time: bool | None
    delay_minutes: float | None
    features: dict[str, FeatureMeasurement] = field(default_factory=dict)
    target_event_id: str | None = None
    source_tz: str = "UTC"
    raw_logit: float | None = None
    withdrawal_reason: str = ""

    def observed_feature_map(self) -> dict[str, float]:
        return {
            name: float(m.value)
            for name, m in self.features.items()
            if m.state == MissingnessState.OBSERVED and m.value is not None
        }

    def missingness_summary(self) -> dict[str, int]:
        counts = {
            MissingnessState.OBSERVED.value: 0,
            MissingnessState.MISSING_NOT_MEASURED.value: 0,
            MissingnessState.SENSOR_STUCK_SENTINEL.value: 0,
        }
        for measurement in self.features.values():
            counts[measurement.state.value] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "corridor_id": self.corridor_id,
            "carrier_id": self.carrier_id,
            "slot_position": self.slot_position,
            "event_kind": self.event_kind.value,
            "event_ts_utc": self.event_ts_utc,
            "arrival_ts_utc": self.arrival_ts_utc,
            "is_late_arrival": self.is_late_arrival,
            "on_time": self.on_time,
            "delay_minutes": self.delay_minutes,
            "features": {k: v.to_dict() for k, v in self.features.items()},
            "target_event_id": self.target_event_id,
            "source_tz": self.source_tz,
            "raw_logit": self.raw_logit,
            "withdrawal_reason": self.withdrawal_reason,
        }


@dataclass(frozen=True)
class IntakeBatchResult:
    accepted: list[NormalizedCharterEvent]
    quarantined: list[dict[str, Any]]
    withdrawals: list[NormalizedCharterEvent]
    late_count: int
    sentinel_hits: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "withdrawal_count": len(self.withdrawals),
            "late_count": self.late_count,
            "sentinel_hits": self.sentinel_hits,
            "quarantined": list(self.quarantined),
        }
