"""Order-invariant single-pass moment accumulation and parallel batch merge."""

from __future__ import annotations

import math
from typing import Iterable

from charter_route_calib.airroute_event_intake.contracts import (
    EventKind,
    MissingnessState,
    NormalizedCharterEvent,
)
from charter_route_calib.fulfillment_moments_agg.contracts import (
    CorridorMomentReport,
    MomentState,
    MomentsError,
)


class RunningMomentAccumulator:
    """Shift-anchored online first/second moment accumulator resistant to high-offset cancellation."""

    def __init__(self) -> None:
        self._count: int = 0
        self._origin: float = 0.0
        self._shifted_mean: float = 0.0
        self._m2: float = 0.0
        self._min_val: float | None = None
        self._max_val: float | None = None
        self._weight_sum: float = 0.0
        self._weighted_shifted_mean: float = 0.0
        self._weighted_m2: float = 0.0

    @property
    def count(self) -> int:
        return self._count

    def copy(self) -> "RunningMomentAccumulator":
        clone = RunningMomentAccumulator()
        clone._count = self._count
        clone._origin = self._origin
        clone._shifted_mean = self._shifted_mean
        clone._m2 = self._m2
        clone._min_val = self._min_val
        clone._max_val = self._max_val
        clone._weight_sum = self._weight_sum
        clone._weighted_shifted_mean = self._weighted_shifted_mean
        clone._weighted_m2 = self._weighted_m2
        return clone

    def update(self, value: float, weight: float = 1.0) -> None:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            raise MomentsError(f"value must be finite numeric, got {value!r}")
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not math.isfinite(float(weight)):
            raise MomentsError(f"weight must be finite numeric, got {weight!r}")
        x = float(value)
        w = float(weight)
        if w <= 0.0:
            raise MomentsError("weight must be strictly positive")

        if self._count == 0:
            self._origin = x
            self._count = 1
            self._shifted_mean = 0.0
            self._m2 = 0.0
            self._min_val = x
            self._max_val = x
            self._weight_sum = w
            self._weighted_shifted_mean = 0.0
            self._weighted_m2 = 0.0
            return

        u = x - self._origin
        self._count += 1
        delta = u - self._shifted_mean
        self._shifted_mean += delta / self._count
        delta2 = u - self._shifted_mean
        self._m2 += delta * delta2

        if self._min_val is None or x < self._min_val:
            self._min_val = x
        if self._max_val is None or x > self._max_val:
            self._max_val = x

        new_w_sum = self._weight_sum + w
        w_delta = u - self._weighted_shifted_mean
        self._weighted_shifted_mean += (w / new_w_sum) * w_delta
        self._weighted_m2 += w * w_delta * (u - self._weighted_shifted_mean)
        self._weight_sum = new_w_sum

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def snapshot(self) -> MomentState:
        if self._count == 0:
            return MomentState()
        return MomentState(
            count=self._count,
            mean=self._origin + self._shifted_mean,
            m2=max(0.0, self._m2),
            min_value=self._min_val,
            max_value=self._max_val,
            weight_sum=self._weight_sum,
            weighted_mean=self._origin + self._weighted_shifted_mean,
            weighted_m2=max(0.0, self._weighted_m2),
        )

    @classmethod
    def from_values(cls, values: Iterable[float]) -> "RunningMomentAccumulator":
        acc = cls()
        acc.update_many(values)
        return acc


def merge_accumulators(
    left: RunningMomentAccumulator, right: RunningMomentAccumulator
) -> RunningMomentAccumulator:
    """Combine two independent accumulators with exact parallel second-moment preservation."""
    if left.count == 0:
        return right.copy()
    if right.count == 0:
        return left.copy()

    merged = RunningMomentAccumulator()
    n_a = left._count
    n_b = right._count
    n_total = n_a + n_b

    origin = left._origin
    offset_diff = right._origin - origin
    u_a = left._shifted_mean
    u_b = right._shifted_mean + offset_diff
    delta = u_b - u_a

    merged._origin = origin
    merged._count = n_total
    merged._shifted_mean = u_a + delta * (n_b / n_total)
    merged._m2 = left._m2 + right._m2 + (delta * delta) * (n_a * n_b / n_total)
    merged._min_val = min(left._min_val, right._min_val) if (left._min_val is not None and right._min_val is not None) else (left._min_val or right._min_val)
    merged._max_val = max(left._max_val, right._max_val) if (left._max_val is not None and right._max_val is not None) else (left._max_val or right._max_val)

    w_a = left._weight_sum
    w_b = right._weight_sum
    w_total = w_a + w_b
    wu_a = left._weighted_shifted_mean
    wu_b = right._weighted_shifted_mean + offset_diff
    w_delta = wu_b - wu_a
    merged._weight_sum = w_total
    merged._weighted_shifted_mean = wu_a + w_delta * (w_b / w_total)
    merged._weighted_m2 = left._weighted_m2 + right._weighted_m2 + (w_delta * w_delta) * (w_a * w_b / w_total)
    return merged


def merge_many_accumulators(accumulators: Iterable[RunningMomentAccumulator]) -> RunningMomentAccumulator:
    combined = RunningMomentAccumulator()
    for acc in accumulators:
        combined = merge_accumulators(combined, acc)
    return combined


class _BucketState:
    def __init__(self) -> None:
        self.event_count: int = 0
        self.fulfillment = RunningMomentAccumulator()
        self.delay = RunningMomentAccumulator()
        self.features: dict[str, RunningMomentAccumulator] = {}

    def observe(self, event: NormalizedCharterEvent) -> None:
        self.event_count += 1
        if event.event_kind == EventKind.RECEIPT and event.on_time is not None:
            self.fulfillment.update(1.0 if event.on_time else 0.0)
            if event.delay_minutes is not None:
                self.delay.update(event.delay_minutes)
        for name, measurement in event.features.items():
            if measurement.state == MissingnessState.OBSERVED and measurement.value is not None:
                acc = self.features.setdefault(name, RunningMomentAccumulator())
                acc.update(measurement.value)

    def merge_from(self, other: "_BucketState") -> None:
        self.event_count += other.event_count
        self.fulfillment = merge_accumulators(self.fulfillment, other.fulfillment)
        self.delay = merge_accumulators(self.delay, other.delay)
        for name, acc in other.features.items():
            existing = self.features.get(name)
            if existing is None:
                self.features[name] = acc.copy()
            else:
                self.features[name] = merge_accumulators(existing, acc)


class FulfillmentMomentsService:
    """Maintains corridor and carrier-corridor running moments with merge and rebuild support."""

    def __init__(self) -> None:
        self._corridors: dict[str, _BucketState] = {}
        self._carrier_lanes: dict[tuple[str, str], _BucketState] = {}

    def clear(self) -> None:
        self._corridors.clear()
        self._carrier_lanes.clear()

    def ingest_event(self, event: NormalizedCharterEvent) -> None:
        if event.event_kind == EventKind.WITHDRAWAL:
            return
        corridor_bucket = self._corridors.setdefault(event.corridor_id, _BucketState())
        corridor_bucket.observe(event)
        lane_key = (event.corridor_id, event.carrier_id)
        lane_bucket = self._carrier_lanes.setdefault(lane_key, _BucketState())
        lane_bucket.observe(event)

    def ingest_events(self, events: Iterable[NormalizedCharterEvent]) -> int:
        processed = 0
        for event in events:
            if event.event_kind != EventKind.WITHDRAWAL:
                self.ingest_event(event)
                processed += 1
        return processed

    def recompute_from_events(self, events: Iterable[NormalizedCharterEvent]) -> int:
        self.clear()
        return self.ingest_events(events)

    def merge_from(self, other: "FulfillmentMomentsService") -> None:
        for corridor_id, bucket in other._corridors.items():
            target = self._corridors.setdefault(corridor_id, _BucketState())
            target.merge_from(bucket)
        for lane_key, bucket in other._carrier_lanes.items():
            target = self._carrier_lanes.setdefault(lane_key, _BucketState())
            target.merge_from(bucket)

    def get_corridor_report(
        self, corridor_id: str, carrier_id: str | None = None
    ) -> CorridorMomentReport:
        cid = corridor_id.upper()
        if carrier_id is not None:
            carrier = carrier_id.upper()
            bucket = self._carrier_lanes.get((cid, carrier))
        else:
            carrier = None
            bucket = self._corridors.get(cid)
        if bucket is None:
            return CorridorMomentReport(
                corridor_id=cid,
                carrier_id=carrier,
                fulfillment_moments=MomentState(),
                delay_moments=MomentState(),
                feature_moments={},
                event_count=0,
            )
        return CorridorMomentReport(
            corridor_id=cid,
            carrier_id=carrier,
            fulfillment_moments=bucket.fulfillment.snapshot(),
            delay_moments=bucket.delay.snapshot(),
            feature_moments={k: v.snapshot() for k, v in bucket.features.items()},
            event_count=bucket.event_count,
        )

    def list_corridor_reports(self) -> list[CorridorMomentReport]:
        return [self.get_corridor_report(cid) for cid in sorted(self._corridors)]
