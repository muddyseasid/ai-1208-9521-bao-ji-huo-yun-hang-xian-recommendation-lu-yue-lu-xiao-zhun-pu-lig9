"""Causal sliding-window fulfillment drift monitor with degenerate-bucket protection."""

from __future__ import annotations

import math
import time
from typing import Iterable, Sequence

from charter_route_calib.airroute_event_intake.contracts import (
    EventKind,
    NormalizedCharterEvent,
)
from charter_route_calib.charter_policy_sqlite import (
    CharterPolicyStore,
    DriftBaselineRecord,
    PolicySnapshot,
)
from charter_route_calib.corridor_drift_monitor.contracts import (
    BucketSummary,
    CorridorDriftReport,
    DriftMonitorError,
    DriftSeverity,
)
from charter_route_calib.fulfillment_moments_agg import RunningMomentAccumulator


def _outcome_histogram(receipts: Sequence[NormalizedCharterEvent], alpha: float) -> list[float]:
    smooth = max(1e-6, float(alpha))
    counts = [smooth, smooth, smooth]
    for event in receipts:
        if event.on_time:
            counts[0] += 1.0
        else:
            delay = event.delay_minutes if event.delay_minutes is not None else 45.0
            if delay <= 60.0:
                counts[1] += 1.0
            else:
                counts[2] += 1.0
    total = sum(counts)
    return [c / total for c in counts]


def compute_smoothed_divergence(dist_a: Sequence[float], dist_b: Sequence[float]) -> float:
    """Symmetric bounded distribution divergence safe against zero-mass bins."""
    if len(dist_a) != len(dist_b) or not dist_a:
        return 0.0
    eps = 1e-12
    pa = [max(eps, float(x)) for x in dist_a]
    pb = [max(eps, float(x)) for x in dist_b]
    sa = sum(pa)
    sb = sum(pb)
    pa = [x / sa for x in pa]
    pb = [x / sb for x in pb]
    mid = [0.5 * (a + b) for a, b in zip(pa, pb)]
    div_a = sum(a * math.log(a / m) for a, m in zip(pa, mid))
    div_b = sum(b * math.log(b / m) for b, m in zip(pb, mid))
    return max(0.0, 0.5 * (div_a + div_b))


class CorridorDriftMonitorService:
    """Monitors seasonal corridor fulfillment drift with version-scoped baseline isolation."""

    def __init__(self, policy_store: CharterPolicyStore) -> None:
        self._store = policy_store
        self._bound_stamp: tuple[int, int] | None = None
        self._active_policy: PolicySnapshot | None = None
        self._report_cache: dict[tuple[str, int, bool], CorridorDriftReport] = {}
        self._cache_invalidations: int = 0

    @property
    def bound_version(self) -> int | None:
        return None if self._bound_stamp is None else self._bound_stamp[0]

    @property
    def cache_invalidations(self) -> int:
        return self._cache_invalidations

    def _sync_policy(self) -> PolicySnapshot:
        stamp = self._store.get_state_stamp()
        if self._bound_stamp != stamp or self._active_policy is None:
            if self._bound_stamp is not None:
                self._cache_invalidations += 1
            self._active_policy = self._store.get_active_policy()
            self._bound_stamp = stamp
            self._report_cache.clear()
        return self._active_policy

    def _filter_receipts(
        self,
        corridor_id: str,
        events: Iterable[NormalizedCharterEvent],
        as_of_ts_utc: float | None,
        window_start_ts: float | None,
        causal: bool,
    ) -> list[NormalizedCharterEvent]:
        cid = corridor_id.upper()
        selected: list[NormalizedCharterEvent] = []
        for event in events:
            if event.event_kind != EventKind.RECEIPT or event.on_time is None:
                continue
            if event.corridor_id != cid:
                continue
            if self._store.is_withdrawn(event.event_id):
                continue
            if as_of_ts_utc is not None:
                if event.event_ts_utc > as_of_ts_utc:
                    continue
                if causal and event.arrival_ts_utc > as_of_ts_utc:
                    continue
            if window_start_ts is not None and event.event_ts_utc < window_start_ts:
                continue
            selected.append(event)
        return sorted(selected, key=lambda e: (e.event_ts_utc, e.event_id))

    def build_and_store_baseline(
        self,
        corridor_id: str,
        events: Iterable[NormalizedCharterEvent],
        as_of_ts_utc: float | None = None,
        causal: bool = True,
    ) -> DriftBaselineRecord:
        policy = self._sync_policy()
        cid = corridor_id.upper()
        alpha = float(policy.drift.get("smoothing_alpha", 1.0))
        receipts = self._filter_receipts(cid, events, as_of_ts_utc, None, causal=causal)

        fulfill_acc = RunningMomentAccumulator()
        delay_acc = RunningMomentAccumulator()
        for event in receipts:
            fulfill_acc.update(1.0 if event.on_time else 0.0)
            if event.delay_minutes is not None:
                delay_acc.update(event.delay_minutes)

        fulfill_snap = fulfill_acc.snapshot()
        delay_snap = delay_acc.snapshot()
        ontime_rate = fulfill_snap.mean if fulfill_snap.count > 0 else policy.prior_fulfillment_rate
        dist = _outcome_histogram(receipts, alpha=alpha)

        record = DriftBaselineRecord(
            policy_version=policy.version,
            corridor_id=cid,
            ontime_rate=ontime_rate,
            mean_delay_min=delay_snap.mean,
            std_delay_min=delay_snap.std_dev,
            sample_count=fulfill_snap.count,
            bucket_distribution=dist,
            updated_at=time.time(),
        )
        self._store.upsert_drift_baseline(record)
        self._report_cache.clear()
        return record

    def evaluate_corridor(
        self,
        corridor_id: str,
        events: Iterable[NormalizedCharterEvent],
        as_of_ts_utc: float,
        causal: bool = True,
    ) -> CorridorDriftReport:
        if not math.isfinite(as_of_ts_utc):
            raise DriftMonitorError("as_of_ts_utc must be finite")
        policy = self._sync_policy()
        cid = corridor_id.upper()
        cfg = policy.drift
        window_sec = max(60.0, float(cfg.get("window_seconds", 86400.0)))
        bucket_sec = max(60.0, float(cfg.get("bucket_seconds", 14400.0)))
        min_samples = max(1, int(cfg.get("min_bucket_samples", 3)))
        alpha = float(cfg.get("smoothing_alpha", 1.0))
        warn_div = float(cfg.get("warn_divergence", 0.08))
        alert_div = float(cfg.get("alert_divergence", 0.18))
        warn_z = float(cfg.get("warn_mean_shift_z", 2.2))
        alert_z = float(cfg.get("alert_mean_shift_z", 3.5))

        window_start = as_of_ts_utc - window_sec
        num_buckets = max(1, int(math.ceil(window_sec / bucket_sec)))
        receipts = self._filter_receipts(cid, events, as_of_ts_utc, window_start, causal=causal)

        bucket_events: list[list[NormalizedCharterEvent]] = [[] for _ in range(num_buckets)]
        for event in receipts:
            offset = max(0.0, event.event_ts_utc - window_start)
            idx = min(num_buckets - 1, int(offset // bucket_sec))
            bucket_events[idx].append(event)

        buckets: list[BucketSummary] = []
        empty_count = 0
        degenerate_count = 0
        for idx in range(num_buckets):
            b_start = window_start + idx * bucket_sec
            b_end = min(as_of_ts_utc, b_start + bucket_sec)
            items = bucket_events[idx]
            if not items:
                empty_count += 1
                buckets.append(
                    BucketSummary(
                        bucket_index=idx,
                        start_ts=b_start,
                        end_ts=b_end,
                        receipt_count=0,
                        ontime_count=0,
                        ontime_rate=None,
                        mean_delay_min=0.0,
                        is_empty=True,
                        is_degenerate=False,
                    )
                )
                continue
            ontime_cnt = sum(1 for item in items if item.on_time)
            rate = ontime_cnt / len(items)
            delay_acc = RunningMomentAccumulator()
            for item in items:
                if item.delay_minutes is not None:
                    delay_acc.update(item.delay_minutes)
            is_degen = ontime_cnt == 0 or ontime_cnt == len(items)
            if is_degen:
                degenerate_count += 1
            buckets.append(
                BucketSummary(
                    bucket_index=idx,
                    start_ts=b_start,
                    end_ts=b_end,
                    receipt_count=len(items),
                    ontime_count=ontime_cnt,
                    ontime_rate=rate,
                    mean_delay_min=delay_acc.snapshot().mean,
                    is_empty=False,
                    is_degenerate=is_degen,
                )
            )

        baseline = self._store.get_drift_baseline(policy.version, cid)
        if not receipts:
            report = CorridorDriftReport(
                corridor_id=cid,
                policy_version=policy.version,
                revision_epoch=policy.revision_epoch,
                as_of_ts_utc=as_of_ts_utc,
                window_receipt_count=0,
                active_ontime_rate=None,
                baseline_ontime_rate=None if baseline is None else baseline.ontime_rate,
                distribution_divergence=0.0,
                mean_shift_z=0.0,
                severity=DriftSeverity.INSUFFICIENT_DATA,
                degenerate_bucket_count=degenerate_count,
                empty_bucket_count=empty_count,
                baseline_available=baseline is not None,
                causal_mode=causal,
                buckets=buckets,
            )
            self._report_cache[(cid, int(as_of_ts_utc), causal)] = report
            return report

        active_ontime = sum(1 for r in receipts if r.on_time) / len(receipts)
        active_dist = _outcome_histogram(receipts, alpha=alpha)

        if baseline is None or baseline.sample_count <= 0:
            severity = DriftSeverity.INSUFFICIENT_DATA if len(receipts) < min_samples else DriftSeverity.NORMAL
            report = CorridorDriftReport(
                corridor_id=cid,
                policy_version=policy.version,
                revision_epoch=policy.revision_epoch,
                as_of_ts_utc=as_of_ts_utc,
                window_receipt_count=len(receipts),
                active_ontime_rate=active_ontime,
                baseline_ontime_rate=None,
                distribution_divergence=0.0,
                mean_shift_z=0.0,
                severity=severity,
                degenerate_bucket_count=degenerate_count,
                empty_bucket_count=empty_count,
                baseline_available=False,
                causal_mode=causal,
                buckets=buckets,
            )
            self._report_cache[(cid, int(as_of_ts_utc), causal)] = report
            return report

        divergence = compute_smoothed_divergence(active_dist, baseline.bucket_distribution)
        base_rate = baseline.ontime_rate
        se_floor = max(0.03, math.sqrt(max(1e-4, base_rate * (1.0 - base_rate)) / max(1, len(receipts))))
        mean_shift_z = abs(active_ontime - base_rate) / se_floor

        if len(receipts) < min_samples:
            severity = DriftSeverity.INSUFFICIENT_DATA
        elif divergence >= alert_div or mean_shift_z >= alert_z:
            severity = DriftSeverity.ALERT
        elif divergence >= warn_div or mean_shift_z >= warn_z:
            severity = DriftSeverity.WARN
        else:
            severity = DriftSeverity.NORMAL

        report = CorridorDriftReport(
            corridor_id=cid,
            policy_version=policy.version,
            revision_epoch=policy.revision_epoch,
            as_of_ts_utc=as_of_ts_utc,
            window_receipt_count=len(receipts),
            active_ontime_rate=active_ontime,
            baseline_ontime_rate=base_rate,
            distribution_divergence=divergence,
            mean_shift_z=mean_shift_z,
            severity=severity,
            degenerate_bucket_count=degenerate_count,
            empty_bucket_count=empty_count,
            baseline_available=True,
            causal_mode=causal,
            buckets=buckets,
        )
        self._report_cache[(cid, int(as_of_ts_utc), causal)] = report
        return report
