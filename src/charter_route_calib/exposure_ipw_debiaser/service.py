"""Inverse-propensity exposure debiasing and hierarchical cold-start shrinkage."""

from __future__ import annotations

import math
from typing import Iterable

from charter_route_calib.airroute_event_intake.contracts import (
    EventKind,
    NormalizedCharterEvent,
)
from charter_route_calib.charter_policy_sqlite import CharterPolicyStore, PolicySnapshot
from charter_route_calib.exposure_ipw_debiaser.contracts import (
    DebiasedRouteEstimate,
    DebiasingError,
    SlotBiasStats,
)
from charter_route_calib.fulfillment_moments_agg import RunningMomentAccumulator


class _LaneExposureLedger:
    def __init__(self) -> None:
        self.impressions: int = 0
        self.receipts: int = 0
        self.raw_hits: float = 0.0
        self.weight_sum: float = 0.0
        self.weight_sq_sum: float = 0.0
        self.weighted_hits: float = 0.0
        self.clipped_any: bool = False
        self.weighted_moments = RunningMomentAccumulator()

    def record_exposure(self) -> None:
        self.impressions += 1

    def record_receipt(self, on_time: bool, weight: float, clipped: bool) -> None:
        self.receipts += 1
        y = 1.0 if on_time else 0.0
        self.raw_hits += y
        self.weight_sum += weight
        self.weight_sq_sum += weight * weight
        self.weighted_hits += weight * y
        self.clipped_any = self.clipped_any or clipped
        self.weighted_moments.update(y, weight=weight)

    @property
    def raw_rate(self) -> float:
        if self.receipts <= 0:
            return 0.0
        return self.raw_hits / self.receipts

    @property
    def ipw_rate(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self.weighted_hits / self.weight_sum))

    @property
    def effective_n(self) -> float:
        if self.weight_sq_sum <= 0.0:
            return 0.0
        return (self.weight_sum * self.weight_sum) / self.weight_sq_sum


class ExposureIpwDebiaserService:
    """Corrects slot exposure selection bias with bounded weights and sparse-route shrinkage."""

    def __init__(self, policy_store: CharterPolicyStore) -> None:
        self._store = policy_store
        self._bound_stamp: tuple[int, int] | None = None
        self._active_policy: PolicySnapshot | None = None
        self._corridors: dict[str, _LaneExposureLedger] = {}
        self._lanes: dict[tuple[str, str], _LaneExposureLedger] = {}
        self._slot_exposures: dict[int, int] = {}
        self._slot_receipts: dict[int, int] = {}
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
            self._reset_ledgers()
        return self._active_policy

    def _reset_ledgers(self) -> None:
        self._corridors.clear()
        self._lanes.clear()
        self._slot_exposures.clear()
        self._slot_receipts.clear()

    def _slot_weight(self, policy: PolicySnapshot, slot_position: int) -> tuple[float, float, bool]:
        if slot_position < 1:
            raise DebiasingError(f"slot_position must be >= 1, got {slot_position}")
        propensity = policy.propensity_for_slot(slot_position)
        raw_weight = 1.0 / propensity
        clipped = raw_weight > policy.max_ipw_weight
        weight = min(policy.max_ipw_weight, raw_weight)
        return propensity, weight, clipped

    def ingest_event(self, event: NormalizedCharterEvent) -> None:
        policy = self._sync_policy()
        if event.event_kind == EventKind.WITHDRAWAL:
            return
        corridor_ledger = self._corridors.setdefault(event.corridor_id, _LaneExposureLedger())
        lane_ledger = self._lanes.setdefault((event.corridor_id, event.carrier_id), _LaneExposureLedger())

        if event.event_kind == EventKind.EXPOSURE:
            corridor_ledger.record_exposure()
            lane_ledger.record_exposure()
            self._slot_exposures[event.slot_position] = self._slot_exposures.get(event.slot_position, 0) + 1
            return

        if event.event_kind == EventKind.RECEIPT and event.on_time is not None:
            _, weight, clipped = self._slot_weight(policy, event.slot_position)
            corridor_ledger.record_exposure()
            lane_ledger.record_exposure()
            corridor_ledger.record_receipt(event.on_time, weight, clipped)
            lane_ledger.record_receipt(event.on_time, weight, clipped)
            self._slot_receipts[event.slot_position] = self._slot_receipts.get(event.slot_position, 0) + 1

    def rebuild_from_events(self, events: Iterable[NormalizedCharterEvent]) -> int:
        self._sync_policy()
        self._reset_ledgers()
        processed = 0
        for event in events:
            if event.event_kind != EventKind.WITHDRAWAL:
                self.ingest_event(event)
                processed += 1
        return processed

    def _corridor_prior(self, policy: PolicySnapshot, corridor_id: str) -> float:
        ledger = self._corridors.get(corridor_id.upper())
        global_prior = policy.prior_fulfillment_rate
        if ledger is None or ledger.receipts <= 0:
            return global_prior
        strength = max(1.0, policy.shrinkage_prior_strength)
        n_eff = ledger.effective_n
        weight = n_eff / (n_eff + strength)
        return weight * ledger.ipw_rate + (1.0 - weight) * global_prior

    def estimate_route(self, corridor_id: str, carrier_id: str) -> DebiasedRouteEstimate:
        policy = self._sync_policy()
        cid = corridor_id.upper()
        carrier = carrier_id.upper()
        corridor_prior = self._corridor_prior(policy, cid)
        cold_cap = int(policy.arbiter.get("cold_start_impression_cap", 20))
        strength = max(1e-6, policy.shrinkage_prior_strength)
        ledger = self._lanes.get((cid, carrier))

        if ledger is None or ledger.receipts <= 0:
            impressions = 0 if ledger is None else ledger.impressions
            variance_proxy = corridor_prior * (1.0 - corridor_prior)
            uncertainty = math.sqrt(max(1e-6, variance_proxy) / 2.0)
            return DebiasedRouteEstimate(
                corridor_id=cid,
                carrier_id=carrier,
                policy_version=policy.version,
                revision_epoch=policy.revision_epoch,
                raw_impressions=impressions,
                receipt_count=0,
                raw_ontime_rate=corridor_prior,
                ipw_ontime_rate=corridor_prior,
                corridor_prior_rate=corridor_prior,
                shrunk_ontime_rate=corridor_prior,
                effective_sample_size=0.0,
                shrinkage_weight=0.0,
                uncertainty_radius=uncertainty,
                is_cold_start=True,
                max_weight_clipped=False,
            )

        n_eff = ledger.effective_n
        shrink_w = n_eff / (n_eff + strength)
        ipw_rate = ledger.ipw_rate
        shrunk_rate = shrink_w * ipw_rate + (1.0 - shrink_w) * corridor_prior
        shrunk_rate = max(0.0, min(1.0, shrunk_rate))

        bernoulli_var = max(0.0025, shrunk_rate * (1.0 - shrunk_rate))
        uncertainty = math.sqrt(bernoulli_var / (n_eff + 1.0))
        is_cold = ledger.impressions < cold_cap or n_eff < (cold_cap * 0.5)

        return DebiasedRouteEstimate(
            corridor_id=cid,
            carrier_id=carrier,
            policy_version=policy.version,
            revision_epoch=policy.revision_epoch,
            raw_impressions=ledger.impressions,
            receipt_count=ledger.receipts,
            raw_ontime_rate=ledger.raw_rate,
            ipw_ontime_rate=ipw_rate,
            corridor_prior_rate=corridor_prior,
            shrunk_ontime_rate=shrunk_rate,
            effective_sample_size=n_eff,
            shrinkage_weight=shrink_w,
            uncertainty_radius=uncertainty,
            is_cold_start=is_cold,
            max_weight_clipped=ledger.clipped_any,
        )

    def slot_bias_report(self) -> list[SlotBiasStats]:
        policy = self._sync_policy()
        all_slots = sorted(
            set(policy.propensity_by_slot.keys())
            | set(self._slot_exposures.keys())
            | set(self._slot_receipts.keys())
        )
        rows: list[SlotBiasStats] = []
        for slot in all_slots:
            prop, weight, clipped = self._slot_weight(policy, slot)
            rows.append(
                SlotBiasStats(
                    slot_position=slot,
                    exposure_count=self._slot_exposures.get(slot, 0),
                    receipt_count=self._slot_receipts.get(slot, 0),
                    propensity=prop,
                    effective_weight=weight,
                    clipped=clipped,
                )
            )
        return rows
