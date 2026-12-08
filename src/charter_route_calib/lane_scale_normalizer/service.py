"""Scale-and-shift-invariant cargo lane normalizer synchronized to SQLite policy versions."""

from __future__ import annotations

import math
from typing import Iterable

from charter_route_calib.airroute_event_intake.contracts import (
    EventKind,
    FeatureMeasurement,
    MissingnessState,
    NormalizedCharterEvent,
)
from charter_route_calib.charter_policy_sqlite import CharterPolicyStore, PolicySnapshot
from charter_route_calib.fulfillment_moments_agg import RunningMomentAccumulator
from charter_route_calib.lane_scale_normalizer.contracts import (
    ChannelScaleProfile,
    NormalizationError,
    NormalizedFeatureValue,
    NormalizedLaneVector,
)


class LaneScaleNormalizerService:
    """Maintains affine-invariant feature normalization with zero-variance and missingness guards."""

    def __init__(
        self,
        policy_store: CharterPolicyStore,
        min_online_samples: int = 3,
        zero_variance_tol: float = 1e-11,
        constant_deviation_penalty_z: float = 5.0,
    ) -> None:
        if min_online_samples < 2:
            raise NormalizationError("min_online_samples must be >= 2")
        self._store = policy_store
        self._min_online_samples = int(min_online_samples)
        self._zero_variance_tol = float(zero_variance_tol)
        self._constant_deviation_penalty_z = float(constant_deviation_penalty_z)

        self._bound_stamp: tuple[int, int] | None = None
        self._active_policy: PolicySnapshot | None = None
        self._accumulators: dict[str, RunningMomentAccumulator] = {}
        self._profile_cache: dict[str, ChannelScaleProfile] = {}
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
            self._accumulators.clear()
            self._profile_cache.clear()
        return self._active_policy

    def observe_measurement(self, measurement: FeatureMeasurement) -> bool:
        self._sync_policy()
        if measurement.state != MissingnessState.OBSERVED or measurement.value is None:
            return False
        if not math.isfinite(measurement.value):
            return False
        acc = self._accumulators.setdefault(measurement.name, RunningMomentAccumulator())
        acc.update(measurement.value)
        self._profile_cache.pop(measurement.name, None)
        return True

    def observe_event(self, event: NormalizedCharterEvent) -> int:
        self._sync_policy()
        if event.event_kind == EventKind.WITHDRAWAL:
            return 0
        observed = 0
        for measurement in event.features.values():
            if self.observe_measurement(measurement):
                observed += 1
        return observed

    def fit_events(self, events: Iterable[NormalizedCharterEvent], reset_online: bool = False) -> int:
        self._sync_policy()
        if reset_online:
            self._accumulators.clear()
            self._profile_cache.clear()
        total = 0
        for event in events:
            total += self.observe_event(event)
        return total

    def get_channel_profile(self, feature_name: str) -> ChannelScaleProfile:
        policy = self._sync_policy()
        cached = self._profile_cache.get(feature_name)
        if cached is not None:
            return cached

        acc = self._accumulators.get(feature_name)
        if acc is not None and acc.count >= self._min_online_samples:
            snap = acc.snapshot()
            std = snap.std_dev
            is_const = std <= self._zero_variance_tol * max(1.0, abs(snap.mean))
            profile = ChannelScaleProfile(
                feature_name=feature_name,
                center=snap.mean,
                scale=0.0 if is_const else std,
                sample_count=snap.count,
                is_constant_channel=is_const,
                source="online",
            )
            self._profile_cache[feature_name] = profile
            return profile

        anchor = policy.norm_anchors.get(feature_name)
        if anchor is not None:
            center = float(anchor.get("center", 0.0))
            raw_scale = float(anchor.get("scale", 1.0))
            is_const = abs(raw_scale) <= self._zero_variance_tol
            profile = ChannelScaleProfile(
                feature_name=feature_name,
                center=center,
                scale=0.0 if is_const else abs(raw_scale),
                sample_count=0 if acc is None else acc.count,
                is_constant_channel=is_const,
                source="policy_anchor",
            )
            self._profile_cache[feature_name] = profile
            return profile

        if acc is not None and acc.count > 0:
            snap = acc.snapshot()
            profile = ChannelScaleProfile(
                feature_name=feature_name,
                center=snap.mean,
                scale=0.0,
                sample_count=snap.count,
                is_constant_channel=True,
                source="online_sparse",
            )
            self._profile_cache[feature_name] = profile
            return profile

        profile = ChannelScaleProfile(
            feature_name=feature_name,
            center=0.0,
            scale=1.0,
            sample_count=0,
            is_constant_channel=False,
            source="default_unit",
        )
        self._profile_cache[feature_name] = profile
        return profile

    def normalize_measurements(
        self,
        corridor_id: str,
        carrier_id: str,
        measurements: dict[str, FeatureMeasurement],
    ) -> NormalizedLaneVector:
        policy = self._sync_policy()
        feature_map: dict[str, NormalizedFeatureValue] = {}
        observed_count = 0
        missing_count = 0
        sentinel_count = 0
        max_abs_z = 0.0
        sum_sq = 0.0

        all_names = sorted(set(policy.norm_anchors.keys()) | set(measurements.keys()))
        for name in all_names:
            profile = self.get_channel_profile(name)
            measurement = measurements.get(name)
            if measurement is None or measurement.state == MissingnessState.MISSING_NOT_MEASURED:
                missing_count += 1
                feature_map[name] = NormalizedFeatureValue(
                    name=name,
                    raw_value=None,
                    z_value=0.0,
                    state=MissingnessState.MISSING_NOT_MEASURED,
                    center=profile.center,
                    scale=profile.scale,
                    zero_variance_guarded=profile.is_constant_channel,
                )
                continue

            if measurement.state == MissingnessState.SENSOR_STUCK_SENTINEL:
                sentinel_count += 1
                feature_map[name] = NormalizedFeatureValue(
                    name=name,
                    raw_value=None,
                    z_value=0.0,
                    state=MissingnessState.SENSOR_STUCK_SENTINEL,
                    center=profile.center,
                    scale=profile.scale,
                    zero_variance_guarded=profile.is_constant_channel,
                )
                continue

            val = float(measurement.value) if measurement.value is not None else profile.center
            observed_count += 1
            if profile.is_constant_channel or profile.scale <= self._zero_variance_tol:
                diff = val - profile.center
                tol = self._zero_variance_tol * max(1.0, abs(profile.center))
                if abs(diff) <= tol:
                    z_val = 0.0
                else:
                    z_val = math.copysign(self._constant_deviation_penalty_z, diff)
                guarded = True
            else:
                z_val = (val - profile.center) / profile.scale
                guarded = False

            max_abs_z = max(max_abs_z, abs(z_val))
            sum_sq += z_val * z_val
            feature_map[name] = NormalizedFeatureValue(
                name=name,
                raw_value=val,
                z_value=z_val,
                state=MissingnessState.OBSERVED,
                center=profile.center,
                scale=profile.scale,
                zero_variance_guarded=guarded,
            )

        return NormalizedLaneVector(
            corridor_id=corridor_id.upper(),
            carrier_id=carrier_id.upper(),
            policy_version=policy.version,
            revision_epoch=policy.revision_epoch,
            features=feature_map,
            observed_count=observed_count,
            missing_count=missing_count,
            sentinel_count=sentinel_count,
            max_abs_z=max_abs_z,
            l2_norm=math.sqrt(sum_sq),
        )

    def normalize_event(self, event: NormalizedCharterEvent) -> NormalizedLaneVector:
        return self.normalize_measurements(event.corridor_id, event.carrier_id, event.features)

    def list_profiles(self) -> list[ChannelScaleProfile]:
        policy = self._sync_policy()
        names = sorted(set(policy.norm_anchors.keys()) | set(self._accumulators.keys()))
        return [self.get_channel_profile(name) for name in names]
