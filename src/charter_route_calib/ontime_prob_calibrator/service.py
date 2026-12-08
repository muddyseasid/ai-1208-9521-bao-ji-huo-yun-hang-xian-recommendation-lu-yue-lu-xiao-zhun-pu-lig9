"""Overflow-safe fulfillment probability calibration and OOD charter route rejection."""

from __future__ import annotations

import math
from typing import Sequence

from charter_route_calib.charter_policy_sqlite import CharterPolicyStore, PolicySnapshot
from charter_route_calib.exposure_ipw_debiaser.contracts import DebiasedRouteEstimate
from charter_route_calib.lane_scale_normalizer.contracts import NormalizedLaneVector
from charter_route_calib.ontime_prob_calibrator.contracts import (
    CalibrationDecision,
    CalibrationError,
    SlateProbabilityBreakdown,
)


def stable_logistic(x: float) -> float:
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x)):
        raise CalibrationError(f"logit must be finite numeric, got {x!r}")
    val = float(x)
    if val >= 0.0:
        exp_neg = math.exp(-val)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(val)
    return exp_pos / (1.0 + exp_pos)


def safe_probability_to_logit(prob: float, eps: float = 1e-6) -> float:
    if not isinstance(prob, (int, float)) or isinstance(prob, bool) or not math.isfinite(float(prob)):
        raise CalibrationError(f"probability must be finite numeric, got {prob!r}")
    clamped = max(eps, min(1.0 - eps, float(prob)))
    return math.log(clamped / (1.0 - clamped))


def stable_log_partition(logits: Sequence[float]) -> float:
    if not logits:
        return float("-inf")
    cleaned = [float(v) for v in logits]
    if not all(math.isfinite(v) for v in cleaned):
        raise CalibrationError("all logits must be finite")
    anchor = max(cleaned)
    acc = sum(math.exp(v - anchor) for v in cleaned)
    return anchor + math.log(acc)


def stable_slate_weights(logits: Sequence[float], temperature: float = 1.0) -> tuple[list[float], float]:
    if not logits:
        return [], float("-inf")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise CalibrationError("temperature must be finite and strictly positive")
    scaled = [float(v) / float(temperature) for v in logits]
    if not all(math.isfinite(v) for v in scaled):
        raise CalibrationError("scaled logits contain non-finite values")
    anchor = max(scaled)
    exps = [math.exp(v - anchor) for v in scaled]
    denom = sum(exps)
    log_part = anchor + math.log(denom)
    weights = [e / denom for e in exps]
    return weights, log_part


def _interpolate_knots(logit_value: float, knots: Sequence[Sequence[float]]) -> float:
    if not knots:
        return stable_logistic(logit_value)
    ordered = sorted((float(pair[0]), float(pair[1])) for pair in knots)
    if logit_value <= ordered[0][0]:
        return max(0.0, min(1.0, ordered[0][1]))
    if logit_value >= ordered[-1][0]:
        return max(0.0, min(1.0, ordered[-1][1]))
    for idx in range(len(ordered) - 1):
        x0, y0 = ordered[idx]
        x1, y1 = ordered[idx + 1]
        if x0 <= logit_value <= x1:
            if abs(x1 - x0) <= 1e-12:
                return max(0.0, min(1.0, 0.5 * (y0 + y1)))
            ratio = (logit_value - x0) / (x1 - x0)
            return max(0.0, min(1.0, y0 + ratio * (y1 - y0)))
    return stable_logistic(logit_value)


class OntimeProbCalibratorService:
    """Calibrates extreme route scores and caps confidence for out-of-distribution charters."""

    def __init__(self, policy_store: CharterPolicyStore) -> None:
        self._store = policy_store
        self._bound_stamp: tuple[int, int] | None = None
        self._active_policy: PolicySnapshot | None = None
        self._decision_cache: dict[tuple[str, str, int], CalibrationDecision] = {}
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
            self._decision_cache.clear()
        return self._active_policy

    def _detect_ood(
        self,
        policy: PolicySnapshot,
        raw_logit: float,
        lane_vector: NormalizedLaneVector,
        exposure_estimate: DebiasedRouteEstimate,
    ) -> list[str]:
        cfg = policy.calibration
        z_thresh = float(cfg.get("ood_z_threshold", 4.2))
        miss_thresh = float(cfg.get("ood_missing_ratio_threshold", 0.5))
        logit_clip = float(cfg.get("logit_clip", 40.0))

        reasons: list[str] = []
        if lane_vector.max_abs_z > z_thresh:
            reasons.append(f"feature_z_exceeded:{lane_vector.max_abs_z:.2f}>{z_thresh:.2f}")
        if lane_vector.l2_norm > z_thresh * 1.45:
            reasons.append(f"joint_feature_norm_exceeded:{lane_vector.l2_norm:.2f}")
        if lane_vector.sentinel_count > 0:
            reasons.append(f"sensor_stuck_sentinel:{lane_vector.sentinel_count}")
        if lane_vector.total_channels > 0 and lane_vector.missing_ratio() >= miss_thresh:
            reasons.append(f"excessive_missing_ratio:{lane_vector.missing_ratio():.2f}")
        if abs(raw_logit) > logit_clip * 1.5 and exposure_estimate.effective_sample_size < 5.0:
            reasons.append("extreme_logit_without_support")
        return reasons

    def calibrate_candidate(
        self,
        raw_logit: float,
        lane_vector: NormalizedLaneVector,
        exposure_estimate: DebiasedRouteEstimate,
    ) -> CalibrationDecision:
        policy = self._sync_policy()
        if lane_vector.policy_version != policy.version:
            raise CalibrationError(
                f"stale lane_vector version {lane_vector.policy_version} != active {policy.version}"
            )
        if exposure_estimate.policy_version != policy.version:
            raise CalibrationError(
                f"stale exposure_estimate version {exposure_estimate.policy_version} != active {policy.version}"
            )
        if not isinstance(raw_logit, (int, float)) or isinstance(raw_logit, bool) or not math.isfinite(float(raw_logit)):
            raise CalibrationError(f"raw_logit must be finite numeric, got {raw_logit!r}")

        cfg = policy.calibration
        slope = float(cfg.get("slope", 1.0))
        intercept = float(cfg.get("intercept", 0.0))
        temperature = max(1e-3, float(cfg.get("temperature", 1.0)))
        logit_clip = max(1.0, float(cfg.get("logit_clip", 40.0)))
        ood_cap = max(0.05, min(0.95, float(cfg.get("ood_confidence_cap", 0.52))))
        knots = cfg.get("reliability_knots") or []

        raw_val = float(raw_logit)
        clamped = max(-logit_clip, min(logit_clip, raw_val))
        uncalibrated = stable_logistic(raw_val)

        evidence_logit = safe_probability_to_logit(exposure_estimate.shrunk_ontime_rate)
        evidence_weight = min(0.65, max(0.20, exposure_estimate.shrinkage_weight))
        blended_logit = (1.0 - evidence_weight) * clamped + evidence_weight * evidence_logit
        adjusted_logit = (slope * blended_logit + intercept) / temperature

        logistic_prob = stable_logistic(adjusted_logit)
        knot_prob = _interpolate_knots(adjusted_logit, knots) if knots else logistic_prob
        calibrated = 0.65 * logistic_prob + 0.35 * knot_prob
        calibrated = max(1e-6, min(1.0 - 1e-6, calibrated))

        ood_reasons = self._detect_ood(policy, raw_val, lane_vector, exposure_estimate)
        is_ood = bool(ood_reasons)
        rejected_high_conf = False
        if is_ood:
            if uncalibrated > ood_cap or calibrated > ood_cap:
                rejected_high_conf = True
            calibrated = min(calibrated, ood_cap)
            confidence = max(0.05, 0.35 - 0.08 * len(ood_reasons))
        else:
            support_factor = exposure_estimate.effective_sample_size / (
                exposure_estimate.effective_sample_size + 12.0
            )
            confidence = max(0.15, min(0.99, 0.30 + 0.65 * support_factor))

        decision = CalibrationDecision(
            corridor_id=lane_vector.corridor_id,
            carrier_id=lane_vector.carrier_id,
            policy_version=policy.version,
            revision_epoch=policy.revision_epoch,
            raw_logit=raw_val,
            clamped_logit=clamped,
            uncalibrated_prob=uncalibrated,
            calibrated_prob=calibrated,
            confidence_score=confidence,
            is_ood=is_ood,
            ood_reasons=ood_reasons,
            rejected_high_confidence=rejected_high_conf,
        )
        cache_key = (decision.corridor_id, decision.carrier_id, round(raw_val * 1000))
        self._decision_cache[cache_key] = decision
        return decision

    def calibrate_slate(
        self,
        candidates: Sequence[tuple[float, NormalizedLaneVector, DebiasedRouteEstimate]],
    ) -> SlateProbabilityBreakdown:
        policy = self._sync_policy()
        decisions = [
            self.calibrate_candidate(raw_logit, lane_vec, est)
            for raw_logit, lane_vec, est in candidates
        ]
        if not decisions:
            return SlateProbabilityBreakdown(
                policy_version=policy.version,
                revision_epoch=policy.revision_epoch,
                items=[],
                normalized_weights=[],
                log_partition=float("-inf"),
                ood_count=0,
            )
        temperature = max(1e-3, float(policy.calibration.get("temperature", 1.0)))
        cal_logits = [safe_probability_to_logit(item.calibrated_prob) for item in decisions]
        weights, log_part = stable_slate_weights(cal_logits, temperature=temperature)
        ood_count = sum(1 for item in decisions if item.is_ood)
        return SlateProbabilityBreakdown(
            policy_version=policy.version,
            revision_epoch=policy.revision_epoch,
            items=decisions,
            normalized_weights=weights,
            log_partition=log_part,
            ood_count=ood_count,
        )
