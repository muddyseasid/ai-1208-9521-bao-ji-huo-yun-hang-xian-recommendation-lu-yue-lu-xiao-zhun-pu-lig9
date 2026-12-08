"""Contracts for recommendation rank arbitration balancing risk guard and cold-start exposure."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from charter_route_calib.corridor_drift_monitor.contracts import CorridorDriftReport
from charter_route_calib.exposure_ipw_debiaser.contracts import DebiasedRouteEstimate
from charter_route_calib.lane_scale_normalizer.contracts import NormalizedLaneVector
from charter_route_calib.ontime_prob_calibrator.contracts import CalibrationDecision


class ArbitrationError(ValueError):
    """Raised when ranking arbitration detects version skew or invalid candidates."""


class ArbitrationAction(str, Enum):
    PROMOTE_PROVEN = "promote_proven"
    EXPLORE_COLD_START = "explore_cold_start"
    DEMOTE_RISK = "demote_risk"
    BLOCK_LOW_FULFILLMENT = "block_low_fulfillment"
    REJECT_OOD = "reject_ood"


@dataclass(frozen=True)
class RankCandidateInput:
    corridor_id: str
    carrier_id: str
    lane_vector: NormalizedLaneVector
    exposure_estimate: DebiasedRouteEstimate
    calibration: CalibrationDecision
    drift_report: CorridorDriftReport
    base_priority_score: float = 0.0


@dataclass(frozen=True)
class RankedCarrierDecision:
    rank: int
    corridor_id: str
    carrier_id: str
    action: ArbitrationAction
    final_score: float
    calibrated_ontime_prob: float
    shrunk_ontime_rate: float
    exploration_bonus: float
    risk_penalty: float
    is_cold_start: bool
    is_ood: bool
    drift_severity: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "corridor_id": self.corridor_id,
            "carrier_id": self.carrier_id,
            "action": self.action.value,
            "final_score": self.final_score,
            "calibrated_ontime_prob": self.calibrated_ontime_prob,
            "shrunk_ontime_rate": self.shrunk_ontime_rate,
            "exploration_bonus": self.exploration_bonus,
            "risk_penalty": self.risk_penalty,
            "is_cold_start": self.is_cold_start,
            "is_ood": self.is_ood,
            "drift_severity": self.drift_severity,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ArbitrationSlateResult:
    decision_key: str
    policy_version: int
    revision_epoch: int
    replayed: bool
    selected_slate: list[RankedCarrierDecision]
    blocked_candidates: list[RankedCarrierDecision]
    cold_start_slots_used: int
    proven_slots_used: int
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_key": self.decision_key,
            "policy_version": self.policy_version,
            "revision_epoch": self.revision_epoch,
            "replayed": self.replayed,
            "cold_start_slots_used": self.cold_start_slots_used,
            "proven_slots_used": self.proven_slots_used,
            "summary": dict(self.summary),
            "selected_slate": [item.to_dict() for item in self.selected_slate],
            "blocked_candidates": [item.to_dict() for item in self.blocked_candidates],
        }
