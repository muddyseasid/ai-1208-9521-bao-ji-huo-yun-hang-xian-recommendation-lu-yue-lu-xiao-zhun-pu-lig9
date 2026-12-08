"""Contracts for calibrated fulfillment probabilities and out-of-distribution checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class CalibrationError(ValueError):
    """Raised when calibration inputs or policy parameters are invalid."""


@dataclass(frozen=True)
class CalibrationDecision:
    corridor_id: str
    carrier_id: str
    policy_version: int
    revision_epoch: int
    raw_logit: float
    clamped_logit: float
    uncalibrated_prob: float
    calibrated_prob: float
    confidence_score: float
    is_ood: bool
    ood_reasons: list[str] = field(default_factory=list)
    rejected_high_confidence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "carrier_id": self.carrier_id,
            "policy_version": self.policy_version,
            "revision_epoch": self.revision_epoch,
            "raw_logit": self.raw_logit,
            "clamped_logit": self.clamped_logit,
            "uncalibrated_prob": self.uncalibrated_prob,
            "calibrated_prob": self.calibrated_prob,
            "confidence_score": self.confidence_score,
            "is_ood": self.is_ood,
            "ood_reasons": list(self.ood_reasons),
            "rejected_high_confidence": self.rejected_high_confidence,
        }


@dataclass(frozen=True)
class SlateProbabilityBreakdown:
    policy_version: int
    revision_epoch: int
    items: list[CalibrationDecision]
    normalized_weights: list[float]
    log_partition: float
    ood_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "revision_epoch": self.revision_epoch,
            "log_partition": self.log_partition,
            "ood_count": self.ood_count,
            "normalized_weights": list(self.normalized_weights),
            "items": [item.to_dict() for item in self.items],
        }
