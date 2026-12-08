"""Contracts for exposure propensity weighting and sparse route shrinkage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class DebiasingError(ValueError):
    """Raised when exposure debiasing encounters invalid slot or propensity inputs."""


@dataclass(frozen=True)
class SlotBiasStats:
    slot_position: int
    exposure_count: int
    receipt_count: int
    propensity: float
    effective_weight: float
    clipped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_position": self.slot_position,
            "exposure_count": self.exposure_count,
            "receipt_count": self.receipt_count,
            "propensity": self.propensity,
            "effective_weight": self.effective_weight,
            "clipped": self.clipped,
        }


@dataclass(frozen=True)
class DebiasedRouteEstimate:
    corridor_id: str
    carrier_id: str
    policy_version: int
    revision_epoch: int
    raw_impressions: int
    receipt_count: int
    raw_ontime_rate: float
    ipw_ontime_rate: float
    corridor_prior_rate: float
    shrunk_ontime_rate: float
    effective_sample_size: float
    shrinkage_weight: float
    uncertainty_radius: float
    is_cold_start: bool
    max_weight_clipped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "carrier_id": self.carrier_id,
            "policy_version": self.policy_version,
            "revision_epoch": self.revision_epoch,
            "raw_impressions": self.raw_impressions,
            "receipt_count": self.receipt_count,
            "raw_ontime_rate": self.raw_ontime_rate,
            "ipw_ontime_rate": self.ipw_ontime_rate,
            "corridor_prior_rate": self.corridor_prior_rate,
            "shrunk_ontime_rate": self.shrunk_ontime_rate,
            "effective_sample_size": self.effective_sample_size,
            "shrinkage_weight": self.shrinkage_weight,
            "uncertainty_radius": self.uncertainty_radius,
            "is_cold_start": self.is_cold_start,
            "max_weight_clipped": self.max_weight_clipped,
        }
