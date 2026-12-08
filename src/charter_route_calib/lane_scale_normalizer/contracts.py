"""Data contracts for version-synchronized cargo feature normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from charter_route_calib.airroute_event_intake.contracts import MissingnessState


class NormalizationError(ValueError):
    """Raised when feature normalization receives invalid scale parameters."""


@dataclass(frozen=True)
class ChannelScaleProfile:
    feature_name: str
    center: float
    scale: float
    sample_count: int
    is_constant_channel: bool
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "center": self.center,
            "scale": self.scale,
            "sample_count": self.sample_count,
            "is_constant_channel": self.is_constant_channel,
            "source": self.source,
        }


@dataclass(frozen=True)
class NormalizedFeatureValue:
    name: str
    raw_value: float | None
    z_value: float
    state: MissingnessState
    center: float
    scale: float
    zero_variance_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "raw_value": self.raw_value,
            "z_value": self.z_value,
            "state": self.state.value,
            "center": self.center,
            "scale": self.scale,
            "zero_variance_guarded": self.zero_variance_guarded,
        }


@dataclass(frozen=True)
class NormalizedLaneVector:
    corridor_id: str
    carrier_id: str
    policy_version: int
    revision_epoch: int
    features: dict[str, NormalizedFeatureValue] = field(default_factory=dict)
    observed_count: int = 0
    missing_count: int = 0
    sentinel_count: int = 0
    max_abs_z: float = 0.0
    l2_norm: float = 0.0

    @property
    def total_channels(self) -> int:
        return self.observed_count + self.missing_count + self.sentinel_count

    def missing_ratio(self) -> float:
        if self.total_channels <= 0:
            return 0.0
        return (self.missing_count + self.sentinel_count) / self.total_channels

    def sentinel_ratio(self) -> float:
        if self.total_channels <= 0:
            return 0.0
        return self.sentinel_count / self.total_channels

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "carrier_id": self.carrier_id,
            "policy_version": self.policy_version,
            "revision_epoch": self.revision_epoch,
            "observed_count": self.observed_count,
            "missing_count": self.missing_count,
            "sentinel_count": self.sentinel_count,
            "missing_ratio": self.missing_ratio(),
            "sentinel_ratio": self.sentinel_ratio(),
            "max_abs_z": self.max_abs_z,
            "l2_norm": self.l2_norm,
            "features": {k: v.to_dict() for k, v in sorted(self.features.items())},
        }
