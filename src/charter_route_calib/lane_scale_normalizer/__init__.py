"""Public facade for scale-and-shift-invariant cargo lane feature normalization."""

from charter_route_calib.lane_scale_normalizer.contracts import (
    ChannelScaleProfile,
    NormalizationError,
    NormalizedFeatureValue,
    NormalizedLaneVector,
)
from charter_route_calib.lane_scale_normalizer.service import (
    LaneScaleNormalizerService,
)

__all__ = [
    "ChannelScaleProfile",
    "LaneScaleNormalizerService",
    "NormalizationError",
    "NormalizedFeatureValue",
    "NormalizedLaneVector",
]
