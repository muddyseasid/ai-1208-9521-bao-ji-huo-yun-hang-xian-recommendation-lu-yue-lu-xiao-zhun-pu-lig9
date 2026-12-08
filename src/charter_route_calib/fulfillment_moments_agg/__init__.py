"""Public facade for single-pass numerically stable fulfillment moments."""

from charter_route_calib.fulfillment_moments_agg.contracts import (
    CorridorMomentReport,
    MomentState,
    MomentsError,
)
from charter_route_calib.fulfillment_moments_agg.service import (
    FulfillmentMomentsService,
    RunningMomentAccumulator,
    merge_accumulators,
    merge_many_accumulators,
)

__all__ = [
    "CorridorMomentReport",
    "FulfillmentMomentsService",
    "MomentState",
    "MomentsError",
    "RunningMomentAccumulator",
    "merge_accumulators",
    "merge_many_accumulators",
]
