"""Public facade for seasonal sliding-window corridor drift monitoring."""

from charter_route_calib.corridor_drift_monitor.contracts import (
    BucketSummary,
    CorridorDriftReport,
    DriftMonitorError,
    DriftSeverity,
)
from charter_route_calib.corridor_drift_monitor.service import (
    CorridorDriftMonitorService,
    compute_smoothed_divergence,
)

__all__ = [
    "BucketSummary",
    "CorridorDriftMonitorService",
    "CorridorDriftReport",
    "DriftMonitorError",
    "DriftSeverity",
    "compute_smoothed_divergence",
]
