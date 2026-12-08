"""Public facade for overflow-safe on-time probability calibration and OOD rejection."""

from charter_route_calib.ontime_prob_calibrator.contracts import (
    CalibrationDecision,
    CalibrationError,
    SlateProbabilityBreakdown,
)
from charter_route_calib.ontime_prob_calibrator.service import (
    OntimeProbCalibratorService,
    safe_probability_to_logit,
    stable_log_partition,
    stable_logistic,
    stable_slate_weights,
)

__all__ = [
    "CalibrationDecision",
    "CalibrationError",
    "OntimeProbCalibratorService",
    "SlateProbabilityBreakdown",
    "safe_probability_to_logit",
    "stable_log_partition",
    "stable_logistic",
    "stable_slate_weights",
]
