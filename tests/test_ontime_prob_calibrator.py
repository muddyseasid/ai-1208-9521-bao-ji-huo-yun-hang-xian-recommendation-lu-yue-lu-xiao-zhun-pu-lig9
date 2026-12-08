"""Unit tests for ontime_prob_calibrator extreme logits, OOD rejection, and versioning."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from charter_route_calib.airroute_event_intake import classify_measurement
from charter_route_calib.charter_policy_sqlite import CharterPolicyStore
from charter_route_calib.coordinator import load_default_config
from charter_route_calib.exposure_ipw_debiaser import ExposureIpwDebiaserService
from charter_route_calib.lane_scale_normalizer import LaneScaleNormalizerService
from charter_route_calib.ontime_prob_calibrator import (
    CalibrationError,
    OntimeProbCalibratorService,
    stable_log_partition,
    stable_logistic,
    stable_slate_weights,
)


class TestOntimeProbCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = CharterPolicyStore(Path(self._tmp.name) / "policy.sqlite3")
        self.store.initialize_default(load_default_config())
        self.normalizer = LaneScaleNormalizerService(self.store)
        self.debiaser = ExposureIpwDebiaserService(self.store)
        self.calibrator = OntimeProbCalibratorService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_extreme_logits_avoid_overflow_and_underflow(self) -> None:
        for extreme in (-5000.0, -1000.0, -100.0, 0.0, 100.0, 1000.0, 5000.0):
            p = stable_logistic(extreme)
            self.assertTrue(math.isfinite(p))
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
        self.assertEqual(stable_logistic(-5000.0), 0.0)
        self.assertEqual(stable_logistic(5000.0), 1.0)

        normal_vec = self.normalizer.normalize_measurements(
            "PVG-FRA",
            "AIR-1",
            {
                "distance_km": classify_measurement("distance_km", 8000.0),
                "payload_kg": classify_measurement("payload_kg", 42000.0),
                "ground_dwell_min": classify_measurement("ground_dwell_min", 190.0),
                "utilization_ratio": classify_measurement("utilization_ratio", 0.80),
            },
        )
        est = self.debiaser.estimate_route("PVG-FRA", "AIR-1")
        hi = self.calibrator.calibrate_candidate(1200.0, normal_vec, est)
        lo = self.calibrator.calibrate_candidate(-1200.0, normal_vec, est)
        self.assertTrue(math.isfinite(hi.calibrated_prob))
        self.assertTrue(math.isfinite(lo.calibrated_prob))
        self.assertLess(lo.calibrated_prob, 0.5)

    def test_stable_slate_weights_sum_to_one_under_extreme_scores(self) -> None:
        logits = [-1500.0, 1200.0, 1199.0, 0.0, 1201.0]
        weights, log_part = stable_slate_weights(logits, temperature=1.0)
        self.assertTrue(math.isfinite(log_part))
        self.assertAlmostEqual(sum(weights), 1.0, places=10)
        self.assertGreater(weights[4], weights[1])
        self.assertAlmostEqual(stable_log_partition([1000.0, 1000.0]), 1000.0 + math.log(2.0), places=9)

    def test_ood_feature_excursion_caps_high_confidence_prediction(self) -> None:
        ood_vec = self.normalizer.normalize_measurements(
            "HKG-AMS",
            "AIR-OOD",
            {
                "distance_km": classify_measurement("distance_km", 28000.0),
                "payload_kg": classify_measurement("payload_kg", 42000.0),
                "ground_dwell_min": classify_measurement("ground_dwell_min", 190.0),
                "utilization_ratio": classify_measurement("utilization_ratio", 0.80),
            },
        )
        est = self.debiaser.estimate_route("HKG-AMS", "AIR-OOD")
        decision = self.calibrator.calibrate_candidate(9.5, ood_vec, est)
        self.assertTrue(decision.is_ood)
        self.assertTrue(decision.rejected_high_confidence)
        self.assertLessEqual(decision.calibrated_prob, 0.52)

    def test_sensor_stuck_sentinel_triggers_ood_confidence_rejection(self) -> None:
        sentinel_vec = self.normalizer.normalize_measurements(
            "PVG-FRA",
            "AIR-STUCK",
            {
                "distance_km": classify_measurement("distance_km", 8000.0),
                "payload_kg": classify_measurement("payload_kg", -9999.0),
                "ground_dwell_min": classify_measurement("ground_dwell_min", 190.0),
                "utilization_ratio": classify_measurement("utilization_ratio", 0.80),
            },
        )
        est = self.debiaser.estimate_route("PVG-FRA", "AIR-STUCK")
        decision = self.calibrator.calibrate_candidate(6.0, sentinel_vec, est)
        self.assertTrue(decision.is_ood)
        self.assertTrue(any("sensor_stuck_sentinel" in r for r in decision.ood_reasons))
        self.assertLessEqual(decision.calibrated_prob, 0.52)

    def test_calibrated_probability_blends_debiased_evidence_monotonically(self) -> None:
        vec = self.normalizer.normalize_measurements(
            "PVG-FRA",
            "AIR-MONO",
            {
                "distance_km": classify_measurement("distance_km", 8000.0),
                "payload_kg": classify_measurement("payload_kg", 42000.0),
                "ground_dwell_min": classify_measurement("ground_dwell_min", 190.0),
                "utilization_ratio": classify_measurement("utilization_ratio", 0.80),
            },
        )
        est = self.debiaser.estimate_route("PVG-FRA", "AIR-MONO")
        d_low = self.calibrator.calibrate_candidate(-2.0, vec, est)
        d_mid = self.calibrator.calibrate_candidate(0.5, vec, est)
        d_hi = self.calibrator.calibrate_candidate(3.0, vec, est)
        self.assertFalse(d_mid.is_ood)
        self.assertLess(d_low.calibrated_prob, d_mid.calibrated_prob)
        self.assertLess(d_mid.calibrated_prob, d_hi.calibrated_prob)

        slate = self.calibrator.calibrate_slate([(-2.0, vec, est), (0.5, vec, est), (3.0, vec, est)])
        self.assertAlmostEqual(sum(slate.normalized_weights), 1.0, places=10)
        self.assertEqual(slate.ood_count, 0)

    def test_stale_version_input_rejected_after_policy_switch(self) -> None:
        vec_v1 = self.normalizer.normalize_measurements(
            "PVG-FRA",
            "AIR-V",
            {"distance_km": classify_measurement("distance_km", 7900.0)},
        )
        est_v1 = self.debiaser.estimate_route("PVG-FRA", "AIR-V")
        self.calibrator.calibrate_candidate(1.0, vec_v1, est_v1)

        self.store.publish_policy(expected_version=1, overrides={"calibration": {"temperature": 1.4}})
        with self.assertRaises(CalibrationError):
            self.calibrator.calibrate_candidate(1.0, vec_v1, est_v1)
        self.assertGreaterEqual(self.calibrator.cache_invalidations, 1)


if __name__ == "__main__":
    unittest.main()
