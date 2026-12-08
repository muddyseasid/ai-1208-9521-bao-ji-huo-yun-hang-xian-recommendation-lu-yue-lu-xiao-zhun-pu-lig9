"""Unit tests for lane_scale_normalizer scale/shift invariance and version invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from charter_route_calib.airroute_event_intake import (
    AirrouteEventIntakeService,
    MissingnessState,
    classify_measurement,
)
from charter_route_calib.charter_policy_sqlite import CharterPolicyStore
from charter_route_calib.coordinator import load_default_config
from charter_route_calib.lane_scale_normalizer import LaneScaleNormalizerService


class TestLaneScaleNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = CharterPolicyStore(Path(self._tmp.name) / "policy.sqlite3")
        self.store.initialize_default(load_default_config())
        self.normalizer = LaneScaleNormalizerService(self.store, min_online_samples=3)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_affine_scale_and_shift_invariance_on_cargo_features(self) -> None:
        raw_values = [6200.0, 7400.0, 8600.0, 9100.0, 10200.0]
        query = 8900.0

        norm_a = LaneScaleNormalizerService(self.store, min_online_samples=3)
        norm_b = LaneScaleNormalizerService(self.store, min_online_samples=3)
        scale_k = 3.75
        shift_b = 14250.0

        for v in raw_values:
            norm_a.observe_measurement(classify_measurement("distance_km", v))
            norm_b.observe_measurement(classify_measurement("distance_km", scale_k * v + shift_b))

        vec_a = norm_a.normalize_measurements("PVG-FRA", "AIR-1", {"distance_km": classify_measurement("distance_km", query)})
        vec_b = norm_b.normalize_measurements(
            "PVG-FRA", "AIR-1", {"distance_km": classify_measurement("distance_km", scale_k * query + shift_b)}
        )
        self.assertAlmostEqual(vec_a.features["distance_km"].z_value, vec_b.features["distance_km"].z_value, places=10)

    def test_heterogeneous_unit_records_produce_identical_normalized_vectors(self) -> None:
        intake = AirrouteEventIntakeService()
        metric_events = intake.ingest_batch(
            [
                {
                    "event_id": f"km-{i}",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-1",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 100.0 + i,
                    "on_time": True,
                    "features": {
                        "distance_km": {"value": 1852.0 * (4.0 + i), "unit": "km"},
                        "payload_kg": {"value": 1000.0 * (30.0 + i * 5.0), "unit": "kg"},
                        "ground_dwell_min": {"value": 60.0 * (2.0 + i * 0.5), "unit": "min"},
                    },
                }
                for i in range(4)
            ]
        ).accepted

        aviation_events = AirrouteEventIntakeService().ingest_batch(
            [
                {
                    "event_id": f"nm-{i}",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-1",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 100.0 + i,
                    "on_time": True,
                    "features": {
                        "distance_km": {"value": 1000.0 * (4.0 + i), "unit": "nm"},
                        "payload_kg": {"value": 30.0 + i * 5.0, "unit": "ton"},
                        "ground_dwell_min": {"value": 2.0 + i * 0.5, "unit": "hr"},
                    },
                }
                for i in range(4)
            ]
        ).accepted

        norm_metric = LaneScaleNormalizerService(self.store, min_online_samples=3)
        norm_aviation = LaneScaleNormalizerService(self.store, min_online_samples=3)
        norm_metric.fit_events(metric_events)
        norm_aviation.fit_events(aviation_events)

        v1 = norm_metric.normalize_event(metric_events[-1])
        v2 = norm_aviation.normalize_event(aviation_events[-1])
        for feat in ("distance_km", "payload_kg", "ground_dwell_min"):
            self.assertAlmostEqual(v1.features[feat].z_value, v2.features[feat].z_value, places=9)

    def test_constant_zero_variance_lane_does_not_divide_by_zero(self) -> None:
        for _ in range(10):
            self.normalizer.observe_measurement(classify_measurement("distance_km", 8850.0))

        profile = self.normalizer.get_channel_profile("distance_km")
        self.assertTrue(profile.is_constant_channel)
        self.assertEqual(profile.scale, 0.0)

        same_vec = self.normalizer.normalize_measurements(
            "PVG-FRA", "AIR-1", {"distance_km": classify_measurement("distance_km", 8850.0)}
        )
        self.assertTrue(same_vec.features["distance_km"].zero_variance_guarded)
        self.assertEqual(same_vec.features["distance_km"].z_value, 0.0)

        shifted_vec = self.normalizer.normalize_measurements(
            "PVG-FRA", "AIR-1", {"distance_km": classify_measurement("distance_km", 9950.0)}
        )
        self.assertGreater(abs(shifted_vec.features["distance_km"].z_value), 1.0)

    def test_missing_and_sentinel_do_not_pollute_online_channel_stats(self) -> None:
        for val in (40000.0, 42000.0, 44000.0):
            self.normalizer.observe_measurement(classify_measurement("payload_kg", val))
        self.normalizer.observe_measurement(classify_measurement("payload_kg", -9999.0))
        self.normalizer.observe_measurement(classify_measurement("payload_kg", None))

        profile = self.normalizer.get_channel_profile("payload_kg")
        self.assertEqual(profile.sample_count, 3)
        self.assertAlmostEqual(profile.center, 42000.0, places=6)

        vec = self.normalizer.normalize_measurements(
            "PVG-FRA",
            "AIR-1",
            {
                "payload_kg": classify_measurement("payload_kg", -9999.0),
                "ground_dwell_min": classify_measurement("ground_dwell_min", None),
            },
        )
        self.assertEqual(vec.sentinel_count, 1)
        self.assertEqual(vec.features["payload_kg"].state, MissingnessState.SENSOR_STUCK_SENTINEL)
        self.assertEqual(vec.features["ground_dwell_min"].state, MissingnessState.MISSING_NOT_MEASURED)

    def test_policy_version_update_invalidates_normalizer_cache(self) -> None:
        for val in (6000.0, 7000.0, 8000.0):
            self.normalizer.observe_measurement(classify_measurement("distance_km", val))
        self.assertEqual(self.normalizer.get_channel_profile("distance_km").source, "online")
        self.assertEqual(self.normalizer.bound_version, 1)

        self.store.publish_policy(
            expected_version=1,
            overrides={"norm_anchors": {"distance_km": {"center": 9500.0, "scale": 1000.0}}},
            note="new season anchors",
        )
        profile_v2 = self.normalizer.get_channel_profile("distance_km")
        self.assertEqual(self.normalizer.bound_version, 2)
        self.assertGreaterEqual(self.normalizer.cache_invalidations, 1)
        self.assertEqual(profile_v2.source, "policy_anchor")
        self.assertAlmostEqual(profile_v2.center, 9500.0, places=6)

    def test_policy_rollback_reloads_anchor_version_and_evicts_stale_state(self) -> None:
        self.normalizer.get_channel_profile("distance_km")
        self.store.publish_policy(
            expected_version=1,
            overrides={"norm_anchors": {"distance_km": {"center": 11000.0, "scale": 500.0}}},
            note="temp season",
        )
        self.assertAlmostEqual(self.normalizer.get_channel_profile("distance_km").center, 11000.0)
        self.store.rollback_policy(expected_version=2, target_version=1, note="revert season")
        reverted = self.normalizer.get_channel_profile("distance_km")
        self.assertEqual(self.normalizer.bound_version, 1)
        self.assertAlmostEqual(reverted.center, 7800.0, places=6)


if __name__ == "__main__":
    unittest.main()
