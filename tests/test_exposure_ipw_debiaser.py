"""Unit tests for exposure_ipw_debiaser slot debiasing and cold-start shrinkage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from charter_route_calib.airroute_event_intake import AirrouteEventIntakeService
from charter_route_calib.charter_policy_sqlite import CharterPolicyStore
from charter_route_calib.coordinator import load_default_config
from charter_route_calib.exposure_ipw_debiaser import ExposureIpwDebiaserService


class TestExposureIpwDebiaser(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = CharterPolicyStore(Path(self._tmp.name) / "policy.sqlite3")
        self.store.initialize_default(load_default_config())
        self.debiaser = ExposureIpwDebiaserService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_slot_exposure_ipw_corrects_top_rank_selection_bias(self) -> None:
        intake = AirrouteEventIntakeService()
        raw = []
        for i in range(40):
            raw.append(
                {
                    "event_id": f"top-{i}",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-BIASED",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1000.0 + i,
                    "on_time": False if i < 32 else True,
                }
            )
        for i in range(10):
            raw.append(
                {
                    "event_id": f"deep-{i}",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-BIASED",
                    "slot_position": 8,
                    "event_kind": "receipt",
                    "event_time": 2000.0 + i,
                    "on_time": True,
                }
            )
        events = intake.ingest_batch(raw).accepted
        self.debiaser.rebuild_from_events(events)
        est = self.debiaser.estimate_route("PVG-FRA", "AIR-BIASED")
        self.assertAlmostEqual(est.raw_ontime_rate, 18.0 / 50.0, places=4)
        self.assertGreater(est.ipw_ontime_rate, est.raw_ontime_rate + 0.15)
        self.assertLessEqual(est.ipw_ontime_rate, 1.0)

    def test_cold_start_sparse_route_shrinkage_prevents_variance_blowup(self) -> None:
        intake = AirrouteEventIntakeService()
        events = intake.ingest_batch(
            [
                {
                    "event_id": "sparse-1",
                    "corridor_id": "CKG-LGG",
                    "carrier_id": "AIR-NEW",
                    "slot_position": 8,
                    "event_kind": "receipt",
                    "event_time": 1000.0,
                    "on_time": False,
                }
            ]
        ).accepted
        self.debiaser.rebuild_from_events(events)
        est = self.debiaser.estimate_route("CKG-LGG", "AIR-NEW")
        self.assertTrue(est.is_cold_start)
        self.assertEqual(est.raw_ontime_rate, 0.0)
        self.assertGreater(est.shrunk_ontime_rate, 0.70)
        self.assertLess(est.shrinkage_weight, 0.15)

    def test_extreme_deep_slot_weight_is_bounded_and_flagged(self) -> None:
        self.store.publish_policy(
            expected_version=1,
            overrides={"propensity_floor": 0.02, "max_ipw_weight": 5.0},
            note="strict clip",
        )
        intake = AirrouteEventIntakeService()
        events = intake.ingest_batch(
            [
                {
                    "event_id": "deep-clip",
                    "corridor_id": "NGB-NRT",
                    "carrier_id": "AIR-DEEP",
                    "slot_position": 20,
                    "event_kind": "receipt",
                    "event_time": 1000.0,
                    "on_time": True,
                }
            ]
        ).accepted
        self.debiaser.rebuild_from_events(events)
        est = self.debiaser.estimate_route("NGB-NRT", "AIR-DEEP")
        self.assertTrue(est.max_weight_clipped)
        slot_rows = {row.slot_position: row for row in self.debiaser.slot_bias_report()}
        self.assertAlmostEqual(slot_rows[20].effective_weight, 5.0, places=6)

    def test_zero_receipt_corridor_falls_back_to_prior_with_high_uncertainty(self) -> None:
        est = self.debiaser.estimate_route("XMN-SIN", "AIR-UNSEEN")
        self.assertTrue(est.is_cold_start)
        self.assertEqual(est.receipt_count, 0)
        self.assertAlmostEqual(est.shrunk_ontime_rate, 0.84, places=6)
        self.assertGreater(est.uncertainty_radius, 0.20)

    def test_policy_propensity_change_invalidates_and_recomputes_estimates(self) -> None:
        intake = AirrouteEventIntakeService()
        events = intake.ingest_batch(
            [
                {"event_id": "p1", "corridor_id": "HKG-AMS", "carrier_id": "AIR-H", "slot_position": 1, "event_kind": "receipt", "event_time": 10.0, "on_time": False},
                {"event_id": "p2", "corridor_id": "HKG-AMS", "carrier_id": "AIR-H", "slot_position": 7, "event_kind": "receipt", "event_time": 20.0, "on_time": True},
            ]
        ).accepted
        self.debiaser.rebuild_from_events(events)
        est_v1 = self.debiaser.estimate_route("HKG-AMS", "AIR-H")
        self.assertEqual(est_v1.policy_version, 1)

        self.store.publish_policy(
            expected_version=1,
            overrides={"propensity_by_slot": {"7": 0.90}},
            note="flatten slot 7 propensity",
        )
        self.debiaser.rebuild_from_events(events)
        est_v2 = self.debiaser.estimate_route("HKG-AMS", "AIR-H")
        self.assertEqual(est_v2.policy_version, 2)
        self.assertGreaterEqual(self.debiaser.cache_invalidations, 1)
        self.assertLess(est_v2.ipw_ontime_rate, est_v1.ipw_ontime_rate)

    def test_slot_bias_report_summarizes_exposures_and_weights(self) -> None:
        intake = AirrouteEventIntakeService()
        events = intake.ingest_batch(
            [
                {"event_id": "exp-1", "corridor_id": "PVG-FRA", "carrier_id": "AIR-1", "slot_position": 1, "event_kind": "exposure", "event_time": 100.0},
                {"event_id": "rec-1", "corridor_id": "PVG-FRA", "carrier_id": "AIR-1", "slot_position": 3, "event_kind": "receipt", "event_time": 105.0, "on_time": True},
            ]
        ).accepted
        self.debiaser.rebuild_from_events(events)
        report = {row.slot_position: row for row in self.debiaser.slot_bias_report()}
        self.assertEqual(report[1].exposure_count, 1)
        self.assertEqual(report[3].receipt_count, 1)
        self.assertGreater(report[3].effective_weight, report[1].effective_weight)


if __name__ == "__main__":
    unittest.main()
