"""Unit tests for carrier_rank_arbiter risk guard, cold-start quota, and idempotent ledger."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from charter_route_calib.airroute_event_intake import (
    AirrouteEventIntakeService,
    classify_measurement,
)
from charter_route_calib.carrier_rank_arbiter import (
    ArbitrationAction,
    ArbitrationError,
    CarrierRankArbiterService,
    RankCandidateInput,
)
from charter_route_calib.charter_policy_sqlite import CharterPolicyStore
from charter_route_calib.coordinator import load_default_config
from charter_route_calib.corridor_drift_monitor import (
    CorridorDriftMonitorService,
    CorridorDriftReport,
    DriftSeverity,
)
from charter_route_calib.exposure_ipw_debiaser import ExposureIpwDebiaserService
from charter_route_calib.lane_scale_normalizer import LaneScaleNormalizerService
from charter_route_calib.ontime_prob_calibrator import OntimeProbCalibratorService


class TestCarrierRankArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = CharterPolicyStore(Path(self._tmp.name) / "policy.sqlite3")
        self.store.initialize_default(load_default_config())
        self.normalizer = LaneScaleNormalizerService(self.store)
        self.debiaser = ExposureIpwDebiaserService(self.store)
        self.calibrator = OntimeProbCalibratorService(self.store)
        self.drift_monitor = CorridorDriftMonitorService(self.store)
        self.arbiter = CarrierRankArbiterService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _build_candidate(
        self,
        corridor_id: str,
        carrier_id: str,
        raw_logit: float,
        features: dict | None = None,
        drift_severity: DriftSeverity = DriftSeverity.NORMAL,
    ) -> RankCandidateInput:
        raw_feats = features or {
            "distance_km": 8000.0,
            "payload_kg": 42000.0,
            "ground_dwell_min": 190.0,
            "utilization_ratio": 0.80,
        }
        meas = {k: classify_measurement(k, v) for k, v in raw_feats.items()}
        vec = self.normalizer.normalize_measurements(corridor_id, carrier_id, meas)
        est = self.debiaser.estimate_route(corridor_id, carrier_id)
        cal = self.calibrator.calibrate_candidate(raw_logit, vec, est)
        ver, epoch = self.store.get_state_stamp()
        drift = CorridorDriftReport(
            corridor_id=corridor_id,
            policy_version=ver,
            revision_epoch=epoch,
            as_of_ts_utc=1765200000.0,
            window_receipt_count=10,
            active_ontime_rate=0.85,
            baseline_ontime_rate=0.85,
            distribution_divergence=0.22 if drift_severity == DriftSeverity.ALERT else 0.02,
            mean_shift_z=4.0 if drift_severity == DriftSeverity.ALERT else 0.4,
            severity=drift_severity,
            degenerate_bucket_count=0,
            empty_bucket_count=0,
            baseline_available=True,
            causal_mode=True,
            buckets=[],
        )
        return RankCandidateInput(
            corridor_id=corridor_id,
            carrier_id=carrier_id,
            lane_vector=vec,
            exposure_estimate=est,
            calibration=cal,
            drift_report=drift,
        )

    def _seed_carrier(self, corridor_id: str, carrier_id: str, total: int, on_time_count: int) -> None:
        intake = AirrouteEventIntakeService()
        raw = [
            {
                "event_id": f"{corridor_id}-{carrier_id}-{i}",
                "corridor_id": corridor_id,
                "carrier_id": carrier_id,
                "slot_position": 1,
                "event_kind": "receipt",
                "event_time": 1765100000.0 + i * 60.0,
                "on_time": i < on_time_count,
            }
            for i in range(total)
        ]
        for ev in intake.ingest_batch(raw).accepted:
            self.debiaser.ingest_event(ev)

    def test_blocks_proven_low_fulfillment_carrier_from_primary_slate(self) -> None:
        self._seed_carrier("PVG-FRA", "AIR-GOOD", total=30, on_time_count=28)
        self._seed_carrier("SZX-LAX", "AIR-POOR", total=30, on_time_count=8)
        c_good = self._build_candidate("PVG-FRA", "AIR-GOOD", raw_logit=2.0)
        c_poor = self._build_candidate("SZX-LAX", "AIR-POOR", raw_logit=-1.2)

        res = self.arbiter.arbitrate("req-low-guard", [c_good, c_poor])
        selected_ids = [item.carrier_id for item in res.selected_slate]
        blocked_ids = [item.carrier_id for item in res.blocked_candidates]
        self.assertIn("AIR-GOOD", selected_ids)
        self.assertIn("AIR-POOR", blocked_ids)
        self.assertEqual(res.blocked_candidates[0].action, ArbitrationAction.BLOCK_LOW_FULFILLMENT)

    def test_grants_bounded_cold_start_exploration_slots(self) -> None:
        self._seed_carrier("PVG-FRA", "AIR-PROV-1", total=30, on_time_count=27)
        self._seed_carrier("PVG-FRA", "AIR-PROV-2", total=30, on_time_count=26)
        candidates = [
            self._build_candidate("PVG-FRA", "AIR-PROV-1", raw_logit=1.8),
            self._build_candidate("PVG-FRA", "AIR-PROV-2", raw_logit=1.6),
            self._build_candidate("CKG-LGG", "AIR-COLD-1", raw_logit=1.7),
            self._build_candidate("CGO-LUX", "AIR-COLD-2", raw_logit=1.7),
            self._build_candidate("NGB-NRT", "AIR-COLD-3", raw_logit=1.7),
        ]
        res = self.arbiter.arbitrate("req-cold-quota", candidates, slate_size=4)
        self.assertEqual(res.cold_start_slots_used, 2)
        self.assertEqual(res.proven_slots_used, 2)
        cold_items = [item for item in res.selected_slate if item.is_cold_start]
        self.assertTrue(all(item.exploration_bonus > 0.0 for item in cold_items))
        self.assertTrue(all(item.action == ArbitrationAction.EXPLORE_COLD_START for item in cold_items))

    def test_rejects_ood_candidate_despite_extreme_raw_logit(self) -> None:
        self._seed_carrier("PVG-FRA", "AIR-SAFE", total=25, on_time_count=23)
        c_safe = self._build_candidate("PVG-FRA", "AIR-SAFE", raw_logit=1.5)
        c_ood = self._build_candidate(
            "HKG-AMS",
            "AIR-OOD",
            raw_logit=999.0,
            features={
                "distance_km": 8000.0,
                "payload_kg": -9999.0,
                "ground_dwell_min": 8000.0,
                "utilization_ratio": 0.80,
            },
        )
        res = self.arbiter.arbitrate("req-ood-reject", [c_safe, c_ood])
        self.assertEqual([item.carrier_id for item in res.selected_slate], ["AIR-SAFE"])
        self.assertEqual(res.blocked_candidates[0].carrier_id, "AIR-OOD")
        self.assertEqual(res.blocked_candidates[0].action, ArbitrationAction.REJECT_OOD)

    def test_applies_drift_alert_penalty_to_demote_unstable_corridor(self) -> None:
        self._seed_carrier("PVG-FRA", "AIR-STABLE", total=30, on_time_count=26)
        self._seed_carrier("CAN-ORD", "AIR-DRIFTING", total=30, on_time_count=27)
        c_stable = self._build_candidate("PVG-FRA", "AIR-STABLE", raw_logit=1.8, drift_severity=DriftSeverity.NORMAL)
        c_drift = self._build_candidate("CAN-ORD", "AIR-DRIFTING", raw_logit=1.9, drift_severity=DriftSeverity.ALERT)

        res = self.arbiter.arbitrate("req-drift-pen", [c_stable, c_drift])
        self.assertEqual(res.selected_slate[0].carrier_id, "AIR-STABLE")
        self.assertEqual(res.selected_slate[1].carrier_id, "AIR-DRIFTING")
        self.assertEqual(res.selected_slate[1].action, ArbitrationAction.DEMOTE_RISK)
        self.assertGreater(res.selected_slate[1].risk_penalty, 0.15)

    def test_idempotent_decision_key_replays_persisted_snapshot(self) -> None:
        self._seed_carrier("PVG-FRA", "AIR-A", total=25, on_time_count=23)
        cand = [self._build_candidate("PVG-FRA", "AIR-A", raw_logit=1.8)]
        first = self.arbiter.arbitrate("req-idemp-99", cand)
        second = self.arbiter.arbitrate("req-idemp-99", cand)
        self.assertFalse(first.replayed)
        self.assertTrue(second.replayed)
        self.assertEqual(first.selected_slate, second.selected_slate)

    def test_rejects_mixed_version_candidates_across_policy_switch(self) -> None:
        self._seed_carrier("PVG-FRA", "AIR-V1", total=25, on_time_count=22)
        stale_candidate = self._build_candidate("PVG-FRA", "AIR-V1", raw_logit=1.6)
        self.store.publish_policy(expected_version=1, overrides={"arbiter": {"slate_size": 3}})
        with self.assertRaises(ArbitrationError):
            self.arbiter.arbitrate("req-stale-ver", [stale_candidate])


if __name__ == "__main__":
    unittest.main()
