"""Unit tests for airroute_event_intake timezone, unit, missingness, and causal rules."""

from __future__ import annotations

import math
import unittest

from charter_route_calib.airroute_event_intake import (
    AirrouteEventIntakeService,
    EventKind,
    MissingnessState,
    classify_measurement,
    parse_timestamp_utc,
)


class TestAirrouteEventIntake(unittest.TestCase):
    def test_timezone_normalization_across_aviation_hubs(self) -> None:
        utc_ts = parse_timestamp_utc("2026-12-08T04:00:00Z")
        shanghai_ts = parse_timestamp_utc("2026-12-08T12:00:00+08:00")
        frankfurt_ts = parse_timestamp_utc("2026-12-08T05:00:00+01:00")
        naive_cst = parse_timestamp_utc("2026-12-08T12:00:00", default_tz="CST")
        self.assertAlmostEqual(utc_ts, shanghai_ts, places=6)
        self.assertAlmostEqual(utc_ts, frankfurt_ts, places=6)
        self.assertAlmostEqual(utc_ts, naive_cst, places=6)

    def test_heterogeneous_unit_conversions_to_canonical_scale(self) -> None:
        dist_nm = classify_measurement("distance_km", {"value": 1000.0, "unit": "nm"})
        dist_mi = classify_measurement("distance_km", {"value": 1000.0, "unit": "mi"})
        mass_ton = classify_measurement("payload_kg", {"value": 45.5, "unit": "ton"})
        mass_lb = classify_measurement("payload_kg", {"value": 100000.0, "unit": "lb"})
        dwell_hr = classify_measurement("ground_dwell_min", {"value": 3.5, "unit": "hr"})
        util_pct = classify_measurement("utilization_ratio", {"value": 85.0, "unit": "pct"})

        self.assertEqual(dist_nm.state, MissingnessState.OBSERVED)
        self.assertAlmostEqual(dist_nm.value or 0.0, 1852.0, places=4)
        self.assertAlmostEqual(dist_mi.value or 0.0, 1609.344, places=4)
        self.assertAlmostEqual(mass_ton.value or 0.0, 45500.0, places=4)
        self.assertAlmostEqual(mass_lb.value or 0.0, 45359.237, places=3)
        self.assertAlmostEqual(dwell_hr.value or 0.0, 210.0, places=4)
        self.assertAlmostEqual(util_pct.value or 0.0, 0.85, places=6)

    def test_three_state_missingness_distinguishes_sentinel_from_unmeasured(self) -> None:
        observed = classify_measurement("distance_km", 8850.0)
        unmeasured_none = classify_measurement("distance_km", None)
        unmeasured_nan = classify_measurement("payload_kg", float("nan"))
        unmeasured_str = classify_measurement("ground_dwell_min", "N/A")
        sentinel_num = classify_measurement("payload_kg", -9999.0)
        sentinel_str = classify_measurement("ground_dwell_min", "SENSOR_STUCK")
        sentinel_dict = classify_measurement("utilization_ratio", {"value": 0.5, "stuck": True})

        self.assertEqual(observed.state, MissingnessState.OBSERVED)
        self.assertEqual(unmeasured_none.state, MissingnessState.MISSING_NOT_MEASURED)
        self.assertEqual(unmeasured_nan.state, MissingnessState.MISSING_NOT_MEASURED)
        self.assertEqual(unmeasured_str.state, MissingnessState.MISSING_NOT_MEASURED)
        self.assertEqual(sentinel_num.state, MissingnessState.SENSOR_STUCK_SENTINEL)
        self.assertEqual(sentinel_str.state, MissingnessState.SENSOR_STUCK_SENTINEL)
        self.assertEqual(sentinel_dict.state, MissingnessState.SENSOR_STUCK_SENTINEL)
        self.assertIsNone(sentinel_num.value)
        self.assertIsNone(unmeasured_none.value)

    def test_causal_clock_violation_quarantines_future_event(self) -> None:
        svc = AirrouteEventIntakeService(clock_skew_tolerance_sec=5.0)
        result = svc.ingest_batch(
            [
                {
                    "event_id": "bad-clock-1",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-C1",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1765001000.0,
                    "arrival_time": 1765000900.0,
                    "on_time": True,
                },
                {
                    "event_id": "good-1",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-C1",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1765001000.0,
                    "arrival_time": 1765001060.0,
                    "on_time": True,
                },
            ]
        )
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(len(result.quarantined), 1)
        self.assertIn("arrival_time precedes event_time", result.quarantined[0]["error"])

    def test_causal_observable_cutoff_excludes_late_arriving_receipts(self) -> None:
        svc = AirrouteEventIntakeService(late_threshold_sec=1800.0)
        res = svc.ingest_batch(
            [
                {
                    "event_id": "ev-early",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-A",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1765100000.0,
                    "arrival_time": 1765100100.0,
                    "on_time": True,
                },
                {
                    "event_id": "ev-late",
                    "corridor_id": "PVG-FRA",
                    "carrier_id": "AIR-A",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1765100200.0,
                    "arrival_time": 1765110000.0,
                    "on_time": False,
                },
            ]
        )
        self.assertEqual(res.late_count, 1)
        at_early = svc.events_observable_as_of(1765102000.0, corridor_id="PVG-FRA")
        at_after_late = svc.events_observable_as_of(1765112000.0, corridor_id="PVG-FRA")
        self.assertEqual([e.event_id for e in at_early], ["ev-early"])
        self.assertEqual([e.event_id for e in at_after_late], ["ev-early", "ev-late"])

    def test_withdrawal_event_retracts_prior_receipt_causally_and_retroactively(self) -> None:
        svc = AirrouteEventIntakeService()
        res = svc.ingest_batch(
            [
                {
                    "event_id": "rec-1",
                    "corridor_id": "HKG-AMS",
                    "carrier_id": "AIR-B",
                    "slot_position": 2,
                    "event_kind": "receipt",
                    "event_time": 1765100000.0,
                    "arrival_time": 1765100050.0,
                    "on_time": False,
                },
                {
                    "event_id": "wd-1",
                    "corridor_id": "HKG-AMS",
                    "carrier_id": "AIR-B",
                    "slot_position": 2,
                    "event_kind": "withdrawal",
                    "target_event_id": "rec-1",
                    "event_time": 1765105000.0,
                    "arrival_time": 1765105010.0,
                    "reason": "customs_audit_correction",
                },
            ]
        )
        self.assertEqual(len(res.withdrawals), 1)
        before_wd = svc.events_observable_as_of(1765102000.0, corridor_id="HKG-AMS", kinds={EventKind.RECEIPT})
        after_wd = svc.events_observable_as_of(1765106000.0, corridor_id="HKG-AMS", kinds={EventKind.RECEIPT})
        retroactive = svc.active_events(corridor_id="HKG-AMS", kinds={EventKind.RECEIPT})
        self.assertEqual(len(before_wd), 1)
        self.assertEqual(len(after_wd), 0)
        self.assertEqual(len(retroactive), 0)


if __name__ == "__main__":
    unittest.main()
