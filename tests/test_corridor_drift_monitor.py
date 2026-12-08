"""Unit tests for corridor_drift_monitor degenerate buckets, causal cutoffs, and isolation."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from charter_route_calib.airroute_event_intake import AirrouteEventIntakeService
from charter_route_calib.charter_policy_sqlite import (
    CharterPolicyStore,
    WithdrawalAuditEntry,
)
from charter_route_calib.coordinator import load_default_config
from charter_route_calib.corridor_drift_monitor import (
    CorridorDriftMonitorService,
    DriftSeverity,
    compute_smoothed_divergence,
)


class TestCorridorDriftMonitor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = CharterPolicyStore(Path(self._tmp.name) / "policy.sqlite3")
        self.store.initialize_default(load_default_config())
        self.monitor = CorridorDriftMonitorService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _make_receipts(
        self,
        corridor_id: str,
        start_ts: float,
        outcomes: list[tuple[bool, float, float]],
        prefix: str = "ev",
    ) -> list[dict]:
        rows = []
        for idx, (on_time, delay_min, arrival_lag) in enumerate(outcomes):
            ev_ts = start_ts + idx * 1200.0
            rows.append(
                {
                    "event_id": f"{prefix}-{idx}",
                    "corridor_id": corridor_id,
                    "carrier_id": "AIR-C1",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": ev_ts,
                    "arrival_time": ev_ts + arrival_lag,
                    "on_time": on_time,
                    "delay_minutes": delay_min,
                }
            )
        return rows

    def test_empty_window_returns_insufficient_data_without_errors(self) -> None:
        report = self.monitor.evaluate_corridor("PVG-FRA", [], as_of_ts_utc=1765200000.0)
        self.assertEqual(report.severity, DriftSeverity.INSUFFICIENT_DATA)
        self.assertEqual(report.window_receipt_count, 0)
        self.assertIsNone(report.active_ontime_rate)
        self.assertEqual(report.distribution_divergence, 0.0)
        self.assertEqual(report.empty_bucket_count, len(report.buckets))

    def test_all_ontime_and_all_delayed_degenerate_buckets_stay_finite(self) -> None:
        intake = AirrouteEventIntakeService()
        base_ts = 1765100000.0
        all_ontime = intake.ingest_batch(
            self._make_receipts("PVG-FRA", base_ts, [(True, 0.0, 30.0)] * 12, prefix="base")
        ).accepted
        self.monitor.build_and_store_baseline("PVG-FRA", all_ontime, as_of_ts_utc=base_ts + 20000.0)

        active_ts = base_ts + 100000.0
        all_delayed = AirrouteEventIntakeService().ingest_batch(
            self._make_receipts("PVG-FRA", active_ts, [(False, 95.0, 30.0)] * 10, prefix="act")
        ).accepted
        report = self.monitor.evaluate_corridor("PVG-FRA", all_delayed, as_of_ts_utc=active_ts + 20000.0)
        self.assertTrue(math.isfinite(report.distribution_divergence))
        self.assertTrue(math.isfinite(report.mean_shift_z))
        self.assertGreater(report.degenerate_bucket_count, 0)
        self.assertEqual(report.severity, DriftSeverity.ALERT)
        self.assertGreaterEqual(compute_smoothed_divergence([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), 0.0)

    def test_causal_cutoff_prevents_late_receipt_leakage_into_past_window(self) -> None:
        intake = AirrouteEventIntakeService()
        base_ts = 1765100000.0
        raw = self._make_receipts(
            "HKG-AMS",
            base_ts,
            [
                (True, 2.0, 30.0),
                (True, 3.0, 30.0),
                (True, 1.0, 30.0),
                (True, 4.0, 30.0),
                (False, 140.0, 40000.0),
                (False, 150.0, 40000.0),
                (False, 160.0, 40000.0),
                (False, 170.0, 40000.0),
            ],
            prefix="causal",
        )
        events = intake.ingest_batch(raw).accepted
        cutoff_early = base_ts + 15000.0
        causal_report = self.monitor.evaluate_corridor("HKG-AMS", events, as_of_ts_utc=cutoff_early, causal=True)
        retro_report = self.monitor.evaluate_corridor("HKG-AMS", events, as_of_ts_utc=cutoff_early, causal=False)

        self.assertEqual(causal_report.window_receipt_count, 4)
        self.assertAlmostEqual(causal_report.active_ontime_rate or 0.0, 1.0, places=6)
        self.assertEqual(retro_report.window_receipt_count, 8)
        self.assertAlmostEqual(retro_report.active_ontime_rate or 0.0, 0.5, places=6)

    def test_receipt_withdrawal_changes_retroactive_drift_evaluation(self) -> None:
        intake = AirrouteEventIntakeService()
        base_ts = 1765100000.0
        events = intake.ingest_batch(
            self._make_receipts(
                "SZX-LAX",
                base_ts,
                [(True, 1.0, 10.0), (True, 2.0, 10.0), (False, 120.0, 10.0), (False, 130.0, 10.0)],
                prefix="wd",
            )
        ).accepted
        before = self.monitor.evaluate_corridor("SZX-LAX", events, as_of_ts_utc=base_ts + 10000.0)
        self.assertAlmostEqual(before.active_ontime_rate or 0.0, 0.5, places=6)

        self.store.record_withdrawal(
            WithdrawalAuditEntry(
                event_id="wd-2",
                corridor_id="SZX-LAX",
                carrier_id="AIR-C1",
                reason="retracted_delay",
                policy_version=1,
                withdrawn_at=base_ts + 11000.0,
            )
        )
        self.store.record_withdrawal(
            WithdrawalAuditEntry(
                event_id="wd-3",
                corridor_id="SZX-LAX",
                carrier_id="AIR-C1",
                reason="retracted_delay",
                policy_version=1,
                withdrawn_at=base_ts + 11005.0,
            )
        )
        after = self.monitor.evaluate_corridor("SZX-LAX", events, as_of_ts_utc=base_ts + 10000.0)
        self.assertEqual(after.window_receipt_count, 2)
        self.assertAlmostEqual(after.active_ontime_rate or 0.0, 1.0, places=6)

    def test_significant_fulfillment_drop_triggers_alert_severity(self) -> None:
        base_ts = 1765100000.0
        base_events = AirrouteEventIntakeService().ingest_batch(
            self._make_receipts("CAN-ORD", base_ts, [(True, 2.0, 20.0)] * 18 + [(False, 45.0, 20.0)] * 2, prefix="b")
        ).accepted
        self.monitor.build_and_store_baseline("CAN-ORD", base_events, as_of_ts_utc=base_ts + 30000.0)

        now_ts = base_ts + 120000.0
        recent_events = AirrouteEventIntakeService().ingest_batch(
            self._make_receipts("CAN-ORD", now_ts, [(True, 5.0, 20.0)] * 5 + [(False, 110.0, 20.0)] * 15, prefix="n")
        ).accepted
        report = self.monitor.evaluate_corridor("CAN-ORD", recent_events, as_of_ts_utc=now_ts + 30000.0)
        self.assertEqual(report.severity, DriftSeverity.ALERT)
        self.assertGreater(report.distribution_divergence, 0.18)

    def test_seasonal_policy_switch_and_rollback_isolate_drift_baselines(self) -> None:
        base_ts = 1765100000.0
        v1_events = AirrouteEventIntakeService().ingest_batch(
            self._make_receipts("PVG-FRA", base_ts, [(True, 2.0, 10.0)] * 12, prefix="v1")
        ).accepted
        self.monitor.build_and_store_baseline("PVG-FRA", v1_events, as_of_ts_utc=base_ts + 20000.0)

        self.store.publish_policy(expected_version=1, overrides={}, season_tag="2026S-SUMMER", note="summer switch")
        degraded = AirrouteEventIntakeService().ingest_batch(
            self._make_receipts("PVG-FRA", base_ts + 100000.0, [(False, 90.0, 10.0)] * 8, prefix="v2")
        ).accepted
        v2_report = self.monitor.evaluate_corridor("PVG-FRA", degraded, as_of_ts_utc=base_ts + 120000.0)
        self.assertEqual(v2_report.policy_version, 2)
        self.assertFalse(v2_report.baseline_available)
        self.assertEqual(v2_report.severity, DriftSeverity.NORMAL)

        self.store.rollback_policy(expected_version=2, target_version=1, note="rollback to winter")
        v1_again = self.monitor.evaluate_corridor("PVG-FRA", degraded, as_of_ts_utc=base_ts + 120000.0)
        self.assertEqual(v1_again.policy_version, 1)
        self.assertTrue(v1_again.baseline_available)
        self.assertEqual(v1_again.severity, DriftSeverity.ALERT)


if __name__ == "__main__":
    unittest.main()
