"""Unit tests for charter_policy_sqlite WAL store, optimistic locks, and ledger isolation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from charter_route_calib.charter_policy_sqlite import (
    CharterPolicyStore,
    DecisionLedgerEntry,
    DriftBaselineRecord,
    PolicyConflictError,
    PolicyNotFoundError,
    WithdrawalAuditEntry,
)
from charter_route_calib.coordinator import load_default_config


class TestCharterPolicySqlite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "charter_test.sqlite3"
        self.store = CharterPolicyStore(self.db_path)
        self.store.initialize_default(load_default_config())

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_wal_mode_enabled_and_bootstrap_idempotent(self) -> None:
        self.assertEqual(self.store.journal_mode(), "wal")
        again = self.store.initialize_default(load_default_config())
        self.assertEqual(again.version, 1)
        self.assertEqual(len(self.store.list_versions()), 1)

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        v2 = self.store.publish_policy(expected_version=1, overrides={"prior_fulfillment_rate": 0.86})
        self.assertEqual(v2.version, 2)
        with self.assertRaises(PolicyConflictError):
            self.store.publish_policy(expected_version=1, overrides={"prior_fulfillment_rate": 0.80})
        with self.assertRaises(PolicyConflictError):
            self.store.rollback_policy(expected_version=1, target_version=1)

    def test_publish_and_rollback_increment_revision_epoch(self) -> None:
        v1, e1 = self.store.get_state_stamp()
        v2 = self.store.publish_policy(expected_version=v1, overrides={"max_ipw_weight": 8.0}, season_tag="2026S")
        self.assertEqual(v2.version, 2)
        self.assertEqual(v2.revision_epoch, e1 + 1)

        rolled = self.store.rollback_policy(expected_version=2, target_version=1)
        self.assertEqual(rolled.version, 1)
        self.assertEqual(rolled.revision_epoch, e1 + 2)
        with self.assertRaises(PolicyNotFoundError):
            self.store.rollback_policy(expected_version=1, target_version=99)

    def test_drift_baselines_isolated_by_policy_version(self) -> None:
        self.store.upsert_drift_baseline(
            DriftBaselineRecord(
                policy_version=1,
                corridor_id="PVG-FRA",
                ontime_rate=0.91,
                mean_delay_min=8.0,
                std_delay_min=4.0,
                sample_count=50,
                bucket_distribution=[0.90, 0.06, 0.04],
                updated_at=1000.0,
            )
        )
        self.store.publish_policy(expected_version=1, overrides={}, season_tag="2026S")
        self.assertIsNone(self.store.get_drift_baseline(2, "PVG-FRA"))
        self.store.upsert_drift_baseline(
            DriftBaselineRecord(
                policy_version=2,
                corridor_id="PVG-FRA",
                ontime_rate=0.79,
                mean_delay_min=22.0,
                std_delay_min=11.0,
                sample_count=40,
                bucket_distribution=[0.78, 0.14, 0.08],
                updated_at=2000.0,
            )
        )
        b1 = self.store.get_drift_baseline(1, "PVG-FRA")
        b2 = self.store.get_drift_baseline(2, "PVG-FRA")
        assert b1 is not None and b2 is not None
        self.assertAlmostEqual(b1.ontime_rate, 0.91, places=6)
        self.assertAlmostEqual(b2.ontime_rate, 0.79, places=6)

    def test_decision_ledger_idempotent_per_key_and_version(self) -> None:
        entry1 = DecisionLedgerEntry(
            decision_key="slate-42",
            policy_version=1,
            revision_epoch=1,
            corridor_scope="PVG-FRA",
            ranked_carriers=[{"rank": 1, "carrier_id": "AIR-1"}],
            summary={"selected_count": 1},
            created_at=100.0,
        )
        saved = self.store.record_decision_idempotent(entry1)
        dup = self.store.record_decision_idempotent(
            DecisionLedgerEntry(
                decision_key="slate-42",
                policy_version=1,
                revision_epoch=1,
                corridor_scope="PVG-FRA",
                ranked_carriers=[{"rank": 1, "carrier_id": "AIR-OTHER"}],
                summary={"selected_count": 1},
                created_at=200.0,
            )
        )
        self.assertFalse(saved.replayed)
        self.assertTrue(dup.replayed)
        self.assertEqual(dup.ranked_carriers[0]["carrier_id"], "AIR-1")

        self.store.publish_policy(expected_version=1, overrides={})
        v2_entry = self.store.record_decision_idempotent(
            DecisionLedgerEntry(
                decision_key="slate-42",
                policy_version=2,
                revision_epoch=2,
                corridor_scope="PVG-FRA",
                ranked_carriers=[{"rank": 1, "carrier_id": "AIR-2"}],
                summary={"selected_count": 1},
                created_at=300.0,
            )
        )
        self.assertFalse(v2_entry.replayed)
        self.assertEqual(self.store.get_decision("slate-42", policy_version=1).ranked_carriers[0]["carrier_id"], "AIR-1")
        self.assertEqual(self.store.get_decision("slate-42", policy_version=2).ranked_carriers[0]["carrier_id"], "AIR-2")

    def test_withdrawal_audit_is_idempotent_and_bumps_revision_epoch(self) -> None:
        _, epoch_before = self.store.get_state_stamp()
        entry = WithdrawalAuditEntry(
            event_id="rec-77",
            corridor_id="HKG-AMS",
            carrier_id="AIR-K",
            reason="carrier_dispute",
            policy_version=1,
            withdrawn_at=1765120000.0,
        )
        first = self.store.record_withdrawal(entry)
        second = self.store.record_withdrawal(entry)
        _, epoch_after = self.store.get_state_stamp()
        self.assertTrue(first)
        self.assertFalse(second)
        self.assertTrue(self.store.is_withdrawn("rec-77"))
        self.assertEqual(epoch_after, epoch_before + 1)
        self.assertEqual(len(self.store.list_withdrawals()), 1)


if __name__ == "__main__":
    unittest.main()
