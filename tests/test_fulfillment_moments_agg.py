"""Unit tests for fulfillment_moments_agg numerical stability and merge invariance."""

from __future__ import annotations

import math
import random
import unittest

from charter_route_calib.airroute_event_intake import AirrouteEventIntakeService
from charter_route_calib.fulfillment_moments_agg import (
    FulfillmentMomentsService,
    RunningMomentAccumulator,
    merge_accumulators,
    merge_many_accumulators,
)


class TestFulfillmentMomentsAgg(unittest.TestCase):
    def test_high_offset_variance_avoids_catastrophic_cancellation(self) -> None:
        from decimal import Decimal

        base = 1e9
        offsets = [-0.4, -0.2, 0.0, 0.2, 0.4, -0.3, 0.3, -0.1, 0.1, 0.0]
        values = [base + d for d in offsets]
        dec_vals = [Decimal(v) for v in values]
        dec_mean = sum(dec_vals) / Decimal(len(dec_vals))
        exact_var = float(sum((x - dec_mean) ** 2 for x in dec_vals) / Decimal(len(dec_vals)))

        acc = RunningMomentAccumulator.from_values(values)
        snap = acc.snapshot()
        self.assertAlmostEqual(snap.mean, base, places=6)
        self.assertAlmostEqual(snap.population_variance, exact_var, places=12)
        self.assertAlmostEqual(snap.population_variance, 0.06, places=7)
        self.assertGreater(snap.std_dev, 0.0)

    def test_constant_channel_zero_variance_safe_zscore(self) -> None:
        acc = RunningMomentAccumulator.from_values([8850.0] * 40)
        snap = acc.snapshot()
        self.assertTrue(snap.is_constant())
        self.assertEqual(snap.population_variance, 0.0)
        self.assertEqual(snap.std_dev, 0.0)
        self.assertEqual(snap.safe_zscore(8850.0), 0.0)
        self.assertEqual(snap.safe_zscore(9100.0), 0.0)

    def test_permutation_and_random_chunk_merge_equivalence(self) -> None:
        rng = random.Random(9521)
        base_vals = [1e9 + rng.uniform(-5.0, 5.0) for _ in range(120)]
        single_stream = RunningMomentAccumulator.from_values(base_vals).snapshot()

        for _ in range(15):
            perm = list(base_vals)
            rng.shuffle(perm)
            chunks: list[RunningMomentAccumulator] = []
            idx = 0
            while idx < len(perm):
                step = rng.randint(1, 13)
                chunks.append(RunningMomentAccumulator.from_values(perm[idx : idx + step]))
                idx += step
            merged = merge_many_accumulators(chunks).snapshot()
            self.assertEqual(single_stream.count, merged.count)
            self.assertAlmostEqual(single_stream.mean, merged.mean, places=6)
            self.assertAlmostEqual(single_stream.population_variance, merged.population_variance, places=9)
            self.assertAlmostEqual(single_stream.sample_variance, merged.sample_variance, places=9)

    def test_service_level_parallel_chunk_merge_matches_single_stream(self) -> None:
        intake = AirrouteEventIntakeService()
        raw = [
            {
                "event_id": f"m-ev-{i}",
                "corridor_id": "PVG-FRA",
                "carrier_id": "AIR-C1" if i % 2 == 0 else "AIR-C2",
                "slot_position": (i % 4) + 1,
                "event_kind": "receipt",
                "event_time": 1765100000.0 + i * 300.0,
                "arrival_time": 1765100020.0 + i * 300.0,
                "on_time": (i % 5 != 0),
                "delay_minutes": 1e9 + (0.0 if i % 5 != 0 else 42.5 + i * 0.1),
                "features": {"distance_km": 8850.0 + (i % 7) * 12.5},
            }
            for i in range(60)
        ]
        events = intake.ingest_batch(raw).accepted

        full_svc = FulfillmentMomentsService()
        full_svc.ingest_events(events)

        part_a = FulfillmentMomentsService()
        part_b = FulfillmentMomentsService()
        part_c = FulfillmentMomentsService()
        part_a.ingest_events(events[:17])
        part_b.ingest_events(events[17:41])
        part_c.ingest_events(events[41:])
        part_a.merge_from(part_b)
        part_a.merge_from(part_c)

        rep_full = full_svc.get_corridor_report("PVG-FRA")
        rep_merged = part_a.get_corridor_report("PVG-FRA")
        self.assertEqual(rep_full.event_count, rep_merged.event_count)
        self.assertAlmostEqual(rep_full.fulfillment_moments.mean, rep_merged.fulfillment_moments.mean, places=12)
        self.assertAlmostEqual(rep_full.delay_moments.population_variance, rep_merged.delay_moments.population_variance, places=8)
        self.assertAlmostEqual(
            rep_full.feature_moments["distance_km"].std_dev,
            rep_merged.feature_moments["distance_km"].std_dev,
            places=10,
        )

    def test_missing_and_sentinel_features_excluded_from_moments(self) -> None:
        intake = AirrouteEventIntakeService()
        batch = intake.ingest_batch(
            [
                {
                    "event_id": "ok-1",
                    "corridor_id": "CAN-ORD",
                    "carrier_id": "AIR-M",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1765100000.0,
                    "on_time": True,
                    "features": {"payload_kg": 40000.0},
                },
                {
                    "event_id": "ok-2",
                    "corridor_id": "CAN-ORD",
                    "carrier_id": "AIR-M",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1765100100.0,
                    "on_time": True,
                    "features": {"payload_kg": 50000.0},
                },
                {
                    "event_id": "dirty-3",
                    "corridor_id": "CAN-ORD",
                    "carrier_id": "AIR-M",
                    "slot_position": 1,
                    "event_kind": "receipt",
                    "event_time": 1765100200.0,
                    "on_time": True,
                    "features": {"payload_kg": -9999.0, "ground_dwell_min": None},
                },
            ]
        )
        svc = FulfillmentMomentsService()
        svc.ingest_events(batch.accepted)
        rep = svc.get_corridor_report("CAN-ORD")
        self.assertEqual(rep.feature_moments["payload_kg"].count, 2)
        self.assertAlmostEqual(rep.feature_moments["payload_kg"].mean, 45000.0, places=6)
        self.assertNotIn("ground_dwell_min", rep.feature_moments)

    def test_recompute_after_receipt_withdrawal_updates_moments(self) -> None:
        intake = AirrouteEventIntakeService()
        intake.ingest_batch(
            [
                {"event_id": "r1", "corridor_id": "SZX-LAX", "carrier_id": "AIR-1", "slot_position": 1, "event_kind": "receipt", "event_time": 100.0, "on_time": True, "delay_minutes": 2.0},
                {"event_id": "r2", "corridor_id": "SZX-LAX", "carrier_id": "AIR-1", "slot_position": 1, "event_kind": "receipt", "event_time": 200.0, "on_time": False, "delay_minutes": 180.0},
            ]
        )
        svc = FulfillmentMomentsService()
        svc.recompute_from_events(intake.active_events())
        self.assertAlmostEqual(svc.get_corridor_report("SZX-LAX").fulfillment_moments.mean, 0.5, places=6)

        intake.ingest_batch(
            [
                {"event_id": "w1", "corridor_id": "SZX-LAX", "carrier_id": "AIR-1", "slot_position": 1, "event_kind": "withdrawal", "target_event_id": "r2", "event_time": 300.0},
            ]
        )
        svc.recompute_from_events(intake.active_events())
        rep = svc.get_corridor_report("SZX-LAX")
        self.assertEqual(rep.fulfillment_moments.count, 1)
        self.assertAlmostEqual(rep.fulfillment_moments.mean, 1.0, places=6)
        self.assertAlmostEqual(merge_accumulators(RunningMomentAccumulator(), RunningMomentAccumulator.from_values([2.0])).snapshot().mean, 2.0)


if __name__ == "__main__":
    unittest.main()
