"""End-to-end coordinator wiring all eight charter calibration subpackages."""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Iterable, Sequence

from charter_route_calib.airroute_event_intake import (
    AirrouteEventIntakeService,
    EventKind,
    classify_measurement,
    parse_timestamp_utc,
)
from charter_route_calib.carrier_rank_arbiter import (
    ArbitrationSlateResult,
    CarrierRankArbiterService,
    RankCandidateInput,
)
from charter_route_calib.charter_policy_sqlite import (
    CharterPolicyStore,
    DecisionLedgerEntry,
    PolicyConflictError,
    PolicySnapshot,
    WithdrawalAuditEntry,
)
from charter_route_calib.corridor_drift_monitor import (
    CorridorDriftMonitorService,
    CorridorDriftReport,
)
from charter_route_calib.exposure_ipw_debiaser import ExposureIpwDebiaserService
from charter_route_calib.fulfillment_moments_agg import (
    FulfillmentMomentsService,
    RunningMomentAccumulator,
    merge_many_accumulators,
)
from charter_route_calib.lane_scale_normalizer import LaneScaleNormalizerService
from charter_route_calib.ontime_prob_calibrator import (
    OntimeProbCalibratorService,
    stable_logistic,
    stable_slate_weights,
)

FALLBACK_CONFIG: dict[str, Any] = {
    "season_tag": "2026W-CARGO",
    "propensity_by_slot": {
        "1": 0.92,
        "2": 0.76,
        "3": 0.61,
        "4": 0.48,
        "5": 0.37,
        "6": 0.28,
        "7": 0.21,
        "8": 0.16,
    },
    "propensity_floor": 0.08,
    "max_ipw_weight": 12.5,
    "prior_fulfillment_rate": 0.84,
    "shrinkage_prior_strength": 18.0,
    "norm_anchors": {
        "distance_km": {"center": 7800.0, "scale": 2400.0},
        "payload_kg": {"center": 42000.0, "scale": 18000.0},
        "ground_dwell_min": {"center": 195.0, "scale": 75.0},
        "utilization_ratio": {"center": 0.78, "scale": 0.14},
    },
    "calibration": {
        "slope": 1.15,
        "intercept": -0.08,
        "temperature": 1.05,
        "logit_clip": 40.0,
        "ood_z_threshold": 4.2,
        "ood_missing_ratio_threshold": 0.5,
        "ood_confidence_cap": 0.52,
        "reliability_knots": [
            [-6.0, 0.015],
            [-2.0, 0.14],
            [0.0, 0.5],
            [2.0, 0.86],
            [6.0, 0.985],
        ],
    },
    "drift": {
        "window_seconds": 86400,
        "bucket_seconds": 14400,
        "min_bucket_samples": 3,
        "smoothing_alpha": 1.0,
        "warn_divergence": 0.08,
        "alert_divergence": 0.18,
        "warn_mean_shift_z": 2.2,
        "alert_mean_shift_z": 3.5,
    },
    "arbiter": {
        "min_calibrated_ontime": 0.62,
        "cold_start_impression_cap": 20,
        "cold_start_exploration_bonus": 0.11,
        "max_cold_start_slots": 2,
        "drift_penalty_warn": 0.06,
        "drift_penalty_alert": 0.18,
        "ood_penalty": 0.35,
        "slate_size": 5,
    },
}


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    env_path = os.environ.get("CHARTER_CONFIG_PATH")
    candidates = [
        Path(config_path) if config_path else None,
        Path(env_path) if env_path else None,
        Path(__file__).resolve().parents[2] / "config" / "defaults.json",
        Path.cwd() / "config" / "defaults.json",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(json.dumps(FALLBACK_CONFIG))


class CharterCalibrationCoordinator:
    """Coordinates policy state propagation across intake, stats, debiasing, calibration, drift, and ranking."""

    def __init__(self, data_dir: str | Path, config_path: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "charter_calib.sqlite3"
        self._lock = threading.RLock()

        self.store = CharterPolicyStore(self.db_path)
        self.store.initialize_default(load_default_config(config_path))

        self.intake = AirrouteEventIntakeService()
        self.moments = FulfillmentMomentsService()
        self.normalizer = LaneScaleNormalizerService(self.store)
        self.debiaser = ExposureIpwDebiaserService(self.store)
        self.calibrator = OntimeProbCalibratorService(self.store)
        self.drift_monitor = CorridorDriftMonitorService(self.store)
        self.arbiter = CarrierRankArbiterService(self.store)

    def close(self) -> None:
        with self._lock:
            self.store.close()

    def _rehydrate_online_views(self) -> None:
        active = self.intake.active_events()
        self.moments.recompute_from_events(active)
        self.normalizer.fit_events(active, reset_online=True)
        self.debiaser.rebuild_from_events(active)

    def ingest_events(self, raw_records: Iterable[dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            policy = self.store.get_active_policy()
            batch = self.intake.ingest_batch(raw_records)
            rebuilt = False

            for withdrawal in batch.withdrawals:
                if withdrawal.target_event_id:
                    inserted = self.store.record_withdrawal(
                        WithdrawalAuditEntry(
                            event_id=withdrawal.target_event_id,
                            corridor_id=withdrawal.corridor_id,
                            carrier_id=withdrawal.carrier_id,
                            reason=withdrawal.withdrawal_reason or "late_receipt_retracted",
                            policy_version=policy.version,
                            withdrawn_at=withdrawal.arrival_ts_utc,
                        )
                    )
                    if inserted:
                        rebuilt = True

            if rebuilt:
                self._rehydrate_online_views()
            else:
                for event in batch.accepted:
                    self.moments.ingest_event(event)
                    self.normalizer.observe_event(event)
                    self.debiaser.ingest_event(event)

            return {
                "ok": True,
                "policy_version": self.store.get_state_stamp()[0],
                "revision_epoch": self.store.get_state_stamp()[1],
                "rebuilt_after_withdrawal": rebuilt,
                **batch.to_dict(),
            }

    def snapshot_drift_baselines(self, corridors: Sequence[str], as_of_ts_utc: float | None = None) -> list[dict[str, Any]]:
        with self._lock:
            events = self.intake.active_events()
            records = [
                self.drift_monitor.build_and_store_baseline(cid, events, as_of_ts_utc=as_of_ts_utc, causal=True)
                for cid in corridors
            ]
            return [r.to_dict() for r in records]

    def publish_policy(
        self,
        expected_version: int,
        overrides: dict[str, Any],
        season_tag: str | None = None,
        note: str = "",
    ) -> PolicySnapshot:
        with self._lock:
            snap = self.store.publish_policy(
                expected_version=expected_version,
                overrides=overrides,
                season_tag=season_tag,
                note=note,
            )
            self._rehydrate_online_views()
            return snap

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        note: str = "rollback",
    ) -> PolicySnapshot:
        with self._lock:
            snap = self.store.rollback_policy(
                expected_version=expected_version,
                target_version=target_version,
                note=note,
            )
            self._rehydrate_online_views()
            return snap

    def drift_status(
        self,
        corridor_id: str | None = None,
        as_of_ts_utc: float | None = None,
        causal: bool = True,
    ) -> list[CorridorDriftReport]:
        with self._lock:
            events = self.intake.active_events()
            cutoff = float(as_of_ts_utc) if as_of_ts_utc is not None else (
                max((e.event_ts_utc for e in events), default=time.time())
            )
            if corridor_id:
                corridors = [corridor_id.upper()]
            else:
                corridors = sorted({e.corridor_id for e in events})
            return [
                self.drift_monitor.evaluate_corridor(cid, events, as_of_ts_utc=cutoff, causal=causal)
                for cid in corridors
            ]

    def evaluate_ranking(
        self,
        decision_key: str,
        candidates: Sequence[dict[str, Any]],
        as_of_ts_utc: float | str | None = None,
        slate_size: int | None = None,
        causal: bool = True,
    ) -> ArbitrationSlateResult:
        with self._lock:
            events = self.intake.active_events()
            if as_of_ts_utc is None:
                cutoff = max((e.event_ts_utc for e in events), default=time.time())
            else:
                cutoff = parse_timestamp_utc(as_of_ts_utc)

            drift_cache: dict[str, CorridorDriftReport] = {}
            rank_inputs: list[RankCandidateInput] = []
            for raw in candidates:
                corridor_id = str(raw["corridor_id"]).strip().upper()
                carrier_id = str(raw["carrier_id"]).strip().upper()
                raw_logit = float(raw.get("raw_logit", 0.5))
                base_priority = float(raw.get("base_priority_score", 0.0))
                raw_features = raw.get("features") or {}
                measurements = {
                    str(name): classify_measurement(str(name), val)
                    for name, val in raw_features.items()
                }
                lane_vector = self.normalizer.normalize_measurements(corridor_id, carrier_id, measurements)
                exposure_est = self.debiaser.estimate_route(corridor_id, carrier_id)
                calibration = self.calibrator.calibrate_candidate(raw_logit, lane_vector, exposure_est)
                if corridor_id not in drift_cache:
                    drift_cache[corridor_id] = self.drift_monitor.evaluate_corridor(
                        corridor_id, events, as_of_ts_utc=cutoff, causal=causal
                    )
                rank_inputs.append(
                    RankCandidateInput(
                        corridor_id=corridor_id,
                        carrier_id=carrier_id,
                        lane_vector=lane_vector,
                        exposure_estimate=exposure_est,
                        calibration=calibration,
                        drift_report=drift_cache[corridor_id],
                        base_priority_score=base_priority,
                    )
                )

            return self.arbiter.arbitrate(
                decision_key=decision_key,
                candidates=rank_inputs,
                slate_size=slate_size,
            )

    def get_decision(
        self, decision_key: str, policy_version: int | None = None
    ) -> DecisionLedgerEntry | None:
        with self._lock:
            return self.store.get_decision(decision_key, policy_version=policy_version)

    def run_demo(self) -> dict[str, Any]:
        base_ts = 1765152000.0
        records: list[dict[str, Any]] = []
        routes = [
            ("PVG-FRA", "AIR-LHT-C", 1, 0.91, 8850.0, 52000.0, 170.0, 0.84, "km", "kg", "min"),
            ("PVG-FRA", "AIR-SINO-X", 6, 0.94, 4778.6, 52.0, 2.8, 82.0, "nm", "ton", "hr"),
            ("SZX-LAX", "AIR-PAC-LOW", 1, 0.42, 7250.0, 110231.0, 310.0, 0.89, "mi", "lb", "min"),
            ("HKG-AMS", "AIR-KLM-C", 2, 0.88, 9280.0, 48000.0, 185.0, 0.81, "km", "kg", "min"),
            ("CKG-LGG", "AIR-COLD-01", 7, 1.00, 8150.0, 36000.0, 200.0, 0.72, "km", "kg", "min"),
        ]
        ev_idx = 1
        for cid, carrier, slot, rate, dist, payload, dwell, util, du, pu, tu in routes:
            count = 3 if carrier == "AIR-COLD-01" else 28
            for k in range(count):
                on_time = (k / max(1, count)) < rate
                ts = base_ts + k * 1800.0
                util_unit = "pct" if util > 2.0 else "ratio"
                records.append(
                    {
                        "event_id": f"demo-ev-{ev_idx}",
                        "corridor_id": cid,
                        "carrier_id": carrier,
                        "slot_position": slot,
                        "event_kind": "receipt",
                        "event_time": ts,
                        "arrival_time": ts + (7200.0 if k % 9 == 0 else 120.0),
                        "on_time": on_time,
                        "delay_minutes": 4.0 if on_time else 82.0,
                        "features": {
                            "distance_km": {"value": dist + (k % 5) * 15.0, "unit": du},
                            "payload_kg": {"value": payload + (k % 4) * 100.0, "unit": pu},
                            "ground_dwell_min": {"value": dwell + (k % 3) * 5.0, "unit": tu},
                            "utilization_ratio": {"value": util, "unit": util_unit},
                        },
                    }
                )
                ev_idx += 1

        intake_summary = self.ingest_events(records)
        baselines = self.snapshot_drift_baselines(["PVG-FRA", "SZX-LAX", "HKG-AMS", "CKG-LGG"], as_of_ts_utc=base_ts + 70000.0)

        candidates = [
            {
                "corridor_id": "PVG-FRA",
                "carrier_id": "AIR-SINO-X",
                "raw_logit": 2.1,
                "features": {
                    "distance_km": {"value": 4780.0, "unit": "nm"},
                    "payload_kg": {"value": 52.0, "unit": "ton"},
                    "ground_dwell_min": {"value": 2.9, "unit": "hr"},
                    "utilization_ratio": 0.82,
                },
            },
            {
                "corridor_id": "PVG-FRA",
                "carrier_id": "AIR-LHT-C",
                "raw_logit": 1.9,
                "features": {
                    "distance_km": 8850.0,
                    "payload_kg": 52000.0,
                    "ground_dwell_min": 170.0,
                    "utilization_ratio": 0.84,
                },
            },
            {
                "corridor_id": "SZX-LAX",
                "carrier_id": "AIR-PAC-LOW",
                "raw_logit": -0.6,
                "features": {
                    "distance_km": 11660.0,
                    "payload_kg": 50000.0,
                    "ground_dwell_min": 310.0,
                    "utilization_ratio": 0.89,
                },
            },
            {
                "corridor_id": "CKG-LGG",
                "carrier_id": "AIR-COLD-01",
                "raw_logit": 1.4,
                "features": {
                    "distance_km": 8150.0,
                    "payload_kg": 36000.0,
                    "ground_dwell_min": 200.0,
                    "utilization_ratio": 0.72,
                },
            },
            {
                "corridor_id": "HKG-AMS",
                "carrier_id": "AIR-OOD-SPIKE",
                "raw_logit": 900.0,
                "features": {
                    "distance_km": 9280.0,
                    "payload_kg": -9999.0,
                    "ground_dwell_min": 9500.0,
                    "utilization_ratio": None,
                },
            },
        ]
        decision_v1 = self.evaluate_ranking("demo-req-001", candidates, as_of_ts_utc=base_ts + 72000.0)
        replayed_v1 = self.evaluate_ranking("demo-req-001", candidates, as_of_ts_utc=base_ts + 72000.0)

        active = self.store.get_active_policy()
        v2 = self.publish_policy(
            expected_version=active.version,
            overrides={"arbiter": {"cold_start_exploration_bonus": 0.14}},
            season_tag="2026S-PEAK",
            note="demo season switch",
        )
        decision_v2 = self.evaluate_ranking("demo-req-001", candidates, as_of_ts_utc=base_ts + 72000.0)
        rolled = self.rollback_policy(expected_version=v2.version, target_version=active.version, note="demo rollback")

        return {
            "ok": True,
            "intake": intake_summary,
            "baselines_stored": len(baselines),
            "decision_v1": decision_v1.to_dict(),
            "idempotent_replay_hit": replayed_v1.replayed,
            "published_version": v2.version,
            "decision_v2_version": decision_v2.policy_version,
            "rolled_back_to": rolled.version,
            "drift_reports": [r.to_dict() for r in self.drift_status(as_of_ts_utc=base_ts + 72000.0)],
        }

    def run_benchmark(self, items: int = 600) -> dict[str, Any]:
        count = max(50, int(items))
        rng = random.Random(202611)
        corridors = ["PVG-FRA", "SZX-LAX", "HKG-AMS", "CAN-ORD", "CGO-LUX", "NGB-NRT"]
        carriers = ["AIR-ALPHA", "AIR-BETA", "AIR-GAMMA", "AIR-DELTA", "AIR-EPSILON"]
        base_ts = 1765200000.0

        tracemalloc.start()
        t_start = time.perf_counter()
        ingest_latencies_ms: list[float] = []
        chunk_size = 50
        for offset in range(0, count, chunk_size):
            batch = []
            for idx in range(offset, min(count, offset + chunk_size)):
                cid = corridors[idx % len(corridors)]
                carrier = carriers[(idx // len(corridors)) % len(carriers)]
                ts = base_ts + idx * 60.0
                on_time = rng.random() < (0.86 if carrier != "AIR-DELTA" else 0.55)
                batch.append(
                    {
                        "event_id": f"bench-{idx}",
                        "corridor_id": cid,
                        "carrier_id": carrier,
                        "slot_position": (idx % 8) + 1,
                        "event_kind": "receipt",
                        "event_time": ts,
                        "arrival_time": ts + rng.uniform(5.0, 900.0),
                        "on_time": on_time,
                        "delay_minutes": rng.uniform(0.0, 12.0) if on_time else rng.uniform(35.0, 140.0),
                        "features": {
                            "distance_km": 6500.0 + rng.uniform(-900.0, 2600.0),
                            "payload_kg": 35000.0 + rng.uniform(-12000.0, 24000.0),
                            "ground_dwell_min": 180.0 + rng.uniform(-50.0, 90.0),
                            "utilization_ratio": rng.uniform(0.55, 0.96),
                        },
                    }
                )
            t0 = time.perf_counter()
            self.ingest_events(batch)
            ingest_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        self.snapshot_drift_baselines(corridors, as_of_ts_utc=base_ts + count * 60.0)
        rank_latencies_ms: list[float] = []
        for q in range(25):
            candidates = [
                {
                    "corridor_id": corridors[(q + j) % len(corridors)],
                    "carrier_id": carriers[j % len(carriers)],
                    "raw_logit": rng.uniform(-1.5, 3.0),
                    "features": {
                        "distance_km": 7800.0 + rng.uniform(-500.0, 500.0),
                        "payload_kg": 42000.0 + rng.uniform(-4000.0, 4000.0),
                        "ground_dwell_min": 195.0 + rng.uniform(-30.0, 30.0),
                        "utilization_ratio": rng.uniform(0.65, 0.92),
                    },
                }
                for j in range(5)
            ]
            t0 = time.perf_counter()
            self.evaluate_ranking(f"bench-q-{q}", candidates, as_of_ts_utc=base_ts + count * 60.0)
            rank_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        elapsed_sec = max(1e-6, time.perf_counter() - t_start)
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        all_lat = sorted(ingest_latencies_ms + rank_latencies_ms)
        p95_idx = min(len(all_lat) - 1, int(math.ceil(0.95 * len(all_lat))) - 1)
        return {
            "ok": True,
            "items_processed": count,
            "ranking_queries": len(rank_latencies_ms),
            "elapsed_ms": round(elapsed_sec * 1000.0, 3),
            "throughput_items_per_sec": round(count / elapsed_sec, 2),
            "p95_op_latency_ms": round(all_lat[p95_idx], 3),
            "current_memory_kib": round(current_mem / 1024.0, 2),
            "peak_memory_kib": round(peak_mem / 1024.0, 2),
        }

    def run_fuzz(self, seed: int = 42, iterations: int = 40) -> dict[str, Any]:
        rng = random.Random(int(seed))
        iters = max(5, int(iterations))
        checks = {
            "chunk_merge_equivalence": True,
            "affine_scale_shift_invariance": True,
            "extreme_logit_stability": True,
            "degenerate_drift_safety": True,
            "optimistic_lock_and_rollback": True,
        }
        quarantined_total = 0

        for _ in range(iters):
            base_offset = 1e9
            vals = [base_offset + rng.uniform(-0.25, 0.25) for _ in range(rng.randint(8, 30))]
            stream_acc = RunningMomentAccumulator.from_values(vals)
            shuffled = list(vals)
            rng.shuffle(shuffled)
            chunks = []
            idx = 0
            while idx < len(shuffled):
                step = rng.randint(1, 5)
                chunks.append(RunningMomentAccumulator.from_values(shuffled[idx : idx + step]))
                idx += step
            merged_snap = merge_many_accumulators(chunks).snapshot()
            stream_snap = stream_acc.snapshot()
            if (
                abs(stream_snap.mean - merged_snap.mean) > 1e-6
                or abs(stream_snap.population_variance - merged_snap.population_variance) > 1e-9
            ):
                checks["chunk_merge_equivalence"] = False

            scale_a = rng.uniform(0.05, 50.0)
            shift_b = rng.uniform(-5000.0, 5000.0)
            raw_series = [rng.uniform(100.0, 900.0) for _ in range(12)]
            acc_orig = RunningMomentAccumulator.from_values(raw_series).snapshot()
            acc_aff = RunningMomentAccumulator.from_values([scale_a * x + shift_b for x in raw_series]).snapshot()
            q_val = rng.uniform(100.0, 900.0)
            if abs(acc_orig.safe_zscore(q_val) - acc_aff.safe_zscore(scale_a * q_val + shift_b)) > 1e-9:
                checks["affine_scale_shift_invariance"] = False

            extreme_logits = [rng.uniform(-1500.0, 1500.0) for _ in range(6)]
            probs = [stable_logistic(x) for x in extreme_logits]
            weights, log_part = stable_slate_weights(extreme_logits, temperature=rng.uniform(0.5, 3.0))
            if (
                any(not math.isfinite(p) or p < 0.0 or p > 1.0 for p in probs)
                or not math.isfinite(log_part)
                or abs(sum(weights) - 1.0) > 1e-9
            ):
                checks["extreme_logit_stability"] = False

        bad_batch = self.ingest_events(
            [
                {"event_id": "fuzz-bad-1", "corridor_id": "PVG-FRA", "carrier_id": "AIR-X", "event_time": 1000, "arrival_time": 500, "on_time": True},
                {"event_id": "fuzz-bad-2", "corridor_id": "", "carrier_id": "AIR-X", "event_time": 1000, "on_time": True},
                {"event_id": "fuzz-good-1", "corridor_id": "FUZZ-DEGEN", "carrier_id": "AIR-Z", "slot_position": 2, "event_kind": "receipt", "event_time": 1765300000.0, "arrival_time": 1765300060.0, "on_time": True, "delay_minutes": 0.0},
            ]
        )
        quarantined_total += bad_batch["quarantined_count"]

        empty_drift = self.drift_monitor.evaluate_corridor("EMPTY-CORRIDOR", self.intake.active_events(), as_of_ts_utc=1765303600.0)
        all_ontime_drift = self.drift_monitor.evaluate_corridor("FUZZ-DEGEN", self.intake.active_events(), as_of_ts_utc=1765303600.0)
        if not (math.isfinite(empty_drift.distribution_divergence) and math.isfinite(all_ontime_drift.distribution_divergence)):
            checks["degenerate_drift_safety"] = False

        active = self.store.get_active_policy()
        try:
            self.publish_policy(expected_version=active.version + 99, overrides={"prior_fulfillment_rate": 0.8})
            checks["optimistic_lock_and_rollback"] = False
        except PolicyConflictError:
            pass
        v_next = self.publish_policy(expected_version=active.version, overrides={"prior_fulfillment_rate": 0.81}, note="fuzz publish")
        v_back = self.rollback_policy(expected_version=v_next.version, target_version=active.version, note="fuzz rollback")
        if v_back.version != active.version:
            checks["optimistic_lock_and_rollback"] = False

        return {
            "ok": all(checks.values()),
            "seed": int(seed),
            "iterations": iters,
            "quarantined_events": quarantined_total,
            "checks": checks,
        }
