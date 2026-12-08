"""Recommendation rank arbiter balancing low-fulfillment protection and cold-start exposure."""

from __future__ import annotations

import time
from typing import Sequence

from charter_route_calib.carrier_rank_arbiter.contracts import (
    ArbitrationAction,
    ArbitrationError,
    ArbitrationSlateResult,
    RankCandidateInput,
    RankedCarrierDecision,
)
from charter_route_calib.charter_policy_sqlite import (
    CharterPolicyStore,
    DecisionLedgerEntry,
    PolicySnapshot,
)
from charter_route_calib.corridor_drift_monitor.contracts import DriftSeverity


class CarrierRankArbiterService:
    """Arbitrates charter recommendations with version checks and idempotent ledger persistence."""

    def __init__(self, policy_store: CharterPolicyStore) -> None:
        self._store = policy_store
        self._bound_stamp: tuple[int, int] | None = None
        self._active_policy: PolicySnapshot | None = None

    def _sync_policy(self) -> PolicySnapshot:
        stamp = self._store.get_state_stamp()
        if self._bound_stamp != stamp or self._active_policy is None:
            self._active_policy = self._store.get_active_policy()
            self._bound_stamp = stamp
        return self._active_policy

    def _validate_candidate_version(self, policy: PolicySnapshot, item: RankCandidateInput) -> None:
        versions = {
            "lane_vector": item.lane_vector.policy_version,
            "exposure_estimate": item.exposure_estimate.policy_version,
            "calibration": item.calibration.policy_version,
            "drift_report": item.drift_report.policy_version,
        }
        mismatched = {k: v for k, v in versions.items() if v != policy.version}
        if mismatched:
            raise ArbitrationError(
                f"candidate {item.corridor_id}/{item.carrier_id} version mismatch against v{policy.version}: {mismatched}"
            )

    def _score_candidate(
        self, policy: PolicySnapshot, item: RankCandidateInput
    ) -> tuple[RankedCarrierDecision, bool]:
        cfg = policy.arbiter
        min_ontime = float(cfg.get("min_calibrated_ontime", 0.62))
        max_bonus = float(cfg.get("cold_start_exploration_bonus", 0.11))
        warn_pen = float(cfg.get("drift_penalty_warn", 0.06))
        alert_pen = float(cfg.get("drift_penalty_alert", 0.18))
        ood_pen = float(cfg.get("ood_penalty", 0.35))

        cal = item.calibration
        est = item.exposure_estimate
        drift = item.drift_report

        reasons: list[str] = []
        risk_penalty = 0.0
        exploration_bonus = 0.0

        if drift.severity == DriftSeverity.ALERT:
            risk_penalty += alert_pen
            reasons.append("corridor_drift_alert")
        elif drift.severity == DriftSeverity.WARN:
            risk_penalty += warn_pen
            reasons.append("corridor_drift_warn")

        if item.lane_vector.sentinel_count > 0:
            risk_penalty += 0.12
            reasons.append("sentinel_telemetry_present")

        if cal.is_ood:
            risk_penalty += ood_pen
            reasons.extend(cal.ood_reasons)
            score = max(0.0, cal.calibrated_prob - risk_penalty + 0.05 * item.base_priority_score)
            decision = RankedCarrierDecision(
                rank=0,
                corridor_id=item.corridor_id.upper(),
                carrier_id=item.carrier_id.upper(),
                action=ArbitrationAction.REJECT_OOD,
                final_score=round(score, 6),
                calibrated_ontime_prob=round(cal.calibrated_prob, 6),
                shrunk_ontime_rate=round(est.shrunk_ontime_rate, 6),
                exploration_bonus=0.0,
                risk_penalty=round(risk_penalty, 6),
                is_cold_start=est.is_cold_start,
                is_ood=True,
                drift_severity=drift.severity.value,
                reasons=reasons,
            )
            return decision, True

        if not est.is_cold_start and cal.calibrated_prob < min_ontime:
            risk_penalty += 0.20
            reasons.append(f"below_fulfillment_floor:{cal.calibrated_prob:.3f}<{min_ontime:.3f}")
            score = max(0.0, cal.calibrated_prob - risk_penalty)
            decision = RankedCarrierDecision(
                rank=0,
                corridor_id=item.corridor_id.upper(),
                carrier_id=item.carrier_id.upper(),
                action=ArbitrationAction.BLOCK_LOW_FULFILLMENT,
                final_score=round(score, 6),
                calibrated_ontime_prob=round(cal.calibrated_prob, 6),
                shrunk_ontime_rate=round(est.shrunk_ontime_rate, 6),
                exploration_bonus=0.0,
                risk_penalty=round(risk_penalty, 6),
                is_cold_start=False,
                is_ood=False,
                drift_severity=drift.severity.value,
                reasons=reasons,
            )
            return decision, True

        if est.is_cold_start:
            cold_floor = min_ontime * 0.90
            if cal.calibrated_prob < cold_floor:
                reasons.append("cold_start_below_safety_floor")
                score = max(0.0, cal.calibrated_prob - risk_penalty - 0.10)
                decision = RankedCarrierDecision(
                    rank=0,
                    corridor_id=item.corridor_id.upper(),
                    carrier_id=item.carrier_id.upper(),
                    action=ArbitrationAction.BLOCK_LOW_FULFILLMENT,
                    final_score=round(score, 6),
                    calibrated_ontime_prob=round(cal.calibrated_prob, 6),
                    shrunk_ontime_rate=round(est.shrunk_ontime_rate, 6),
                    exploration_bonus=0.0,
                    risk_penalty=round(risk_penalty + 0.10, 6),
                    is_cold_start=True,
                    is_ood=False,
                    drift_severity=drift.severity.value,
                    reasons=reasons,
                )
                return decision, True
            exploration_bonus = min(max_bonus, 0.45 * est.uncertainty_radius + 0.04)
            action = ArbitrationAction.EXPLORE_COLD_START
            reasons.append("cold_start_discovery_boost")
        elif risk_penalty > 0.0:
            action = ArbitrationAction.DEMOTE_RISK
            reasons.append("proven_carrier_risk_adjusted")
        else:
            action = ArbitrationAction.PROMOTE_PROVEN
            reasons.append("proven_carrier_qualified")

        base_blend = 0.72 * cal.calibrated_prob + 0.23 * est.shrunk_ontime_rate + 0.05 * max(-1.0, min(1.0, item.base_priority_score))
        final_score = max(0.0, min(1.2, base_blend + exploration_bonus - risk_penalty))
        decision = RankedCarrierDecision(
            rank=0,
            corridor_id=item.corridor_id.upper(),
            carrier_id=item.carrier_id.upper(),
            action=action,
            final_score=round(final_score, 6),
            calibrated_ontime_prob=round(cal.calibrated_prob, 6),
            shrunk_ontime_rate=round(est.shrunk_ontime_rate, 6),
            exploration_bonus=round(exploration_bonus, 6),
            risk_penalty=round(risk_penalty, 6),
            is_cold_start=est.is_cold_start,
            is_ood=False,
            drift_severity=drift.severity.value,
            reasons=reasons,
        )
        return decision, False

    def _deserialize_ledger(self, entry: DecisionLedgerEntry) -> ArbitrationSlateResult:
        selected_rows = entry.ranked_carriers
        blocked_rows = entry.summary.get("blocked_candidates") or []
        selected = [
            RankedCarrierDecision(
                rank=int(r["rank"]),
                corridor_id=str(r["corridor_id"]),
                carrier_id=str(r["carrier_id"]),
                action=ArbitrationAction(r["action"]),
                final_score=float(r["final_score"]),
                calibrated_ontime_prob=float(r["calibrated_ontime_prob"]),
                shrunk_ontime_rate=float(r["shrunk_ontime_rate"]),
                exploration_bonus=float(r["exploration_bonus"]),
                risk_penalty=float(r["risk_penalty"]),
                is_cold_start=bool(r["is_cold_start"]),
                is_ood=bool(r["is_ood"]),
                drift_severity=str(r["drift_severity"]),
                reasons=list(r.get("reasons") or []),
            )
            for r in selected_rows
        ]
        blocked = [
            RankedCarrierDecision(
                rank=int(r["rank"]),
                corridor_id=str(r["corridor_id"]),
                carrier_id=str(r["carrier_id"]),
                action=ArbitrationAction(r["action"]),
                final_score=float(r["final_score"]),
                calibrated_ontime_prob=float(r["calibrated_ontime_prob"]),
                shrunk_ontime_rate=float(r["shrunk_ontime_rate"]),
                exploration_bonus=float(r["exploration_bonus"]),
                risk_penalty=float(r["risk_penalty"]),
                is_cold_start=bool(r["is_cold_start"]),
                is_ood=bool(r["is_ood"]),
                drift_severity=str(r["drift_severity"]),
                reasons=list(r.get("reasons") or []),
            )
            for r in blocked_rows
        ]
        return ArbitrationSlateResult(
            decision_key=entry.decision_key,
            policy_version=entry.policy_version,
            revision_epoch=entry.revision_epoch,
            replayed=True,
            selected_slate=selected,
            blocked_candidates=blocked,
            cold_start_slots_used=int(entry.summary.get("cold_start_slots_used", 0)),
            proven_slots_used=int(entry.summary.get("proven_slots_used", 0)),
            summary=dict(entry.summary),
        )

    def arbitrate(
        self,
        decision_key: str,
        candidates: Sequence[RankCandidateInput],
        slate_size: int | None = None,
    ) -> ArbitrationSlateResult:
        if not decision_key or not decision_key.strip():
            raise ArbitrationError("decision_key must be non-empty")
        policy = self._sync_policy()

        existing = self._store.get_decision(decision_key.strip(), policy_version=policy.version)
        if existing is not None:
            return self._deserialize_ledger(existing)

        for item in candidates:
            self._validate_candidate_version(policy, item)

        cfg = policy.arbiter
        target_size = max(1, int(slate_size or cfg.get("slate_size", 5)))
        max_cold_slots = max(0, int(cfg.get("max_cold_start_slots", 2)))

        eligible: list[RankedCarrierDecision] = []
        blocked: list[RankedCarrierDecision] = []
        for item in candidates:
            scored, is_blocked = self._score_candidate(policy, item)
            if is_blocked:
                blocked.append(scored)
            else:
                eligible.append(scored)

        sort_key = lambda d: (-d.final_score, -d.calibrated_ontime_prob, d.corridor_id, d.carrier_id)
        eligible.sort(key=sort_key)
        blocked.sort(key=sort_key)

        chosen: list[RankedCarrierDecision] = []
        overflow: list[RankedCarrierDecision] = []
        cold_used = 0
        proven_used = 0

        for cand in eligible:
            if len(chosen) >= target_size:
                overflow.append(cand)
                continue
            if cand.is_cold_start and cold_used >= max_cold_slots:
                overflow.append(cand)
                continue
            if cand.is_cold_start:
                cold_used += 1
            else:
                proven_used += 1
            chosen.append(cand)

        for cand in overflow:
            if len(chosen) >= target_size:
                break
            if not cand.is_cold_start:
                proven_used += 1
                chosen.append(cand)

        ranked_slate = [
            RankedCarrierDecision(
                rank=idx + 1,
                corridor_id=item.corridor_id,
                carrier_id=item.carrier_id,
                action=item.action,
                final_score=item.final_score,
                calibrated_ontime_prob=item.calibrated_ontime_prob,
                shrunk_ontime_rate=item.shrunk_ontime_rate,
                exploration_bonus=item.exploration_bonus,
                risk_penalty=item.risk_penalty,
                is_cold_start=item.is_cold_start,
                is_ood=item.is_ood,
                drift_severity=item.drift_severity,
                reasons=item.reasons,
            )
            for idx, item in enumerate(chosen)
        ]

        corridors = sorted({c.corridor_id.upper() for c in candidates}) or ["ALL"]
        summary = {
            "candidate_count": len(candidates),
            "selected_count": len(ranked_slate),
            "blocked_count": len(blocked),
            "cold_start_slots_used": cold_used,
            "proven_slots_used": proven_used,
            "blocked_candidates": [b.to_dict() for b in blocked],
        }
        entry = DecisionLedgerEntry(
            decision_key=decision_key.strip(),
            policy_version=policy.version,
            revision_epoch=policy.revision_epoch,
            corridor_scope=",".join(corridors[:6]),
            ranked_carriers=[r.to_dict() for r in ranked_slate],
            summary=summary,
            created_at=time.time(),
            replayed=False,
        )
        persisted = self._store.record_decision_idempotent(entry)
        if persisted.replayed:
            return self._deserialize_ledger(persisted)

        return ArbitrationSlateResult(
            decision_key=persisted.decision_key,
            policy_version=persisted.policy_version,
            revision_epoch=persisted.revision_epoch,
            replayed=False,
            selected_slate=ranked_slate,
            blocked_candidates=blocked,
            cold_start_slots_used=cold_used,
            proven_slots_used=proven_used,
            summary=summary,
        )
