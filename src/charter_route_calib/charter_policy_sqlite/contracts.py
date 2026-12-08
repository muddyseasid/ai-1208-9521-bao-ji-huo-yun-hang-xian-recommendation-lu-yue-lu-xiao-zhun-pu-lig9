"""Data contracts and errors for versioned charter calibration policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PolicyStorageError(RuntimeError):
    """Base error raised by the SQLite policy and ledger store."""


class PolicyConflictError(PolicyStorageError):
    """Raised when optimistic version locking rejects a stale write."""


class PolicyNotFoundError(PolicyStorageError):
    """Raised when a requested policy version or snapshot does not exist."""


@dataclass(frozen=True)
class PolicySnapshot:
    version: int
    season_tag: str
    revision_epoch: int
    propensity_by_slot: dict[int, float]
    propensity_floor: float
    max_ipw_weight: float
    prior_fulfillment_rate: float
    shrinkage_prior_strength: float
    norm_anchors: dict[str, dict[str, float]]
    calibration: dict[str, Any]
    drift: dict[str, Any]
    arbiter: dict[str, Any]
    created_at: float
    note: str = ""
    parent_version: int | None = None

    def propensity_for_slot(self, slot_position: int) -> float:
        slot = max(1, int(slot_position))
        if slot in self.propensity_by_slot:
            raw = float(self.propensity_by_slot[slot])
        elif self.propensity_by_slot:
            max_slot = max(self.propensity_by_slot)
            tail = float(self.propensity_by_slot[max_slot])
            decay = 0.85 ** max(0, slot - max_slot)
            raw = tail * decay
        else:
            raw = self.propensity_floor
        return max(self.propensity_floor, min(1.0, raw))

    def to_payload(self) -> dict[str, Any]:
        return {
            "season_tag": self.season_tag,
            "propensity_by_slot": {str(k): float(v) for k, v in sorted(self.propensity_by_slot.items())},
            "propensity_floor": float(self.propensity_floor),
            "max_ipw_weight": float(self.max_ipw_weight),
            "prior_fulfillment_rate": float(self.prior_fulfillment_rate),
            "shrinkage_prior_strength": float(self.shrinkage_prior_strength),
            "norm_anchors": {
                k: {"center": float(v["center"]), "scale": float(v["scale"])}
                for k, v in self.norm_anchors.items()
            },
            "calibration": dict(self.calibration),
            "drift": dict(self.drift),
            "arbiter": dict(self.arbiter),
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.to_payload()
        data.update(
            {
                "version": self.version,
                "revision_epoch": self.revision_epoch,
                "created_at": self.created_at,
                "note": self.note,
                "parent_version": self.parent_version,
            }
        )
        return data

    @classmethod
    def from_payload(
        cls,
        version: int,
        revision_epoch: int,
        payload: dict[str, Any],
        created_at: float,
        note: str = "",
        parent_version: int | None = None,
    ) -> "PolicySnapshot":
        raw_slots = payload.get("propensity_by_slot") or {}
        slots = {int(k): float(v) for k, v in raw_slots.items()}
        floor = float(payload.get("propensity_floor", 0.08))
        if not (0.0 < floor <= 1.0):
            raise PolicyStorageError("propensity_floor must be in (0, 1]")
        max_weight = float(payload.get("max_ipw_weight", 12.5))
        if max_weight < 1.0:
            raise PolicyStorageError("max_ipw_weight must be >= 1.0")
        prior_rate = float(payload.get("prior_fulfillment_rate", 0.84))
        if not (0.0 < prior_rate < 1.0):
            raise PolicyStorageError("prior_fulfillment_rate must be in (0, 1)")
        strength = float(payload.get("shrinkage_prior_strength", 18.0))
        if strength < 0.0:
            raise PolicyStorageError("shrinkage_prior_strength must be >= 0.0")
        return cls(
            version=version,
            season_tag=str(payload.get("season_tag", "default")),
            revision_epoch=revision_epoch,
            propensity_by_slot=slots,
            propensity_floor=floor,
            max_ipw_weight=max_weight,
            prior_fulfillment_rate=prior_rate,
            shrinkage_prior_strength=strength,
            norm_anchors=dict(payload.get("norm_anchors") or {}),
            calibration=dict(payload.get("calibration") or {}),
            drift=dict(payload.get("drift") or {}),
            arbiter=dict(payload.get("arbiter") or {}),
            created_at=created_at,
            note=note,
            parent_version=parent_version,
        )


@dataclass(frozen=True)
class DriftBaselineRecord:
    policy_version: int
    corridor_id: str
    ontime_rate: float
    mean_delay_min: float
    std_delay_min: float
    sample_count: int
    bucket_distribution: list[float] = field(default_factory=list)
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "corridor_id": self.corridor_id,
            "ontime_rate": self.ontime_rate,
            "mean_delay_min": self.mean_delay_min,
            "std_delay_min": self.std_delay_min,
            "sample_count": self.sample_count,
            "bucket_distribution": list(self.bucket_distribution),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class DecisionLedgerEntry:
    decision_key: str
    policy_version: int
    revision_epoch: int
    corridor_scope: str
    ranked_carriers: list[dict[str, Any]]
    summary: dict[str, Any]
    created_at: float
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_key": self.decision_key,
            "policy_version": self.policy_version,
            "revision_epoch": self.revision_epoch,
            "corridor_scope": self.corridor_scope,
            "ranked_carriers": list(self.ranked_carriers),
            "summary": dict(self.summary),
            "created_at": self.created_at,
            "replayed": self.replayed,
        }


@dataclass(frozen=True)
class WithdrawalAuditEntry:
    event_id: str
    corridor_id: str
    carrier_id: str
    reason: str
    policy_version: int
    withdrawn_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "corridor_id": self.corridor_id,
            "carrier_id": self.carrier_id,
            "reason": self.reason,
            "policy_version": self.policy_version,
            "withdrawn_at": self.withdrawn_at,
        }
