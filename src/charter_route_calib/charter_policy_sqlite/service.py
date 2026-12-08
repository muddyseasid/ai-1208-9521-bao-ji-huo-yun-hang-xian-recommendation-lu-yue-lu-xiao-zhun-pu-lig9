"""SQLite WAL backing store for policy versions, drift baselines, and decision ledger."""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from charter_route_calib.charter_policy_sqlite.contracts import (
    DecisionLedgerEntry,
    DriftBaselineRecord,
    PolicyConflictError,
    PolicyNotFoundError,
    PolicySnapshot,
    PolicyStorageError,
    WithdrawalAuditEntry,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS policy_versions (
    version INTEGER PRIMARY KEY,
    season_tag TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    parent_version INTEGER,
    note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_state (
    state_key TEXT PRIMARY KEY,
    active_version INTEGER NOT NULL,
    revision_epoch INTEGER NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_baselines (
    policy_version INTEGER NOT NULL,
    corridor_id TEXT NOT NULL,
    ontime_rate REAL NOT NULL,
    mean_delay_min REAL NOT NULL,
    std_delay_min REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    bucket_dist_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (policy_version, corridor_id)
);

CREATE TABLE IF NOT EXISTS decision_snapshots (
    decision_key TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    revision_epoch INTEGER NOT NULL,
    corridor_scope TEXT NOT NULL,
    ranked_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (decision_key, policy_version)
);

CREATE TABLE IF NOT EXISTS withdrawal_audit (
    event_id TEXT PRIMARY KEY,
    corridor_id TEXT NOT NULL,
    carrier_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    withdrawn_at REAL NOT NULL
);
"""


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class CharterPolicyStore:
    """Thread-safe SQLite WAL registry for policy versions and idempotent snapshots."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def initialize_default(self, default_payload: dict[str, Any], note: str = "bootstrap") -> PolicySnapshot:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                state = self._conn.execute(
                    "SELECT active_version, revision_epoch FROM runtime_state WHERE state_key = 'active'"
                ).fetchone()
                if state is not None:
                    self._conn.execute("COMMIT;")
                    return self.get_active_policy()
                now = time.time()
                validated = PolicySnapshot.from_payload(
                    version=1,
                    revision_epoch=1,
                    payload=default_payload,
                    created_at=now,
                    note=note,
                    parent_version=None,
                )
                self._conn.execute(
                    """
                    INSERT INTO policy_versions (version, season_tag, payload_json, parent_version, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        1,
                        validated.season_tag,
                        json.dumps(validated.to_payload(), sort_keys=True),
                        None,
                        note,
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO runtime_state (state_key, active_version, revision_epoch, updated_at)
                    VALUES ('active', ?, ?, ?)
                    """,
                    (1, 1, now),
                )
                self._conn.execute("COMMIT;")
                return validated
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_state_stamp(self) -> tuple[int, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_version, revision_epoch FROM runtime_state WHERE state_key = 'active'"
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError("no active policy initialized")
            return int(row["active_version"]), int(row["revision_epoch"])

    def get_active_policy(self) -> PolicySnapshot:
        with self._lock:
            active_version, revision_epoch = self.get_state_stamp()
            return self._load_policy(active_version, revision_epoch)

    def get_policy(self, version: int) -> PolicySnapshot:
        with self._lock:
            _, revision_epoch = self.get_state_stamp()
            return self._load_policy(int(version), revision_epoch)

    def _load_policy(self, version: int, revision_epoch: int) -> PolicySnapshot:
        row = self._conn.execute(
            """
            SELECT version, season_tag, payload_json, parent_version, note, created_at
            FROM policy_versions WHERE version = ?
            """,
            (version,),
        ).fetchone()
        if row is None:
            raise PolicyNotFoundError(f"policy version {version} not found")
        payload = json.loads(row["payload_json"])
        payload["season_tag"] = row["season_tag"]
        return PolicySnapshot.from_payload(
            version=int(row["version"]),
            revision_epoch=revision_epoch,
            payload=payload,
            created_at=float(row["created_at"]),
            note=str(row["note"]),
            parent_version=None if row["parent_version"] is None else int(row["parent_version"]),
        )

    def list_versions(self) -> list[dict[str, Any]]:
        with self._lock:
            active_version, revision_epoch = self.get_state_stamp()
            rows = self._conn.execute(
                """
                SELECT version, season_tag, parent_version, note, created_at
                FROM policy_versions ORDER BY version ASC
                """
            ).fetchall()
            return [
                {
                    "version": int(r["version"]),
                    "season_tag": str(r["season_tag"]),
                    "parent_version": r["parent_version"],
                    "note": str(r["note"]),
                    "created_at": float(r["created_at"]),
                    "is_active": int(r["version"]) == active_version,
                    "revision_epoch": revision_epoch,
                }
                for r in rows
            ]

    def publish_policy(
        self,
        expected_version: int,
        overrides: dict[str, Any],
        season_tag: str | None = None,
        note: str = "",
    ) -> PolicySnapshot:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                state = self._conn.execute(
                    "SELECT active_version, revision_epoch FROM runtime_state WHERE state_key = 'active'"
                ).fetchone()
                if state is None:
                    raise PolicyNotFoundError("no active policy initialized")
                current_version = int(state["active_version"])
                current_epoch = int(state["revision_epoch"])
                if current_version != int(expected_version):
                    raise PolicyConflictError(
                        f"version mismatch: expected {expected_version}, active is {current_version}"
                    )
                base_policy = self._load_policy(current_version, current_epoch)
                merged_payload = _deep_merge(base_policy.to_payload(), overrides or {})
                if season_tag:
                    merged_payload["season_tag"] = season_tag
                max_row = self._conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM policy_versions").fetchone()
                next_version = int(max_row["mv"]) + 1
                next_epoch = current_epoch + 1
                now = time.time()
                snapshot = PolicySnapshot.from_payload(
                    version=next_version,
                    revision_epoch=next_epoch,
                    payload=merged_payload,
                    created_at=now,
                    note=note,
                    parent_version=current_version,
                )
                self._conn.execute(
                    """
                    INSERT INTO policy_versions (version, season_tag, payload_json, parent_version, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        next_version,
                        snapshot.season_tag,
                        json.dumps(snapshot.to_payload(), sort_keys=True),
                        current_version,
                        note,
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    UPDATE runtime_state
                    SET active_version = ?, revision_epoch = ?, updated_at = ?
                    WHERE state_key = 'active'
                    """,
                    (next_version, next_epoch, now),
                )
                self._conn.execute("COMMIT;")
                return snapshot
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        note: str = "rollback",
    ) -> PolicySnapshot:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                state = self._conn.execute(
                    "SELECT active_version, revision_epoch FROM runtime_state WHERE state_key = 'active'"
                ).fetchone()
                if state is None:
                    raise PolicyNotFoundError("no active policy initialized")
                current_version = int(state["active_version"])
                current_epoch = int(state["revision_epoch"])
                if current_version != int(expected_version):
                    raise PolicyConflictError(
                        f"rollback conflict: expected {expected_version}, active is {current_version}"
                    )
                exists = self._conn.execute(
                    "SELECT version FROM policy_versions WHERE version = ?",
                    (int(target_version),),
                ).fetchone()
                if exists is None:
                    raise PolicyNotFoundError(f"target version {target_version} does not exist")
                next_epoch = current_epoch + 1
                now = time.time()
                self._conn.execute(
                    """
                    UPDATE runtime_state
                    SET active_version = ?, revision_epoch = ?, updated_at = ?
                    WHERE state_key = 'active'
                    """,
                    (int(target_version), next_epoch, now),
                )
                self._conn.execute("COMMIT;")
                return self._load_policy(int(target_version), next_epoch)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def bump_revision_epoch(self) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                state = self._conn.execute(
                    "SELECT revision_epoch FROM runtime_state WHERE state_key = 'active'"
                ).fetchone()
                if state is None:
                    raise PolicyNotFoundError("no active policy initialized")
                next_epoch = int(state["revision_epoch"]) + 1
                self._conn.execute(
                    "UPDATE runtime_state SET revision_epoch = ?, updated_at = ? WHERE state_key = 'active'",
                    (next_epoch, time.time()),
                )
                self._conn.execute("COMMIT;")
                return next_epoch
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def upsert_drift_baseline(self, record: DriftBaselineRecord) -> None:
        with self._lock:
            now = record.updated_at or time.time()
            self._conn.execute(
                """
                INSERT INTO drift_baselines (
                    policy_version, corridor_id, ontime_rate, mean_delay_min,
                    std_delay_min, sample_count, bucket_dist_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(policy_version, corridor_id) DO UPDATE SET
                    ontime_rate = excluded.ontime_rate,
                    mean_delay_min = excluded.mean_delay_min,
                    std_delay_min = excluded.std_delay_min,
                    sample_count = excluded.sample_count,
                    bucket_dist_json = excluded.bucket_dist_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.policy_version,
                    record.corridor_id,
                    record.ontime_rate,
                    record.mean_delay_min,
                    record.std_delay_min,
                    record.sample_count,
                    json.dumps(record.bucket_distribution),
                    now,
                ),
            )

    def get_drift_baseline(self, policy_version: int, corridor_id: str) -> DriftBaselineRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT policy_version, corridor_id, ontime_rate, mean_delay_min,
                       std_delay_min, sample_count, bucket_dist_json, updated_at
                FROM drift_baselines WHERE policy_version = ? AND corridor_id = ?
                """,
                (int(policy_version), corridor_id),
            ).fetchone()
            if row is None:
                return None
            return DriftBaselineRecord(
                policy_version=int(row["policy_version"]),
                corridor_id=str(row["corridor_id"]),
                ontime_rate=float(row["ontime_rate"]),
                mean_delay_min=float(row["mean_delay_min"]),
                std_delay_min=float(row["std_delay_min"]),
                sample_count=int(row["sample_count"]),
                bucket_distribution=[float(x) for x in json.loads(row["bucket_dist_json"])],
                updated_at=float(row["updated_at"]),
            )

    def list_drift_baselines(self, policy_version: int) -> list[DriftBaselineRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT policy_version, corridor_id, ontime_rate, mean_delay_min,
                       std_delay_min, sample_count, bucket_dist_json, updated_at
                FROM drift_baselines WHERE policy_version = ? ORDER BY corridor_id ASC
                """,
                (int(policy_version),),
            ).fetchall()
            return [
                DriftBaselineRecord(
                    policy_version=int(r["policy_version"]),
                    corridor_id=str(r["corridor_id"]),
                    ontime_rate=float(r["ontime_rate"]),
                    mean_delay_min=float(r["mean_delay_min"]),
                    std_delay_min=float(r["std_delay_min"]),
                    sample_count=int(r["sample_count"]),
                    bucket_distribution=[float(x) for x in json.loads(r["bucket_dist_json"])],
                    updated_at=float(r["updated_at"]),
                )
                for r in rows
            ]

    def record_decision_idempotent(self, entry: DecisionLedgerEntry) -> DecisionLedgerEntry:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    """
                    SELECT decision_key, policy_version, revision_epoch, corridor_scope,
                           ranked_json, summary_json, created_at
                    FROM decision_snapshots
                    WHERE decision_key = ? AND policy_version = ?
                    """,
                    (entry.decision_key, entry.policy_version),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT;")
                    return DecisionLedgerEntry(
                        decision_key=str(existing["decision_key"]),
                        policy_version=int(existing["policy_version"]),
                        revision_epoch=int(existing["revision_epoch"]),
                        corridor_scope=str(existing["corridor_scope"]),
                        ranked_carriers=json.loads(existing["ranked_json"]),
                        summary=json.loads(existing["summary_json"]),
                        created_at=float(existing["created_at"]),
                        replayed=True,
                    )
                self._conn.execute(
                    """
                    INSERT INTO decision_snapshots (
                        decision_key, policy_version, revision_epoch, corridor_scope,
                        ranked_json, summary_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.decision_key,
                        entry.policy_version,
                        entry.revision_epoch,
                        entry.corridor_scope,
                        json.dumps(entry.ranked_carriers, sort_keys=True),
                        json.dumps(entry.summary, sort_keys=True),
                        entry.created_at,
                    ),
                )
                self._conn.execute("COMMIT;")
                return entry
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_decision(
        self, decision_key: str, policy_version: int | None = None
    ) -> DecisionLedgerEntry | None:
        with self._lock:
            if policy_version is None:
                row = self._conn.execute(
                    """
                    SELECT decision_key, policy_version, revision_epoch, corridor_scope,
                           ranked_json, summary_json, created_at
                    FROM decision_snapshots
                    WHERE decision_key = ?
                    ORDER BY policy_version DESC LIMIT 1
                    """,
                    (decision_key,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT decision_key, policy_version, revision_epoch, corridor_scope,
                           ranked_json, summary_json, created_at
                    FROM decision_snapshots
                    WHERE decision_key = ? AND policy_version = ?
                    """,
                    (decision_key, int(policy_version)),
                ).fetchone()
            if row is None:
                return None
            return DecisionLedgerEntry(
                decision_key=str(row["decision_key"]),
                policy_version=int(row["policy_version"]),
                revision_epoch=int(row["revision_epoch"]),
                corridor_scope=str(row["corridor_scope"]),
                ranked_carriers=json.loads(row["ranked_json"]),
                summary=json.loads(row["summary_json"]),
                created_at=float(row["created_at"]),
                replayed=False,
            )

    def list_decisions(self, limit: int = 20) -> list[DecisionLedgerEntry]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT decision_key, policy_version, revision_epoch, corridor_scope,
                       ranked_json, summary_json, created_at
                FROM decision_snapshots
                ORDER BY created_at DESC LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [
                DecisionLedgerEntry(
                    decision_key=str(r["decision_key"]),
                    policy_version=int(r["policy_version"]),
                    revision_epoch=int(r["revision_epoch"]),
                    corridor_scope=str(r["corridor_scope"]),
                    ranked_carriers=json.loads(r["ranked_json"]),
                    summary=json.loads(r["summary_json"]),
                    created_at=float(r["created_at"]),
                    replayed=False,
                )
                for r in rows
            ]

    def record_withdrawal(self, entry: WithdrawalAuditEntry) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO withdrawal_audit (
                        event_id, corridor_id, carrier_id, reason, policy_version, withdrawn_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.event_id,
                        entry.corridor_id,
                        entry.carrier_id,
                        entry.reason,
                        entry.policy_version,
                        entry.withdrawn_at,
                    ),
                )
                inserted = cur.rowcount > 0
                if inserted:
                    self._conn.execute(
                        "UPDATE runtime_state SET revision_epoch = revision_epoch + 1, updated_at = ? WHERE state_key = 'active'",
                        (time.time(),),
                    )
                self._conn.execute("COMMIT;")
                return inserted
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def is_withdrawn(self, event_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM withdrawal_audit WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            return row is not None

    def list_withdrawals(self) -> list[WithdrawalAuditEntry]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, corridor_id, carrier_id, reason, policy_version, withdrawn_at
                FROM withdrawal_audit ORDER BY withdrawn_at ASC
                """
            ).fetchall()
            return [
                WithdrawalAuditEntry(
                    event_id=str(r["event_id"]),
                    corridor_id=str(r["corridor_id"]),
                    carrier_id=str(r["carrier_id"]),
                    reason=str(r["reason"]),
                    policy_version=int(r["policy_version"]),
                    withdrawn_at=float(r["withdrawn_at"]),
                )
                for r in rows
            ]
