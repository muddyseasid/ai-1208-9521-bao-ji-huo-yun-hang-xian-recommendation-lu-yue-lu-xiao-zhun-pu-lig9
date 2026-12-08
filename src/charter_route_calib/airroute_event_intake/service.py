"""Air charter event stream ingestion, timezone normalization, and missingness classification."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from charter_route_calib.airroute_event_intake.contracts import (
    EventKind,
    FeatureMeasurement,
    IntakeBatchResult,
    IntakeValidationError,
    MissingnessState,
    NormalizedCharterEvent,
)

FIXED_TZ_OFFSETS: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "Z": 0,
    "CST": 8 * 3600,
    "HKT": 8 * 3600,
    "SGT": 8 * 3600,
    "JST": 9 * 3600,
    "CET": 1 * 3600,
    "CEST": 2 * 3600,
    "EST": -5 * 3600,
    "EDT": -4 * 3600,
    "PST": -8 * 3600,
    "PDT": -7 * 3600,
}

CANONICAL_FEATURE_UNITS: dict[str, str] = {
    "distance_km": "km",
    "payload_kg": "kg",
    "ground_dwell_min": "min",
    "utilization_ratio": "ratio",
}

UNIT_FACTORS: dict[tuple[str, str], float] = {
    ("km", "km"): 1.0,
    ("nm", "km"): 1.852,
    ("nmi", "km"): 1.852,
    ("mi", "km"): 1.609344,
    ("m", "km"): 0.001,
    ("kg", "kg"): 1.0,
    ("ton", "kg"): 1000.0,
    ("tonne", "kg"): 1000.0,
    ("t", "kg"): 1000.0,
    ("lb", "kg"): 0.45359237,
    ("lbs", "kg"): 0.45359237,
    ("min", "min"): 1.0,
    ("mins", "min"): 1.0,
    ("hr", "min"): 60.0,
    ("hrs", "min"): 60.0,
    ("h", "min"): 60.0,
    ("sec", "min"): 1.0 / 60.0,
    ("s", "min"): 1.0 / 60.0,
    ("ratio", "ratio"): 1.0,
    ("pct", "ratio"): 0.01,
    ("%", "ratio"): 0.01,
}

SENTINEL_NUMBERS: set[float] = {
    -999.0,
    -9999.0,
    -99999.0,
    -999999.0,
    999999.0,
    9999999.0,
}

SENTINEL_STRINGS: set[str] = {
    "SENTINEL",
    "STUCK",
    "SENSOR_STUCK",
    "SENSOR_FAULT",
    "ERR_SENSOR",
    "FF00",
    "LOCKED",
}

MISSING_STRINGS: set[str] = {
    "",
    "NA",
    "N/A",
    "NONE",
    "NULL",
    "NAN",
    "MISSING",
    "UNMEASURED",
    "-",
}


def _resolve_timezone(tz_name: str | None) -> timezone | ZoneInfo:
    if not tz_name:
        return timezone.utc
    key = tz_name.strip()
    upper = key.upper()
    if upper in FIXED_TZ_OFFSETS:
        return timezone(timedelta(seconds=FIXED_TZ_OFFSETS[upper]))
    if len(key) in {5, 6} and key[0] in {"+", "-"}:
        sign = 1 if key[0] == "+" else -1
        clean = key[1:].replace(":", "")
        if len(clean) == 4 and clean.isdigit():
            hours = int(clean[:2])
            minutes = int(clean[2:])
            return timezone(timedelta(seconds=sign * (hours * 3600 + minutes * 60)))
    try:
        return ZoneInfo(key)
    except ZoneInfoNotFoundError as exc:
        raise IntakeValidationError(f"unsupported timezone: {tz_name}") from exc


def parse_timestamp_utc(value: Any, default_tz: str = "UTC") -> float:
    if isinstance(value, bool) or value is None:
        raise IntakeValidationError("timestamp is required")
    if isinstance(value, (int, float)):
        ts = float(value)
        if not math.isfinite(ts):
            raise IntakeValidationError("non-finite epoch timestamp")
        return ts
    if not isinstance(value, str):
        raise IntakeValidationError(f"unsupported timestamp type: {type(value).__name__}")
    raw = value.strip()
    if not raw:
        raise IntakeValidationError("empty timestamp string")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise IntakeValidationError(f"invalid ISO-8601 timestamp: {value}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_resolve_timezone(default_tz))
    return dt.astimezone(timezone.utc).timestamp()


def convert_to_canonical_unit(feature_name: str, value: float, source_unit: str | None) -> tuple[float, str, str]:
    canonical = CANONICAL_FEATURE_UNITS.get(feature_name, source_unit or "unit")
    unit = (source_unit or canonical).strip().lower()
    if canonical == unit:
        return float(value), unit, canonical
    factor = UNIT_FACTORS.get((unit, canonical))
    if factor is None:
        raise IntakeValidationError(f"cannot convert feature {feature_name} from unit '{unit}' to '{canonical}'")
    return float(value) * factor, unit, canonical


def classify_measurement(feature_name: str, raw_entry: Any) -> FeatureMeasurement:
    canonical = CANONICAL_FEATURE_UNITS.get(feature_name, "unit")
    source_unit = canonical
    explicit_state: str | None = None
    value_candidate = raw_entry
    if isinstance(raw_entry, dict):
        source_unit = str(raw_entry.get("unit") or canonical).strip().lower()
        explicit_state = str(raw_entry.get("state") or raw_entry.get("status") or "").strip().lower()
        if raw_entry.get("stuck") is True or explicit_state in {"stuck", "sensor_stuck_sentinel", "sentinel"}:
            return FeatureMeasurement(
                name=feature_name,
                value=None,
                state=MissingnessState.SENSOR_STUCK_SENTINEL,
                source_unit=source_unit,
                canonical_unit=canonical,
                raw_token=str(raw_entry.get("value")),
            )
        if explicit_state in {"missing", "missing_not_measured", "unmeasured"}:
            return FeatureMeasurement(
                name=feature_name,
                value=None,
                state=MissingnessState.MISSING_NOT_MEASURED,
                source_unit=source_unit,
                canonical_unit=canonical,
                raw_token=None,
            )
        value_candidate = raw_entry.get("value")

    if value_candidate is None or isinstance(value_candidate, bool):
        return FeatureMeasurement(
            name=feature_name,
            value=None,
            state=MissingnessState.MISSING_NOT_MEASURED,
            source_unit=source_unit,
            canonical_unit=canonical,
            raw_token=None,
        )

    if isinstance(value_candidate, str):
        token = value_candidate.strip()
        upper = token.upper()
        if upper in SENTINEL_STRINGS:
            return FeatureMeasurement(
                name=feature_name,
                value=None,
                state=MissingnessState.SENSOR_STUCK_SENTINEL,
                source_unit=source_unit,
                canonical_unit=canonical,
                raw_token=token,
            )
        if upper in MISSING_STRINGS:
            return FeatureMeasurement(
                name=feature_name,
                value=None,
                state=MissingnessState.MISSING_NOT_MEASURED,
                source_unit=source_unit,
                canonical_unit=canonical,
                raw_token=token,
            )
        try:
            numeric = float(token)
        except ValueError:
            return FeatureMeasurement(
                name=feature_name,
                value=None,
                state=MissingnessState.SENSOR_STUCK_SENTINEL,
                source_unit=source_unit,
                canonical_unit=canonical,
                raw_token=token,
            )
    elif isinstance(value_candidate, (int, float)):
        numeric = float(value_candidate)
    else:
        raise IntakeValidationError(f"unsupported measurement type for {feature_name}")

    if not math.isfinite(numeric):
        return FeatureMeasurement(
            name=feature_name,
            value=None,
            state=MissingnessState.MISSING_NOT_MEASURED,
            source_unit=source_unit,
            canonical_unit=canonical,
            raw_token=str(numeric),
        )
    if numeric in SENTINEL_NUMBERS:
        return FeatureMeasurement(
            name=feature_name,
            value=None,
            state=MissingnessState.SENSOR_STUCK_SENTINEL,
            source_unit=source_unit,
            canonical_unit=canonical,
            raw_token=str(numeric),
        )
    converted, used_unit, canon_unit = convert_to_canonical_unit(feature_name, numeric, source_unit)
    if feature_name in {"distance_km", "payload_kg", "ground_dwell_min"} and converted < 0.0:
        return FeatureMeasurement(
            name=feature_name,
            value=None,
            state=MissingnessState.SENSOR_STUCK_SENTINEL,
            source_unit=used_unit,
            canonical_unit=canon_unit,
            raw_token=str(numeric),
        )
    if feature_name == "utilization_ratio" and (converted < -0.5 or converted > 2.5):
        return FeatureMeasurement(
            name=feature_name,
            value=None,
            state=MissingnessState.SENSOR_STUCK_SENTINEL,
            source_unit=used_unit,
            canonical_unit=canon_unit,
            raw_token=str(numeric),
        )
    return FeatureMeasurement(
        name=feature_name,
        value=converted,
        state=MissingnessState.OBSERVED,
        source_unit=used_unit,
        canonical_unit=canon_unit,
        raw_token=None,
    )


class AirrouteEventIntakeService:
    """Ingests charter recommendation events with causal time checks and withdrawal tracking."""

    def __init__(
        self,
        late_threshold_sec: float = 3600.0,
        clock_skew_tolerance_sec: float = 5.0,
    ) -> None:
        self.late_threshold_sec = float(late_threshold_sec)
        self.clock_skew_tolerance_sec = float(clock_skew_tolerance_sec)
        self._events_by_id: dict[str, NormalizedCharterEvent] = {}
        self._ordered_events: list[NormalizedCharterEvent] = []
        self._withdrawn_ids: set[str] = set()

    def normalize_record(self, raw: dict[str, Any]) -> NormalizedCharterEvent:
        if not isinstance(raw, dict):
            raise IntakeValidationError("event payload must be a JSON object")
        event_id = str(raw.get("event_id") or "").strip()
        corridor_id = str(raw.get("corridor_id") or "").strip().upper()
        carrier_id = str(raw.get("carrier_id") or "").strip().upper()
        if not event_id or not corridor_id or not carrier_id:
            raise IntakeValidationError("event_id, corridor_id, and carrier_id are required")

        kind_raw = str(raw.get("event_kind") or "receipt").strip().lower()
        try:
            event_kind = EventKind(kind_raw)
        except ValueError as exc:
            raise IntakeValidationError(f"unsupported event_kind: {kind_raw}") from exc

        slot_raw = raw.get("slot_position", 1)
        if isinstance(slot_raw, bool) or not isinstance(slot_raw, int) or slot_raw < 1:
            raise IntakeValidationError("slot_position must be a positive integer")

        source_tz = str(raw.get("timezone") or raw.get("source_tz") or "UTC")
        event_ts = parse_timestamp_utc(raw.get("event_time"), default_tz=source_tz)
        arrival_raw = raw.get("arrival_time")
        arrival_ts = event_ts if arrival_raw is None else parse_timestamp_utc(arrival_raw, default_tz=source_tz)
        if arrival_ts + self.clock_skew_tolerance_sec < event_ts:
            raise IntakeValidationError("arrival_time precedes event_time beyond clock tolerance")
        is_late = (arrival_ts - event_ts) > self.late_threshold_sec

        on_time: bool | None = None
        delay_minutes: float | None = None
        if event_kind == EventKind.RECEIPT:
            if "on_time" not in raw or raw["on_time"] is None:
                raise IntakeValidationError("receipt event requires boolean on_time")
            if not isinstance(raw["on_time"], bool):
                raise IntakeValidationError("on_time must be boolean")
            on_time = raw["on_time"]
            if raw.get("delay_minutes") is not None:
                delay_val = float(raw["delay_minutes"])
                if not math.isfinite(delay_val):
                    raise IntakeValidationError("delay_minutes must be finite")
                delay_minutes = delay_val

        target_event_id = None
        withdrawal_reason = ""
        if event_kind == EventKind.WITHDRAWAL:
            target_event_id = str(raw.get("target_event_id") or "").strip()
            if not target_event_id:
                raise IntakeValidationError("withdrawal event requires target_event_id")
            withdrawal_reason = str(raw.get("reason") or "late_receipt_retracted")

        raw_logit = None
        if raw.get("raw_logit") is not None:
            logit_val = float(raw["raw_logit"])
            if not math.isfinite(logit_val):
                raise IntakeValidationError("raw_logit must be finite")
            raw_logit = logit_val

        raw_features = raw.get("features") or {}
        if not isinstance(raw_features, dict):
            raise IntakeValidationError("features must be an object")
        measurements = {
            str(k): classify_measurement(str(k), v)
            for k, v in raw_features.items()
        }

        return NormalizedCharterEvent(
            event_id=event_id,
            corridor_id=corridor_id,
            carrier_id=carrier_id,
            slot_position=slot_raw,
            event_kind=event_kind,
            event_ts_utc=event_ts,
            arrival_ts_utc=arrival_ts,
            is_late_arrival=is_late,
            on_time=on_time,
            delay_minutes=delay_minutes,
            features=measurements,
            target_event_id=target_event_id,
            source_tz=source_tz,
            raw_logit=raw_logit,
            withdrawal_reason=withdrawal_reason,
        )

    def ingest_batch(self, raw_records: Iterable[dict[str, Any]]) -> IntakeBatchResult:
        accepted: list[NormalizedCharterEvent] = []
        quarantined: list[dict[str, Any]] = []
        withdrawals: list[NormalizedCharterEvent] = []
        late_count = 0
        sentinel_hits = 0

        for idx, record in enumerate(raw_records):
            try:
                event = self.normalize_record(record)
            except (IntakeValidationError, ValueError, TypeError) as exc:
                quarantined.append(
                    {
                        "index": idx,
                        "event_id": record.get("event_id") if isinstance(record, dict) else None,
                        "error": str(exc),
                    }
                )
                continue

            if event.is_late_arrival:
                late_count += 1
            sentinel_hits += sum(
                1 for m in event.features.values() if m.state == MissingnessState.SENSOR_STUCK_SENTINEL
            )

            if event.event_kind == EventKind.WITHDRAWAL and event.target_event_id:
                self._withdrawn_ids.add(event.target_event_id)
                withdrawals.append(event)
                self._events_by_id[event.event_id] = event
                self._ordered_events.append(event)
                continue

            if event.event_id in self._events_by_id:
                quarantined.append(
                    {
                        "index": idx,
                        "event_id": event.event_id,
                        "error": "duplicate event_id",
                    }
                )
                continue

            self._events_by_id[event.event_id] = event
            self._ordered_events.append(event)
            accepted.append(event)

        return IntakeBatchResult(
            accepted=accepted,
            quarantined=quarantined,
            withdrawals=withdrawals,
            late_count=late_count,
            sentinel_hits=sentinel_hits,
        )

    def mark_withdrawn(self, target_event_id: str) -> None:
        self._withdrawn_ids.add(target_event_id)

    def events_observable_as_of(
        self,
        as_of_ts_utc: float,
        corridor_id: str | None = None,
        kinds: set[EventKind] | None = None,
    ) -> list[NormalizedCharterEvent]:
        """Causal view: only events that occurred AND arrived by as_of_ts_utc, excluding withdrawn receipts."""
        withdrawn_by_cutoff = {
            e.target_event_id
            for e in self._ordered_events
            if e.event_kind == EventKind.WITHDRAWAL
            and e.target_event_id
            and e.arrival_ts_utc <= as_of_ts_utc
        }
        result: list[NormalizedCharterEvent] = []
        for event in self._ordered_events:
            if event.event_kind == EventKind.WITHDRAWAL:
                continue
            if event.event_id in withdrawn_by_cutoff:
                continue
            if event.event_ts_utc > as_of_ts_utc or event.arrival_ts_utc > as_of_ts_utc:
                continue
            if corridor_id and event.corridor_id != corridor_id.upper():
                continue
            if kinds and event.event_kind not in kinds:
                continue
            result.append(event)
        return sorted(result, key=lambda e: (e.event_ts_utc, e.event_id))

    def active_events(
        self,
        corridor_id: str | None = None,
        kinds: set[EventKind] | None = None,
    ) -> list[NormalizedCharterEvent]:
        """Full non-withdrawn ledger view used for retroactive recomputation after late receipts or withdrawals."""
        result: list[NormalizedCharterEvent] = []
        for event in self._ordered_events:
            if event.event_kind == EventKind.WITHDRAWAL:
                continue
            if event.event_id in self._withdrawn_ids:
                continue
            if corridor_id and event.corridor_id != corridor_id.upper():
                continue
            if kinds and event.event_kind not in kinds:
                continue
            result.append(event)
        return sorted(result, key=lambda e: (e.event_ts_utc, e.event_id))
