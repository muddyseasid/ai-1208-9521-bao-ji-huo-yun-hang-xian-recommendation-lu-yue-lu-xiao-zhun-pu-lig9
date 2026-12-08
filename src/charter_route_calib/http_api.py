"""Standard-library ThreadingHTTPServer API for charter route calibration."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from charter_route_calib.airroute_event_intake import IntakeValidationError
from charter_route_calib.carrier_rank_arbiter import ArbitrationError
from charter_route_calib.charter_policy_sqlite import (
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyStorageError,
)
from charter_route_calib.coordinator import CharterCalibrationCoordinator
from charter_route_calib.corridor_drift_monitor import DriftMonitorError
from charter_route_calib.ontime_prob_calibrator import CalibrationError

ROUTE_SPEC: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service health and active policy stamp"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/events/ingest", "description": "Ingest exposure, receipt, or withdrawal events"},
    {"method": "POST", "path": "/api/v1/rank/evaluate", "description": "Evaluate and persist calibrated charter ranking"},
    {"method": "GET", "path": "/api/v1/decisions/{decision_key}", "description": "Retrieve idempotent ranking snapshot"},
    {"method": "GET", "path": "/api/v1/policies/active", "description": "Get active policy snapshot and version list"},
    {"method": "POST", "path": "/api/v1/policies/publish", "description": "Publish new policy version with optimistic lock"},
    {"method": "POST", "path": "/api/v1/policies/rollback", "description": "Rollback active policy version and isolate baselines"},
    {"method": "GET", "path": "/api/v1/drift/status", "description": "Inspect sliding-window corridor drift status"},
]


class CharterHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        coordinator: CharterCalibrationCoordinator,
    ) -> None:
        self.coordinator = coordinator
        super().__init__(server_address, CharterRequestHandler)


class CharterRequestHandler(BaseHTTPRequestHandler):
    server: CharterHttpServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length")
        if not length_raw:
            return {}
        length = int(length_raw)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        coord = self.server.coordinator

        try:
            if path == "/healthz":
                version, epoch = coord.store.get_state_stamp()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "charter_route_calib",
                        "active_version": version,
                        "revision_epoch": epoch,
                        "journal_mode": coord.store.journal_mode(),
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"ok": True, "routes": ROUTE_SPEC})
                return

            if path == "/api/v1/policies/active":
                active = coord.store.get_active_policy()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "active_policy": active.to_dict(),
                        "versions": coord.store.list_versions(),
                    },
                )
                return

            if path == "/api/v1/drift/status":
                corridor = query.get("corridor", [None])[0]
                as_of_raw = query.get("as_of", [None])[0]
                as_of = float(as_of_raw) if as_of_raw is not None else None
                reports = coord.drift_status(corridor_id=corridor, as_of_ts_utc=as_of)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "active_version": coord.store.get_state_stamp()[0],
                        "reports": [r.to_dict() for r in reports],
                    },
                )
                return

            if path.startswith("/api/v1/decisions/"):
                decision_key = path[len("/api/v1/decisions/") :].strip()
                ver_raw = query.get("policy_version", [None])[0]
                ver = int(ver_raw) if ver_raw is not None else None
                entry = coord.get_decision(decision_key, policy_version=ver)
                if entry is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"ok": False, "error": f"decision '{decision_key}' not found"},
                    )
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "decision": entry.to_dict()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown path: {path}"})
        except (ValueError, DriftMonitorError, PolicyStorageError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        coord = self.server.coordinator

        try:
            body = self._read_json_body()

            if path == "/api/v1/events/ingest":
                events = body.get("events")
                if not isinstance(events, list):
                    raise ValueError("'events' must be a JSON array")
                result = coord.ingest_events(events)
                if body.get("snapshot_baselines"):
                    corridors = sorted(
                        {str(e.get("corridor_id", "")).upper() for e in events if isinstance(e, dict) and e.get("corridor_id")}
                    )
                    result["baselines"] = coord.snapshot_drift_baselines(corridors)
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/rank/evaluate":
                decision_key = str(body.get("decision_key") or "").strip()
                candidates = body.get("candidates")
                if not decision_key or not isinstance(candidates, list):
                    raise ValueError("'decision_key' and 'candidates' array are required")
                result = coord.evaluate_ranking(
                    decision_key=decision_key,
                    candidates=candidates,
                    as_of_ts_utc=body.get("as_of_ts_utc"),
                    slate_size=body.get("slate_size"),
                    causal=bool(body.get("causal", True)),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **result.to_dict()})
                return

            if path == "/api/v1/policies/publish":
                if "expected_version" not in body:
                    raise ValueError("'expected_version' is required")
                snap = coord.publish_policy(
                    expected_version=int(body["expected_version"]),
                    overrides=dict(body.get("overrides") or {}),
                    season_tag=body.get("season_tag"),
                    note=str(body.get("note") or ""),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "policy": snap.to_dict()})
                return

            if path == "/api/v1/policies/rollback":
                if "expected_version" not in body or "target_version" not in body:
                    raise ValueError("'expected_version' and 'target_version' are required")
                snap = coord.rollback_policy(
                    expected_version=int(body["expected_version"]),
                    target_version=int(body["target_version"]),
                    note=str(body.get("note") or "api rollback"),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "policy": snap.to_dict()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown path: {path}"})
        except PolicyConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
        except PolicyNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        except (ValueError, IntakeValidationError, CalibrationError, ArbitrationError, DriftMonitorError, PolicyStorageError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def create_http_server(
    coordinator: CharterCalibrationCoordinator,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> CharterHttpServer:
    return CharterHttpServer((host, int(port)), coordinator)
