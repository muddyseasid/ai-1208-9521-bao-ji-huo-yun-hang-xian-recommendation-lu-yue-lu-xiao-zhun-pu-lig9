"""Integration tests for CLI subcommands (demo/bench/fuzz) and live ThreadingHTTPServer."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from charter_route_calib.cli import main as cli_main
from charter_route_calib.coordinator import CharterCalibrationCoordinator
from charter_route_calib.http_api import create_http_server


def _http_json(
    url: str, method: str = "GET", payload: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestCliAndHttpApi(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict[str, Any]]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, json.loads(buf.getvalue())

    def test_cli_demo_returns_ok_json_and_zero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, payload = self._run_cli(["demo", "--data-dir", tmp])
            self.assertEqual(code, 0)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["idempotent_replay_hit"])
            self.assertEqual(payload["published_version"], 2)
            self.assertEqual(payload["rolled_back_to"], 1)

    def test_cli_bench_measures_latency_and_peak_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, payload = self._run_cli(["bench", "--items", "200", "--data-dir", tmp])
            self.assertEqual(code, 0)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["items_processed"], 200)
            self.assertGreater(payload["throughput_items_per_sec"], 0.0)
            self.assertGreaterEqual(payload["peak_memory_kib"], 0.0)

    def test_cli_fuzz_verifies_invariants_with_deterministic_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, payload = self._run_cli(["fuzz", "--seed", "77", "--iterations", "20", "--data-dir", tmp])
            self.assertEqual(code, 0)
            self.assertTrue(payload["ok"])
            self.assertTrue(all(payload["checks"].values()))
            self.assertGreaterEqual(payload["quarantined_events"], 2)

    def _start_ephemeral_server(self, tmp_dir: str) -> tuple[CharterCalibrationCoordinator, Any, threading.Thread, str]:
        coord = CharterCalibrationCoordinator(data_dir=Path(tmp_dir))
        server = create_http_server(coord, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return coord, server, thread, f"http://127.0.0.1:{port}"

    def test_http_healthz_and_routes_on_ephemeral_port(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coord, server, thread, base_url = self._start_ephemeral_server(tmp)
            try:
                status_h, body_h = _http_json(f"{base_url}/healthz")
                self.assertEqual(status_h, 200)
                self.assertTrue(body_h["ok"])
                self.assertEqual(body_h["active_version"], 1)
                self.assertEqual(body_h["journal_mode"], "wal")

                status_r, body_r = _http_json(f"{base_url}/routes")
                self.assertEqual(status_r, 200)
                paths = {row["path"] for row in body_r["routes"]}
                self.assertIn("/api/v1/events/ingest", paths)
                self.assertIn("/api/v1/rank/evaluate", paths)
                self.assertIn("/api/v1/policies/publish", paths)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                coord.close()

    def test_http_ingest_evaluate_and_idempotent_decision_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coord, server, thread, base_url = self._start_ephemeral_server(tmp)
            try:
                base_ts = 1765152000.0
                events = [
                    {
                        "event_id": f"http-ev-{i}",
                        "corridor_id": "PVG-FRA",
                        "carrier_id": "AIR-PRIME",
                        "slot_position": 2,
                        "event_kind": "receipt",
                        "event_time": base_ts + i * 600.0,
                        "arrival_time": base_ts + i * 600.0 + 30.0,
                        "on_time": True,
                        "delay_minutes": 3.0,
                        "features": {"distance_km": 8850.0, "payload_kg": 48000.0, "ground_dwell_min": 180.0, "utilization_ratio": 0.82},
                    }
                    for i in range(12)
                ]
                status_ing, body_ing = _http_json(
                    f"{base_url}/api/v1/events/ingest",
                    method="POST",
                    payload={"events": events, "snapshot_baselines": True},
                )
                self.assertEqual(status_ing, 200)
                self.assertEqual(body_ing["accepted_count"], 12)

                rank_req = {
                    "decision_key": "http-slate-01",
                    "as_of_ts_utc": base_ts + 10000.0,
                    "candidates": [
                        {
                            "corridor_id": "PVG-FRA",
                            "carrier_id": "AIR-PRIME",
                            "raw_logit": 2.0,
                            "features": {"distance_km": 8850.0, "payload_kg": 48000.0, "ground_dwell_min": 180.0, "utilization_ratio": 0.82},
                        }
                    ],
                }
                status_ev1, body_ev1 = _http_json(f"{base_url}/api/v1/rank/evaluate", method="POST", payload=rank_req)
                status_ev2, body_ev2 = _http_json(f"{base_url}/api/v1/rank/evaluate", method="POST", payload=rank_req)
                self.assertEqual(status_ev1, 200)
                self.assertFalse(body_ev1["replayed"])
                self.assertEqual(status_ev2, 200)
                self.assertTrue(body_ev2["replayed"])

                status_get, body_get = _http_json(f"{base_url}/api/v1/decisions/http-slate-01")
                self.assertEqual(status_get, 200)
                self.assertEqual(body_get["decision"]["decision_key"], "http-slate-01")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                coord.close()

    def test_http_policy_publish_conflict_rollback_and_drift_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coord, server, thread, base_url = self._start_ephemeral_server(tmp)
            try:
                st_pub, body_pub = _http_json(
                    f"{base_url}/api/v1/policies/publish",
                    method="POST",
                    payload={"expected_version": 1, "season_tag": "2026S-TEST", "overrides": {"prior_fulfillment_rate": 0.87}},
                )
                self.assertEqual(st_pub, 200)
                self.assertEqual(body_pub["policy"]["version"], 2)

                st_conf, _ = _http_json(
                    f"{base_url}/api/v1/policies/publish",
                    method="POST",
                    payload={"expected_version": 1, "overrides": {"prior_fulfillment_rate": 0.75}},
                )
                self.assertEqual(st_conf, 409)

                st_rb, body_rb = _http_json(
                    f"{base_url}/api/v1/policies/rollback",
                    method="POST",
                    payload={"expected_version": 2, "target_version": 1},
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(body_rb["policy"]["version"], 1)

                st_act, body_act = _http_json(f"{base_url}/api/v1/policies/active")
                self.assertEqual(st_act, 200)
                self.assertEqual(body_act["active_policy"]["version"], 1)

                st_dr, body_dr = _http_json(f"{base_url}/api/v1/drift/status?corridor=PVG-FRA")
                self.assertEqual(st_dr, 200)
                self.assertTrue(body_dr["ok"])
                self.assertEqual(len(body_dr["reports"]), 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                coord.close()


if __name__ == "__main__":
    unittest.main()
