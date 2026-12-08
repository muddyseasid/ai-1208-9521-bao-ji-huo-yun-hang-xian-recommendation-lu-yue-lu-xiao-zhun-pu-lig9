"""Command-line interface for charter_route_calib (demo, bench, fuzz, serve)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from charter_route_calib.coordinator import CharterCalibrationCoordinator
from charter_route_calib.http_api import create_http_server


def default_data_dir() -> str:
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return env_dir
    return os.path.join(tempfile.gettempdir(), "charter_route_calib")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="charter_route_calib",
        description="Cross-border air charter cargo route recommendation calibration and debiasing CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--data-dir",
            default=None,
            help="Directory for SQLite WAL runtime state (defaults to DATA_DIR or temp directory).",
        )
        sub.add_argument(
            "--config",
            default=None,
            help="Optional path to policy defaults JSON file.",
        )

    demo_p = subparsers.add_parser("demo", help="Run end-to-end air charter calibration workflow.")
    add_common(demo_p)

    bench_p = subparsers.add_parser("bench", help="Benchmark throughput, P95 latency, and peak memory.")
    add_common(bench_p)
    bench_p.add_argument("--items", type=int, default=600, help="Number of synthetic events to process.")

    fuzz_p = subparsers.add_parser("fuzz", help="Run randomized statistical and version-isolation checks.")
    add_common(fuzz_p)
    fuzz_p.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    fuzz_p.add_argument("--iterations", type=int, default=40, help="Number of randomized verification rounds.")

    serve_p = subparsers.add_parser("serve", help="Start standard-library HTTP API server.")
    add_common(serve_p)
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port.")

    return parser


def _resolve_ephemeral_or_explicit_dir(explicit: str | None, command: str) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
    if explicit:
        return Path(explicit), None
    if command in {"demo", "bench", "fuzz"} and not os.environ.get("DATA_DIR"):
        tmp = tempfile.TemporaryDirectory(prefix=f"charter_route_calib_{command}_")
        return Path(tmp.name), tmp
    return Path(default_data_dir()), None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    data_path, tmp_holder = _resolve_ephemeral_or_explicit_dir(args.data_dir, args.command)
    coord = CharterCalibrationCoordinator(data_dir=data_path, config_path=args.config)

    try:
        if args.command == "demo":
            result = coord.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("ok") else 1

        if args.command == "bench":
            result = coord.run_benchmark(items=args.items)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("ok") else 1

        if args.command == "fuzz":
            result = coord.run_fuzz(seed=args.seed, iterations=args.iterations)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("ok") else 1

        if args.command == "serve":
            server = create_http_server(coord, host=args.host, port=args.port)
            actual_host, actual_port = server.server_address[:2]
            print(
                json.dumps(
                    {
                        "ok": True,
                        "status": "listening",
                        "host": actual_host,
                        "port": actual_port,
                        "data_dir": str(data_path),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0

        return 1
    finally:
        coord.close()
        if tmp_holder is not None:
            tmp_holder.cleanup()


if __name__ == "__main__":
    sys.exit(main())
