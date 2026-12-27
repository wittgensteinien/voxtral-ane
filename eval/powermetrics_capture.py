#!/usr/bin/env python3
"""Captures powermetrics output with absolute sample receipt timestamps.

This script is launched by eval/bench_gpu_vs_ane.py in the current TTY and in a
dedicated process group. It runs ``sudo -n powermetrics`` without creating a
new session, enables line buffering (``-b 1``), copies the raw stream to stdout,
and writes a ``powermetrics-receipt/1`` JSONL sidecar.

Each header is timestamped immediately after ``readline()`` with ``time.time()``
and ``time.monotonic()``. The sidecar then enables validation of alignment with
the absolute start/end timestamps of hot runs; it fabricates no power values and
does not alter the raw measurements.
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "powermetrics-receipt/1"
DEFAULT_SAMPLERS = "gpu_power,ane_power,cpu_power"
DEFAULT_SAMPLE_RATE_MS = 200
HEADER_RE = re.compile(
    rb"^\*\*\* Sampled system activity \((?P<stamp>.*)\) "
    rb"\((?P<elapsed>[0-9]+(?:\.[0-9]+)?)ms elapsed\) \*\*\*$"
)


def timing_path_for(raw_path: Path) -> Path:
    """JSONL sidecar associated with a raw ``*.powermetrics.raw`` file."""
    raw_path = Path(raw_path)
    name = raw_path.name
    if name.endswith(".powermetrics.raw"):
        name = name[: -len(".powermetrics.raw")] + ".powermetrics.timing.jsonl"
    else:
        name += ".timing.jsonl"
    return raw_path.with_name(name)


def powermetrics_argv(samplers: str, sample_rate_ms: int, sample_count: int) -> list[str]:
    """Builds the root command with explicit line buffering."""
    return [
        "sudo", "-n", "powermetrics",
        "--samplers", samplers,
        "-i", str(sample_rate_ms),
        "-b", "1",
        "-n", str(sample_count),
    ]


def write_event(handle, payload: dict) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def run_capture(
    timing_path: Path,
    samplers: str = DEFAULT_SAMPLERS,
    sample_rate_ms: int = DEFAULT_SAMPLE_RATE_MS,
    sample_count: int = -1,
    popen=subprocess.Popen,
    wall_clock=time.time,
    monotonic_clock=time.monotonic,
    stdout=None,
    handle_signals: bool = False,
) -> tuple[int, int]:
    """Captures a stream and returns ``(returncode, sample_count)``.

    Injecting ``popen`` and clocks enables stdlib tests without sudo.
    ``stdout`` receives the powermetrics bytes strictly unchanged.
    """
    if sample_rate_ms <= 0:
        raise ValueError("sample_rate_ms must be > 0")
    if sample_count == 0 or sample_count < -1:
        raise ValueError("sample_count must be -1 or >= 1")
    timing_path = Path(timing_path)
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    output = stdout if stdout is not None else sys.stdout.buffer
    argv = powermetrics_argv(samplers, sample_rate_ms, sample_count)
    proc = None
    index = 0
    stop_signals = []
    if handle_signals:
        def request_stop(signum, _frame):
            # The handler returns: readline then waits for EOF from the child,
            # which receives the same signal in the process group and exits cleanly.
            stop_signals.append(int(signum))

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, request_stop)
    with timing_path.open("w", encoding="utf-8", buffering=1) as timing:
        write_event(timing, {
            "schema": SCHEMA,
            "event": "capture_start",
            "wall_unix": wall_clock(),
            "monotonic": monotonic_clock(),
            "argv": argv,
            "sample_rate_ms": sample_rate_ms,
            "sample_count_requested": sample_count,
        })
        try:
            proc = popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1024 * 1024,
            )
            write_event(timing, {
                "schema": SCHEMA,
                "event": "process_start",
                "wall_unix": wall_clock(),
                "monotonic": monotonic_clock(),
                "pid": proc.pid,
            })
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                received_wall = wall_clock()
                received_monotonic = monotonic_clock()
                output.write(line)
                output.flush()
                match = HEADER_RE.match(line.rstrip(b"\r\n"))
                if match:
                    write_event(timing, {
                        "schema": SCHEMA,
                        "event": "sample_header",
                        "index": index,
                        "wall_unix": received_wall,
                        "monotonic": received_monotonic,
                        "header_timestamp_raw": match.group("stamp").decode("utf-8", errors="replace"),
                        "elapsed_ms": float(match.group("elapsed")),
                    })
                    index += 1
            returncode = proc.wait()
            write_event(timing, {
                "schema": SCHEMA,
                "event": "capture_end",
                "wall_unix": wall_clock(),
                "monotonic": monotonic_clock(),
                "returncode": returncode,
                "sample_count": index,
                "stop_requested": bool(stop_signals),
                "stop_signals": stop_signals,
            })
            return returncode, index
        except BaseException as error:
            write_event(timing, {
                "schema": SCHEMA,
                "event": "capture_error",
                "wall_unix": wall_clock(),
                "monotonic": monotonic_clock(),
                "error": f"{type(error).__name__}: {error}",
                "sample_count": index,
            })
            raise
        finally:
            if proc is not None and proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-path", type=Path, required=True)
    parser.add_argument("--samplers", default=DEFAULT_SAMPLERS)
    parser.add_argument("--sample-rate-ms", type=int, default=DEFAULT_SAMPLE_RATE_MS)
    parser.add_argument("--sample-count", type=int, default=-1)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        returncode, count = run_capture(
            args.timing_path,
            samplers=args.samplers,
            sample_rate_ms=args.sample_rate_ms,
            sample_count=args.sample_count,
            handle_signals=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"powermetrics capture error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if returncode != 0:
        print(f"powermetrics exited with code {returncode} after {count} samples", file=sys.stderr)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
