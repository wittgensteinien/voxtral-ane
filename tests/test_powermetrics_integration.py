#!/usr/bin/env python3
"""Local integration test of the capturer with a fake sudo, without privileges."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval.bench_gpu_vs_ane as bench  # noqa: E402
import eval.powermetrics_release as release  # noqa: E402
from eval.powermetrics_capture import timing_path_for  # noqa: E402


FAKE_SUDO = r'''#!PYTHON_EXECUTABLE
import signal
import sys
import time
from datetime import datetime, timezone

running = True

def stop(_signum, _frame):
    global running
    running = False

signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
index = 0
while running:
    now = time.time()
    parsed = datetime.fromtimestamp(now, timezone.utc)
    stamp = (
        f"{WEEKDAYS[parsed.weekday()]} {MONTHS[parsed.month - 1]} {parsed.day} "
        f"{parsed:%H:%M:%S} {parsed.year} +0000"
    )
    cpu = 1000 + index
    gpu = 100 + index
    ane = 500 + index
    lines = [
        f"*** Sampled system activity ({stamp}) (50ms elapsed) ***",
        "**** Processor usage ****",
        f"CPU Power: {cpu} mW",
        f"GPU Power: {gpu} mW",
        f"ANE Power: {ane} mW",
        f"Combined Power (CPU + GPU + ANE): {cpu + gpu + ane} mW",
        "**** GPU usage ****",
        "GPU HW active residency: 10%",
        "GPU idle residency: 90%",
        "GPU Power: 150 mW",
        "",
    ]
    for line in lines:
        print(line, flush=True)
    index += 1
    time.sleep(0.05)
sys.exit(0)
'''


class CaptureIntegrationTest(unittest.TestCase):
    def test_real_process_group_stop_and_absolute_validation_with_fake_sudo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_sudo = root / "sudo"
            fake_sudo.write_text(FAKE_SUDO.replace("PYTHON_EXECUTABLE", sys.executable), encoding="utf-8")
            fake_sudo.chmod(0o755)
            raw = root / "ane-pal4-spec32__fr_10.powermetrics.raw"
            env = dict(os.environ)
            env["PATH"] = str(root) + os.pathsep + env.get("PATH", "")
            with patch.dict(os.environ, env, clear=True):
                proc, handle = bench.start_powermetrics(raw)
                try:
                    error = bench.wait_powermetrics_ready(proc, handle, raw, grace_seconds=0.2)
                    self.assertIsNone(error)
                    time.sleep(0.35)
                finally:
                    info = bench.stop_powermetrics(proc, handle, raw)
            self.assertTrue(info["capture_valid"], info.get("error"))
            self.assertIsNotNone(info["timing_sha256"])
            timing = timing_path_for(raw)
            events = [json.loads(line) for line in timing.read_text(encoding="utf-8").splitlines()]
            self.assertFalse(any(event["event"] == "capture_error" for event in events))
            end = next(event for event in events if event["event"] == "capture_end")
            self.assertTrue(end["stop_requested"])
            headers = [event for event in events if event["event"] == "sample_header"]
            self.assertGreaterEqual(len(headers), 3)
            first_start = headers[0]["wall_unix"] - headers[0]["elapsed_ms"] / 1000.0
            last_end = headers[-1]["wall_unix"]
            duration = (last_end - first_start) / 3.0
            runs = []
            for index in range(3):
                start = first_start + index * duration
                end = first_start + (index + 1) * duration
                runs.append({"start_unix": start, "end_unix": end, "wall_seconds": end - start})
            doc = {
                "schema": release.BENCHMARK_SCHEMA,
                "absolute_timing_grade": "run-wall-clock/1",
                "runs_requested": 3,
                "runs": runs,
                "audio_seconds": 10.0,
                "generated_tokens_median": 100,
            }
            validated = release.validate_capture(raw, timing, doc, info)
            self.assertTrue(validated["parsed"], validated.get("error"))
            self.assertTrue(validated["alignment_valid"])
            self.assertAlmostEqual(validated["hot_all"]["coverage_ratio"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
