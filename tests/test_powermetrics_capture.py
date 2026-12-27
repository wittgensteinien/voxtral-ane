#!/usr/bin/env python3
"""Stdlib tests for the powermetrics capturer, without sudo or real processes."""
from __future__ import annotations

import io
import itertools
import json
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval.powermetrics_capture as capture  # noqa: E402


RAW = (
    b"Machine model: FakeMac\n"
    b"*** Sampled system activity (Fri Dec 25 17:26:04 2026 +0100) (209.36ms elapsed) ***\n"
    b"**** Processor usage ****\nCPU Power: 100 mW\n"
    b"*** Sampled system activity (Fri Dec 25 17:26:04 2026 +0100) (223.36ms elapsed) ***\n"
    b"**** Processor usage ****\nCPU Power: 200 mW\n"
)


class FakeProc:
    def __init__(self, raw=RAW, returncode=0, stdout=None):
        self.pid = 4242
        self.stdout = stdout if stdout is not None else io.BytesIO(raw)
        self.returncode = returncode

    def wait(self):
        return self.returncode


class CaptureTest(unittest.TestCase):
    def test_raw_is_byte_identical_and_headers_are_timestamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            timing = Path(tmp) / "capture.jsonl"
            output = io.BytesIO()
            recorded = {}

            def fake_popen(argv, **kwargs):
                recorded["argv"] = argv
                recorded["kwargs"] = kwargs
                return FakeProc()

            wall = itertools.count(1000.0, 0.01)
            monotonic = itertools.count(50.0, 0.01)
            returncode, count = capture.run_capture(
                timing,
                popen=fake_popen,
                wall_clock=lambda: next(wall),
                monotonic_clock=lambda: next(monotonic),
                stdout=output,
            )
            self.assertEqual(returncode, 0)
            self.assertEqual(count, 2)
            self.assertEqual(output.getvalue(), RAW)
            self.assertEqual(recorded["kwargs"]["stdout"], capture.subprocess.PIPE)
            self.assertEqual(recorded["kwargs"]["stderr"], capture.subprocess.STDOUT)
            argv = recorded["argv"]
            self.assertEqual(argv[argv.index("-b") + 1], "1")
            self.assertEqual(argv[argv.index("-i") + 1], "200")
            events = [json.loads(line) for line in timing.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(event["schema"] == capture.SCHEMA for event in events))
            headers = [event for event in events if event["event"] == "sample_header"]
            self.assertEqual([event["index"] for event in headers], [0, 1])
            self.assertEqual([event["elapsed_ms"] for event in headers], [209.36, 223.36])
            self.assertTrue(all(event["wall_unix"] > 0 for event in headers))
            self.assertTrue(all(event["monotonic"] > 0 for event in headers))
            end = [event for event in events if event["event"] == "capture_end"]
            self.assertEqual(len(end), 1)
            self.assertEqual(end[0]["sample_count"], 2)
            self.assertFalse(end[0]["stop_requested"])
            self.assertFalse(any(event["event"] == "capture_error" for event in events))

    def test_normal_stop_signal_is_not_a_capture_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            timing = Path(tmp) / "capture.jsonl"
            handlers = {}

            class StopStdout:
                def readline(self):
                    handlers[signal.SIGINT](signal.SIGINT, None)
                    return b""

                def close(self):
                    pass

            def fake_popen(_argv, **_kwargs):
                return FakeProc(returncode=-2, stdout=StopStdout())

            def fake_signal(sig, handler):
                handlers[sig] = handler

            with patch.object(capture.signal, "signal", side_effect=fake_signal):
                returncode, count = capture.run_capture(
                    timing,
                    popen=fake_popen,
                    wall_clock=lambda: 1000.0,
                    monotonic_clock=lambda: 50.0,
                    stdout=io.BytesIO(),
                    handle_signals=True,
                )
            self.assertEqual(returncode, -2)
            self.assertEqual(count, 0)
            events = [json.loads(line) for line in timing.read_text(encoding="utf-8").splitlines()]
            end = next(event for event in events if event["event"] == "capture_end")
            self.assertTrue(end["stop_requested"])
            self.assertEqual(end["stop_signals"], [int(signal.SIGINT)])
            self.assertFalse(any(event["event"] == "capture_error" for event in events))

    def test_timing_path_naming(self):
        raw = Path("/tmp/x__fr_10.powermetrics.raw")
        self.assertEqual(
            capture.timing_path_for(raw).name,
            "x__fr_10.powermetrics.timing.jsonl",
        )
        self.assertEqual(
            capture.timing_path_for(Path("/tmp/probe.raw")).name,
            "probe.raw.timing.jsonl",
        )

    def test_invalid_arguments_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                capture.run_capture(Path(tmp) / "x", sample_rate_ms=0)
            with self.assertRaises(ValueError):
                capture.run_capture(Path(tmp) / "x", sample_count=0)


if __name__ == "__main__":
    unittest.main()
