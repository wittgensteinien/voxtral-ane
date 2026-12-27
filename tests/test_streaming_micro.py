#!/usr/bin/env python3
"""Host-only regression tests for live capture cancellation."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.streaming_micro import run_capture_loop  # noqa: E402


class FakeCapture:
    def read(self, samples: int) -> np.ndarray:
        return np.zeros(samples, dtype=np.float32)


class BlockingPipeline:
    finished = False

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.append_cancelled = False
        self.events: list[str] = []

    async def append(self, samples: np.ndarray) -> list[dict]:
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.append_cancelled = True
            self.events.append("append_cancelled")
            raise
        self.events.append("append_finished")
        return [{"delta": "kept"}]


class OneShotPipeline:
    finished = False

    def __init__(self) -> None:
        self.received: list[np.ndarray] = []

    async def append(self, samples: np.ndarray) -> list[dict]:
        self.received.append(samples.copy())
        self.finished = True
        return []


class StreamingMicroTest(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_preserves_inflight_append(self) -> None:
        pipeline = BlockingPipeline()
        printed: list[list[dict]] = []

        def print_emissions(emissions: list[dict]) -> None:
            printed.append(emissions)
            pipeline.events.append("emitted")

        task = asyncio.create_task(
            run_capture_loop(pipeline, FakeCapture(), 1280, print_emissions)
        )
        await asyncio.wait_for(pipeline.started.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0.01)
        self.assertEqual(pipeline.events, [])
        self.assertFalse(pipeline.append_cancelled)

        pipeline.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        self.assertFalse(pipeline.append_cancelled)
        self.assertEqual(pipeline.events, ["append_finished", "emitted"])
        self.assertEqual(printed, [[{"delta": "kept"}]])

    async def test_record_wav_roundtrip(self) -> None:
        expected = np.asarray(
            [-32768, -12345, -1, 0, 1, 12345, 32767], dtype="<i2"
        )
        samples = expected.astype(np.float32) / 32768.0

        class Capture:
            def read(self, chunk_samples: int) -> np.ndarray:
                return samples

        pipeline = OneShotPipeline()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "micro.wav"
            await run_capture_loop(
                pipeline, Capture(), len(samples), lambda emissions: None,
                record_wav=path,
            )
            with wave.open(str(path), "rb") as recorded:
                self.assertEqual(recorded.getnchannels(), 1)
                self.assertEqual(recorded.getsampwidth(), 2)
                self.assertEqual(recorded.getframerate(), 16000)
                self.assertEqual(recorded.getnframes(), len(expected))
                actual = np.frombuffer(
                    recorded.readframes(recorded.getnframes()), dtype="<i2"
                )
        self.assertTrue(np.array_equal(actual, expected))
        self.assertEqual(len(pipeline.received), 1)
        self.assertTrue(np.array_equal(pipeline.received[0], samples))

    async def test_record_wav_clips_full_scale_positive(self) -> None:
        samples = np.asarray([-1.0, 1.0], dtype=np.float32)

        class Capture:
            def read(self, chunk_samples: int) -> np.ndarray:
                return samples

        pipeline = OneShotPipeline()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "clip.wav"
            await run_capture_loop(
                pipeline, Capture(), len(samples), lambda emissions: None,
                record_wav=path,
            )
            with wave.open(str(path), "rb") as recorded:
                actual = np.frombuffer(recorded.readframes(2), dtype="<i2")
        self.assertEqual(actual.tolist(), [-32768, 32767])


if __name__ == "__main__":
    unittest.main()
