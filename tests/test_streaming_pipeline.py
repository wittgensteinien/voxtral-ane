#!/usr/bin/env python3
"""Lifecycle tests for the incremental pipeline (no ANE)."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.streaming_decoder import StreamingDecoderConfig  # noqa: E402
from runtime.streaming_encoder import StreamingEncoderConfig  # noqa: E402
from runtime.streaming_pipeline import AneStreamingPipeline, StreamingPipelineConfig  # noqa: E402


def make_pipeline():
    root = Path("/tmp")
    config = StreamingPipelineConfig(
        model_dir=root,
        encoder=StreamingEncoderConfig(asset=root / "encoder", model_dir=root),
        decoder=StreamingDecoderConfig(
            chunk0=root / "chunk0", chunk1=root / "chunk1", lm_head=root / "lm"
        ),
    )
    pipeline = AneStreamingPipeline(config)
    pipeline.loaded = True
    pipeline.processor = SimpleNamespace(feature_extractor=object())
    pipeline.tokenizer = SimpleNamespace(decode=lambda ids: "")
    pipeline.start()
    return pipeline


class FakeAudio:
    user_samples = 9000

    def append(self, samples):
        pass

    def next_mel(self):
        return np.zeros((1, 128, 312), dtype=np.float32)

    def finalize(self):
        raise AssertionError("finalize must not be called after EOS")


class FailingEncoder:
    async def prefill(self, mel):
        raise RuntimeError("injected encoder failure")


class StreamingPipelineTest(unittest.IsolatedAsyncioTestCase):
    async def test_short_finalize_is_recoverable(self):
        pipeline = make_pipeline()
        with self.assertRaisesRegex(ValueError, "At least 9000"):
            await pipeline.finalize()
        self.assertFalse(pipeline.failed)
        self.assertFalse(pipeline._finalized)

    async def test_drain_failure_requires_explicit_restart(self):
        pipeline = make_pipeline()
        pipeline._audio = FakeAudio()
        pipeline.encoder = FailingEncoder()
        with self.assertRaisesRegex(RuntimeError, "injected encoder failure"):
            await pipeline.append(np.zeros(9000, dtype=np.float32))
        self.assertTrue(pipeline.failed)
        with self.assertRaisesRegex(RuntimeError, "Stream failed"):
            await pipeline.append(np.zeros(1280, dtype=np.float32))
        pipeline.start()
        self.assertFalse(pipeline.failed)
        self.assertIsNone(pipeline.fatal_error)

    async def test_finalize_after_eos_is_noop(self):
        pipeline = make_pipeline()
        pipeline._audio = FakeAudio()
        pipeline.finished = True
        self.assertEqual(await pipeline.finalize(), [])
        self.assertFalse(pipeline._finalized)

    def test_resolve_streaming_assets_from_snapshot_and_override(self):
        from runtime.streaming_pipeline import resolve_streaming_assets

        snap = Path("/tmp/fake-snapshot")
        resolved = resolve_streaming_assets(snapshot=snap)
        self.assertEqual(resolved["model_dir"], snap)
        self.assertEqual(resolved["encoder"], snap / "streaming/encoder/encoder.aimodel")
        self.assertEqual(resolved["chunk0"], snap / "streaming/decoder/chunk0/decoder.aimodel")
        self.assertEqual(resolved["chunk1"], snap / "streaming/decoder/chunk1/decoder.aimodel")
        self.assertEqual(resolved["lm_head"], snap / "streaming/lmhead/lmhead.aimodel")

        override = Path("/tmp/custom-lmhead.aimodel")
        resolved_override = resolve_streaming_assets(snapshot=snap, lm_head=override)
        self.assertEqual(resolved_override["lm_head"], override)

        with self.assertRaisesRegex(ValueError, "missing required arguments"):
            resolve_streaming_assets(model_dir=Path("/tmp/no-streaming-dir"))


if __name__ == "__main__":
    unittest.main()
