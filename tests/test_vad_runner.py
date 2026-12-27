#!/usr/bin/env python3
"""Tests for the VAD runner with a fake transcriber, without ANE."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval.vad_chunk_validate as validator  # noqa: E402


class FakeProcessorValidator:
    def __init__(self, model_dir):
        pass

    def validate(self, wav, segments, t_mel, ctx, max_new, shift_ms):
        for meta in segments:
            meta["validation"] = [{"valid": True}]


class FakeTranscriber:
    calls = []
    fail = False
    empty = False

    def __init__(self, args):
        self.args = args

    async def start(self):
        pass

    def transcription_fingerprint_for(self, args):
        return validator.transcription_fingerprint(args)

    async def transcribe(self, wav, sr, meta):
        if self.fail:
            raise RuntimeError("fake failure")
        self.calls.append((meta["start_sample"], meta["end_sample"]))
        empty = self.empty
        return {
            "generated_ids": [] if empty else [1],
            "text": "" if empty else "alpha",
            "timing": {
                "total_seconds": 1.0,
                "decode_seconds": 1.0,
                "generated_tokens": 0 if empty else 1,
                "passes": 1,
                "segment_wall_seconds": 1.0,
                "attempts": [],
                "vad": {"speech": empty},
                "fallback_gate": "fallback_exhausted" if empty else "not_triggered",
            },
            "detection": None,
            "initial_detection": None,
            "attempts": [],
        }

    async def stats(self):
        return {
            "load_seconds": 0.0,
            "startup_seconds": 0.0,
            "profile_totals": {},
            "request_count": len(self.calls),
        }


def make_args(root: Path, manifest: Path, skip=False):
    return SimpleNamespace(
        manifest=manifest,
        output_dir=root / "out",
        segments_dir=root / "segments",
        config_name="pal4",
        names=None,
        model_dir=root / "model",
        encoder=root / "encoder.aimodel",
        chunks=[root / "chunk0.aimodel", root / "chunk1.aimodel"],
        lm_head=root / "lm.aimodel",
        t_mel=1600,
        ctx=512,
        prefill_qlen=8,
        compute_unit="neural-engine",
        lm_device="ane",
        max_new=1024,
        spec_draft=32,
        target_seconds=8.5,
        max_segment_seconds=10.5,
        min_segment_seconds=3.0,
        overlap_seconds=0.5,
        allow_forced_cuts=False,
        min_silence_ms=250,
        max_gap_ms=80,
        edge_ms=40,
        vad_threshold_db=-80.0,
        fallback="auto",
        fallback_shift_ms=120,
        fallback_temperatures=(0.2, 0.4),
        seed=0,
        min_rms_db=-80.0,
        min_text_margin=2.0,
        min_text_logprob=-2.0,
        no_suppress_non_speech=False,
        worker_socket=None,
        timeout=10.0,
        skip_existing=skip,
        prepare_only=False,
    )


def make_corpus(root: Path):
    model = root / "model"
    model.mkdir()
    (model / "tekken.json").write_text("{}", encoding="utf-8")
    for name in ("encoder.aimodel", "chunk0.aimodel", "chunk1.aimodel", "lm.aimodel"):
        (root / name).write_bytes(b"asset")
    wav_path = root / "long.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(16000 * 4, dtype="<i2").tobytes())
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({
        "clips": {
            "clip": {
                "kind": "long_concatenated",
                "wav": "long.wav",
                "transcript": "alpha",
            }
        }
    }), encoding="utf-8")
    return manifest


class VadRunnerTest(unittest.TestCase):
    def setUp(self):
        FakeTranscriber.calls = []
        FakeTranscriber.fail = False
        FakeTranscriber.empty = False

    def run_with_fakes(self, args):
        with patch.object(validator, "ProcessorValidator", FakeProcessorValidator), \
                patch.object(validator, "DirectTranscriber", FakeTranscriber):
            return asyncio.run(validator.run(args))

    def test_reuse_and_parameter_invalidation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = make_corpus(root)
            self.assertEqual(self.run_with_fakes(make_args(root, manifest)), 0)
            self.assertEqual(len(FakeTranscriber.calls), 1)
            self.assertEqual(self.run_with_fakes(make_args(root, manifest, skip=True)), 0)
            self.assertEqual(len(FakeTranscriber.calls), 1)
            manifest_doc = json.loads((root / "segments/manifest.json").read_text())
            self.assertEqual(len(manifest_doc["clips"]), 1)
            changed = make_args(root, manifest, skip=True)
            changed.target_seconds = 6.0
            self.assertEqual(self.run_with_fakes(changed), 0)
            self.assertEqual(len(FakeTranscriber.calls), 2)

    def test_failed_run_does_not_patch_old_walls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = make_corpus(root)
            self.assertEqual(self.run_with_fakes(make_args(root, manifest)), 0)
            timing_path = root / "out/pal4/clip/timing.json"
            before = timing_path.read_bytes()
            FakeTranscriber.fail = True
            self.assertEqual(self.run_with_fakes(make_args(root, manifest)), 1)
            self.assertEqual(timing_path.read_bytes(), before)

    def test_transcription_warning_is_not_a_fusion_warning(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = make_corpus(root)
            FakeTranscriber.empty = True
            self.assertEqual(self.run_with_fakes(make_args(root, manifest)), 0)
            timing = json.loads((root / "out/pal4/clip/timing.json").read_text())
            self.assertTrue(timing["fusion_reliable"])
            self.assertEqual(timing["fusion_warnings"], [])
            self.assertEqual(len(timing["transcription_warnings"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
