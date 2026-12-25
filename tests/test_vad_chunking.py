#!/usr/bin/env python3
"""Tests purs du découpage VAD et de la fusion (sans ANE)."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.ane_asset_identity import (  # noqa: E402
    PIPELINE_SOURCE_FILES,
    assets_fingerprint,
    runtime_fingerprint,
)
from runtime.vad_chunking import (  # noqa: E402
    NoSilenceCutError,
    SilenceRun,
    merge_vad_texts,
    plan_vad_segments,
    read_pcm16_wav,
    write_pcm16_segment,
)
from eval.vad_chunk_validate import (  # noqa: E402
    WorkerTranscriber,
    local_assets_fingerprint,
    plan_fingerprint,
    quality_metrics,
    read_result,
    read_reusable_result,
    strict_json,
    write_result,
)
from tools.paths import validation_dir  # noqa: E402


class VadChunkingTest(unittest.TestCase):
    def test_no_silence_raises_unless_forced(self):
        wav = np.zeros(16000 * 20, dtype=np.float32)
        with patch("runtime.vad_chunking.silence_runs", return_value=([], {})):
            with self.assertRaises(NoSilenceCutError):
                plan_vad_segments(wav, 16000)
            segments, _ = plan_vad_segments(wav, 16000, allow_forced=True)
        self.assertTrue(any(segment["forced"] for segment in segments))
        self.assertTrue(any(segment["overlap_seconds"] > 0 for segment in segments[1:]))

    def test_final_segment_reserves_minimum_even_with_forced_cut(self):
        wav = np.zeros(int(16000 * 10.6), dtype=np.float32)
        late_silence = SilenceRun(0, 1, 10.4, 10.5, 10.4, 10.5)
        with patch("runtime.vad_chunking.silence_runs", return_value=([late_silence], {})):
            with self.assertRaises(NoSilenceCutError):
                plan_vad_segments(wav, 16000)
            segments, _ = plan_vad_segments(wav, 16000, allow_forced=True)
        self.assertTrue(all(segment["duration_seconds"] >= 3.0 for segment in segments))
        self.assertLessEqual(segments[-1]["duration_seconds"], 10.5)

    def test_merge_without_overlap_preserves_words_and_flags_duplication(self):
        segments = [{"overlap_seconds": 0.0}, {"overlap_seconds": 0.0}]
        merged, seams, warnings = merge_vad_texts(
            ["un deux trois quatre", "un deux trois quatre cinq"], segments
        )
        self.assertEqual(merged, "un deux trois quatre un deux trois quatre cinq")
        self.assertFalse(seams[0]["reliable"])
        self.assertTrue(warnings)

    def test_merge_with_overlap_removes_exact_duplicate(self):
        segments = [{"overlap_seconds": 0.0}, {"overlap_seconds": 0.5, "forced_seam": True}]
        merged, seams, warnings = merge_vad_texts(
            ["un deux trois quatre cinq", "trois quatre cinq six sept"], segments
        )
        self.assertEqual(merged, "un deux trois quatre cinq six sept")
        self.assertTrue(seams[0]["reliable"])
        self.assertFalse(warnings)

    def test_pcm16_segment_is_byte_exact(self):
        samples = np.arange(1600, dtype="<i2")
        raw = samples.tobytes()
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.wav"
            with wave.open(str(source), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(raw)
            wav, sr, read_raw = read_pcm16_wav(source)
            self.assertEqual(sr, 16000)
            self.assertEqual(read_raw, raw)
            destination = Path(temporary) / "segment.wav"
            write_pcm16_segment(destination, read_raw, sr, 100, 200)
            _, _, segment_raw = read_pcm16_wav(destination)
            self.assertEqual(segment_raw, raw[200:400])

    def test_quality_metrics_uses_current_clip_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, text in (("a", "alpha beta"), ("b", "gamma delta")):
                directory = root / "hf-mps" / name
                directory.mkdir(parents=True)
                (directory / "hf_text.txt").write_text(text)
            first = {"name": "a", "clip": {"transcript": "alpha beta"}}
            second = {"name": "b", "clip": {"transcript": "gamma delta"}}
            truth_a, hf_a = quality_metrics(first, "alpha beta", root)
            truth_b, hf_b = quality_metrics(second, "alpha beta", root)
            self.assertEqual(truth_a["wer"], 0.0)
            self.assertEqual(truth_b["wer"], 1.0)
            self.assertEqual(hf_a["wer"], 0.0)
            self.assertEqual(hf_b["wer"], 1.0)

    def test_quality_metrics_missing_truth_is_not_perfect(self):
        with tempfile.TemporaryDirectory() as temporary:
            truth, hf = quality_metrics(
                {"name": "missing", "clip": {}}, "", Path(temporary)
            )
            self.assertIsNone(truth["wer"])
            self.assertIsNone(truth["cer"])
            self.assertIsNone(truth["exact_match"])
            self.assertIsNone(hf)
            null_truth, _ = quality_metrics(
                {"name": "missing", "clip": {"transcript": None}}, "", Path(temporary)
            )
            self.assertIsNone(null_truth["wer"])

    def test_read_result_restores_detection_and_attempts(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "text.txt").write_text("bonjour", encoding="utf-8")
            (directory / "generated_ids.json").write_text("[1, 2]", encoding="utf-8")
            (directory / "timing.json").write_text(
                json.dumps({"total_seconds": 1.0, "attempts": [{"attempt": "initial"}]}),
                encoding="utf-8",
            )
            (directory / "detection.json").write_text(
                json.dumps({
                    "initial": {"reasons": ["empty_text"]},
                    "selected": {"reasons": []},
                    "attempts": [{"attempt": "initial"}, {"attempt": "shift_120ms"}],
                }),
                encoding="utf-8",
            )
            result = read_result(directory)
            self.assertEqual(result["initial_detection"], {"reasons": ["empty_text"]})
            self.assertEqual(result["detection"], {"reasons": []})
            self.assertEqual(len(result["attempts"]), 2)

    def test_read_result_without_detection_is_explicitly_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "text.txt").write_text("bonjour", encoding="utf-8")
            (directory / "generated_ids.json").write_text("[1, 2]", encoding="utf-8")
            (directory / "timing.json").write_text(
                json.dumps({"total_seconds": 1.0, "attempts": [{"attempt": "initial"}]}),
                encoding="utf-8",
            )
            result = read_result(directory)
            self.assertIsNone(result["initial_detection"])
            self.assertIsNone(result["detection"])
            self.assertEqual(result["attempts"], [{"attempt": "initial"}])

    def test_plan_fingerprint_changes_with_parameters_and_bounds(self):
        args = SimpleNamespace(
            target_seconds=8.5,
            max_segment_seconds=10.5,
            min_segment_seconds=3.0,
            overlap_seconds=0.5,
            allow_forced_cuts=False,
            vad_threshold_db=-80.0,
            min_silence_ms=250,
            max_gap_ms=80,
            edge_ms=40,
        )
        item = {
            "source_sha256": "source",
            "sr": 16000,
            "segments": [{
                "index": 0, "start_sample": 0, "end_sample": 136000,
                "forced": False, "overlap_seconds": 0.0,
            }],
        }
        original = plan_fingerprint(args, item)
        args.target_seconds = 6.0
        self.assertNotEqual(plan_fingerprint(args, item), original)
        args.target_seconds = 8.5
        item["segments"][0]["end_sample"] -= 1
        self.assertNotEqual(plan_fingerprint(args, item), original)

    def test_reuse_requires_exact_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fingerprint = {
                "version": 1,
                "plan_sha256": "plan-a",
                "transcription_sha256": "weights-a",
            }
            result = {
                "text": "bonjour",
                "generated_ids": [1, 2],
                "timing": {"attempts": []},
                "initial_detection": None,
                "detection": None,
                "attempts": [],
            }
            write_result(directory, result, fingerprint)
            self.assertEqual(read_reusable_result(directory, fingerprint)["text"], "bonjour")
            changed = dict(fingerprint, plan_sha256="plan-b")
            self.assertIsNone(read_reusable_result(directory, changed))
            (directory / "fingerprint.json").unlink()
            self.assertIsNone(read_reusable_result(directory, fingerprint))

    def test_strict_json_masks_home_paths_in_error_strings(self):
        home = str(Path.home())
        sanitized = strict_json({"error": f"échec dans {home}/tmp/asset"})
        self.assertNotIn(home, sanitized["error"])

    def test_truncated_wav_is_a_clip_level_value_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "broken.wav"
            path.write_bytes(b"not a RIFF file")
            with self.assertRaises(ValueError):
                read_pcm16_wav(path)

    def test_model_directory_content_is_fingerprinted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            tekken = model / "tekken.json"
            tekken.write_text('{"token":1}\n', encoding="utf-8")
            encoder = root / "encoder.aimodel"
            chunk = root / "chunk.aimodel"
            lm_head = root / "lm.aimodel"
            for path in (encoder, chunk, lm_head):
                path.write_bytes(b"asset")
            before = assets_fingerprint(model, encoder, [chunk], lm_head)
            stat = tekken.stat()
            tekken.write_text('{"token":2}\n', encoding="utf-8")
            os.utime(tekken, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            after = assets_fingerprint(model, encoder, [chunk], lm_head)
            self.assertNotEqual(before, after)
            self.assertIn("export/export_voxtral_encoder.py", PIPELINE_SOURCE_FILES)
            self.assertIn("export/export_voxtral_decoder.py", PIPELINE_SOURCE_FILES)

    def test_worker_health_must_match_loaded_assets_and_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            (model / "tekken.json").write_text("{}", encoding="utf-8")
            encoder = root / "encoder.aimodel"
            chunk = root / "chunk.aimodel"
            lm_head = root / "lm.aimodel"
            for path in (encoder, chunk, lm_head):
                path.write_bytes(b"asset")
            args = SimpleNamespace(
                model_dir=model, encoder=encoder, chunks=[chunk], lm_head=lm_head,
                t_mel=1600, ctx=512, prefill_qlen=8,
                compute_unit="neural-engine", lm_device="ane",
                worker_socket=root / "worker.sock", timeout=1.0,
            )
            config = {
                "t_mel": 1600, "ctx": 512, "prefill_qlen": 8,
                "compute_unit": "neural-engine", "lm_device": "ane",
                "assets_sha256": local_assets_fingerprint(args),
                "runtime_sha256": runtime_fingerprint(),
            }
            with patch("runtime.ane_worker_protocol.request", return_value={"config": config}):
                worker = WorkerTranscriber(args)
                asyncio.run(worker.start())
                self.assertEqual(worker.assets_sha256, config["assets_sha256"])
            bad_config = dict(config, assets_sha256="0" * 64)
            with patch("runtime.ane_worker_protocol.request", return_value={"config": bad_config}):
                with self.assertRaises(ValueError):
                    asyncio.run(WorkerTranscriber(args).start())

    def test_real_long_plans_are_unforced_and_bounded(self):
        root = validation_dir()
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("corpus long absent")
        manifest = json.loads(manifest_path.read_text())
        expected = {"fr_long_24": 3, "en_long_35": 5, "en_long_58": 8}
        for name, count in expected.items():
            wav, sr, _ = read_pcm16_wav(root / manifest["clips"][name]["wav"])
            segments, _ = plan_vad_segments(wav, sr)
            self.assertEqual(len(segments), count, name)
            self.assertFalse(any(segment["forced"] for segment in segments), name)
            self.assertTrue(all(segment["duration_seconds"] <= 10.5 for segment in segments), name)
            self.assertTrue(all(segment["overlap_seconds"] == 0 for segment in segments), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
