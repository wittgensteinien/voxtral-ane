#!/usr/bin/env python3
"""Tests de contrôle du fallback AnePipeline, avec un faux backend sans ANE."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.ane_pipeline import AnePipeline, AudioTooLongError, PipelineConfig, _fp16_default  # noqa: E402


def _timing(label, margin=None, logprob=None, decode=1.0):
    return {
        "attempt": label,
        "total_seconds": decode,
        "processor_seconds": 0.1,
        "encoder_seconds": 0.2,
        "prefill_seconds": 0.3,
        "decode_seconds": decode,
        "chain_seconds": decode * 0.5,
        "lm_head_seconds": decode * 0.25,
        "text_token_count": 1 if margin is not None else 0,
        "mean_text_margin": margin,
        "mean_text_logprob": logprob,
    }


def _result(label, text, ids, margin=None, logprob=None, decode=1.0):
    timing = _timing(label, margin, logprob, decode)
    timing["generated_tokens"] = len(ids)
    timing["passes"] = 1
    timing["decode_tokens_per_second"] = len(ids) / max(decode, 1e-9)
    return {
        "text": text,
        "generated_ids": ids,
        "timing": timing,
        "_audio_embeds": np.zeros((1, 2, 3), dtype=np.float32),
    }


class PipelineControlTest(unittest.TestCase):
    def test_fp16_default_is_scoped_and_restored(self):
        previous = torch.get_default_dtype()
        with _fp16_default():
            self.assertEqual(torch.get_default_dtype(), torch.float16)
        self.assertEqual(torch.get_default_dtype(), previous)

    def make_pipeline(self, responder):
        pipeline = object.__new__(AnePipeline)
        pipeline.cfg = PipelineConfig(model_dir=Path("model"), chunks=[Path("chunk")])
        pipeline.loaded = True
        pipeline.load_seconds = 0.0
        pipeline.request_count = 0
        pipeline.profile_totals = {
            key: 0.0 for key in (
                "processor_seconds", "encoder_seconds", "prefill_seconds",
                "decode_seconds", "chain_seconds", "lm_head_seconds", "total_seconds",
            )
        }

        async def fake_run(wav, sr, audio_embeds, spec_draft, max_new, sampling_temp, seed, label, shift_ms=0):
            return responder(label, sampling_temp, shift_ms)

        pipeline._run_once = fake_run
        return pipeline

    def transcribe(self, pipeline, fallback="auto"):
        import asyncio
        vad = {"speech": True, "speech_ratio": 1.0, "longest_speech_ms": 1000,
               "noise_dbfs": -60.0, "peak_dbfs": -20.0, "dynamic_db": 40.0,
               "threshold_dbfs": -40.0, "frames": 100}
        with patch("runtime.ane_pipeline.energy_vad", return_value=vad):
            return asyncio.run(pipeline.transcribe(
                np.ones(16000, dtype=np.float32) * 0.01,
                sr=16000,
                fallback=fallback,
                temperatures=(0.2, 0.4),
            ))

    def test_shift_recovery_and_profile_includes_all_attempts(self):
        def responder(label, temp, shift):
            if label == "initial":
                return _result(label, "", [32] * 80, decode=1.0)
            if label.startswith("shift"):
                return _result(label, " bonjour", [100, 32], margin=5.0, logprob=-0.2, decode=2.0)
            raise AssertionError("le sampling ne doit pas suivre un shift récupéré")

        pipeline = self.make_pipeline(responder)
        result = self.transcribe(pipeline)
        self.assertEqual(result["text"], " bonjour")
        self.assertEqual(result["timing"]["fallback_gate"], "recovered_shift")
        self.assertEqual(len(result["attempts"]), 2)
        # 1 + 2 secondes de decode, et non seulement les 2 s du candidat choisi.
        self.assertAlmostEqual(pipeline.profile_totals["decode_seconds"], 3.0)
        self.assertEqual(result["timing"]["generated_tokens"], len(result["generated_ids"]))
        self.assertEqual(result["timing"]["all_attempts_timing"]["generated_tokens"], 82)
        self.assertEqual(result["timing"]["all_attempts_timing"]["passes"], 2)
        self.assertAlmostEqual(result["_audio_embeds"].shape[0], 1)

    def test_error_attempt_does_not_crash_and_low_confidence_is_rejected(self):
        def responder(label, temp, shift):
            if label == "initial":
                return _result(label, "", [32] * 80, decode=1.0)
            if label.startswith("shift"):
                raise AudioTooLongError("trop long")
            return _result(label, " hallucination", [100], margin=0.1, logprob=-20.0, decode=1.0)

        result = self.transcribe(self.make_pipeline(responder))
        self.assertEqual(result["text"], "")
        self.assertEqual(result["timing"]["fallback_gate"], "fallback_exhausted")
        self.assertEqual(result["timing"]["selected_attempt"], "initial")
        self.assertTrue(any(item["error"] for item in result["timing"]["attempts"]))

    def test_confident_initial_with_only_waiting_reason_is_not_replaced(self):
        calls = []
        def responder(label, temp, shift):
            calls.append(label)
            return _result(label, " phrase valide", [32] * 91 + [100] * 9,
                           margin=8.0, logprob=-0.1, decode=1.0)

        result = self.transcribe(self.make_pipeline(responder))
        self.assertEqual(result["timing"]["fallback_gate"], "confident_initial")
        self.assertEqual(calls, ["initial"])
        self.assertEqual(result["text"], " phrase valide")

    def test_no_speech_gate_blocks_all_fallbacks(self):
        calls = []
        def responder(label, temp, shift):
            calls.append(label)
            return _result(label, "", [32] * 80, decode=1.0)

        pipeline = self.make_pipeline(responder)
        import asyncio
        with patch("runtime.ane_pipeline.energy_vad", return_value={"speech": False}):
            result = asyncio.run(pipeline.transcribe(
                np.ones(16000, dtype=np.float32) * 0.01, sr=16000, fallback="auto"
            ))
        self.assertEqual(result["timing"]["fallback_gate"], "vad_no_speech")
        self.assertEqual(calls, ["initial"])

    def test_clean_confident_text_survives_vad_false_negative(self):
        def responder(label, temp, shift):
            return _result(label, " phrase valide", [100], margin=8.0, logprob=-0.1)

        import asyncio
        pipeline = self.make_pipeline(responder)
        with patch("runtime.ane_pipeline.energy_vad", return_value={"speech": False}):
            active = asyncio.run(pipeline.transcribe(
                np.ones(16000, dtype=np.float32) * 0.01, sr=16000, fallback="auto"
            ))
        self.assertEqual(active["text"], " phrase valide")
        self.assertEqual(active["timing"]["fallback_gate"], "vad_no_speech")
        self.assertFalse(active["timing"]["text_suppressed"])

    def test_suspicious_non_speech_text_is_suppressed_only_in_active_mode(self):
        def responder(label, temp, shift):
            return _result(label, " hallucination", [32] * 91 + [100] * 9,
                           margin=0.1, logprob=-20.0)

        import asyncio
        pipeline = self.make_pipeline(responder)
        with patch("runtime.ane_pipeline.energy_vad", return_value={"speech": False}):
            active = asyncio.run(pipeline.transcribe(
                np.ones(16000, dtype=np.float32) * 0.01, sr=16000, fallback="auto"
            ))
        self.assertEqual(active["text"], "")
        self.assertEqual(active["generated_ids"], [])
        self.assertEqual(active["timing"]["fallback_gate"], "vad_no_speech_text_suppressed")
        self.assertEqual(active["attempts"][0]["text"], " hallucination")
        self.assertEqual(active["timing"]["generated_tokens"], 0)

        pipeline = self.make_pipeline(responder)
        with patch("runtime.ane_pipeline.energy_vad", return_value={"speech": False}):
            legacy = asyncio.run(pipeline.transcribe(
                np.ones(16000, dtype=np.float32) * 0.01, sr=16000, fallback="none"
            ))
        self.assertEqual(legacy["text"], " hallucination")

    def test_sampling_error_is_recorded_and_next_temperature_can_recover(self):
        def responder(label, temp, shift):
            if label == "initial":
                return _result(label, "", [32] * 80)
            if label.startswith("shift"):
                raise AudioTooLongError("trop long")
            if label == "sample_T0.2":
                raise RuntimeError("ANE indisponible")
            return _result(label, " récupéré", [100], margin=5.0, logprob=-0.2)

        result = self.transcribe(self.make_pipeline(responder))
        self.assertEqual(result["text"], " récupéré")
        self.assertEqual(result["timing"]["fallback_gate"], "recovered_sample_T0.4")
        errors = [item for item in result["timing"]["attempts"] if item["error"]]
        self.assertEqual(len(errors), 2)
        self.assertEqual(errors[1]["error_type"], "RuntimeError")


if __name__ == "__main__":
    unittest.main(verbosity=2)
