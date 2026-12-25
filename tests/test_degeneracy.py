#!/usr/bin/env python3
"""Tests purs du détecteur de dégénérescence (aucun asset ANE requis)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.degeneracy import (  # noqa: E402
    compression_ratio,
    detect_degeneracy,
    energy_vad,
    repeated_ngram,
    waiting_ratio,
)
from tools.paths import generalization_dir  # noqa: E402


class DegeneracyTest(unittest.TestCase):
    def test_digital_silence_is_not_speech(self):
        vad = energy_vad(np.zeros(16000 * 3, dtype=np.float32), 16000)
        self.assertFalse(vad["speech"])

    def test_vad_floor_is_optional_and_not_hard_coded(self):
        wav = np.zeros(16000, dtype=np.float32)
        default = energy_vad(wav, 16000)
        disabled = energy_vad(wav, 16000, threshold_db=None)
        lower = energy_vad(wav, 16000, threshold_db=-120.0)
        self.assertEqual(default["threshold_dbfs"], -80.0)
        self.assertLess(disabled["threshold_dbfs"], -80.0)
        self.assertLess(lower["threshold_dbfs"], -80.0)

    def test_constant_noise_is_not_speech(self):
        rng = np.random.default_rng(4)
        wav = rng.normal(0, 0.0005, 16000 * 3).astype(np.float32)
        vad = energy_vad(wav, 16000)
        self.assertFalse(vad["speech"], vad)

    def test_relative_vad_accepts_quiet_modulated_signal(self):
        sr = 16000
        t = np.arange(sr * 3, dtype=np.float32) / sr
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 1 * t) ** 2
        wav = (0.0008 * envelope * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        self.assertTrue(energy_vad(wav, sr)["speech"])

    def test_constant_level_signal_documents_vad_limitation(self):
        sr = 16000
        t = np.arange(sr * 3, dtype=np.float32) / sr
        wav = (0.0008 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        # Un VAD-énergie ne doit pas être présenté comme un classifieur
        # sémantique : un niveau constant peut être de la parole comme une tonalité.
        self.assertFalse(energy_vad(wav, sr)["speech"])

    def test_waiting_ratio_excludes_hf_bos_only_on_request(self):
        self.assertEqual(waiting_ratio([1, 32, 32, 33], strip_bos=True), 1.0)
        self.assertAlmostEqual(waiting_ratio([1, 32, 32, 33]), 0.75)
        self.assertAlmostEqual(waiting_ratio([32, 32, 33, 100]), 0.75)
        self.assertEqual(waiting_ratio([]), 0.0)

    def test_repetition_and_compression(self):
        text = "un deux trois quatre " * 8
        self.assertTrue(repeated_ngram(text, n=4, repeats=3))
        self.assertGreater(compression_ratio(text), 2.4)
        detection = detect_degeneracy(text, [100] * 20, {"speech": True})
        self.assertIn("repetition", detection["reasons"])
        self.assertTrue(detection["triggered"])

    def test_invalid_empty_token_is_detected_even_with_text(self):
        detection = detect_degeneracy(" texte", [32, 100, 0, 33], {"speech": True})
        self.assertIn("invalid_token", detection["reasons"])
        self.assertEqual(detection["invalid_token_count"], 1)
        self.assertTrue(detection["triggered"])

    def test_no_speech_gate_blocks_fallback(self):
        detection = detect_degeneracy("", [32] * 80, {"speech": False})
        self.assertTrue(detection["reasons"])
        self.assertFalse(detection["triggered"])

    def test_archived_generalization_outputs(self):
        root = generalization_dir()
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("corpus de généralisation absent")
        import soundfile as sf

        manifest = json.loads(manifest_path.read_text())["clips"]

        def detection(config, clip, text_name, ids_name):
            directory = root / config / clip
            wav, sr = sf.read(root / manifest[clip]["wav"], dtype="float32")
            return detect_degeneracy(
                (directory / text_name).read_text(),
                json.loads((directory / ids_name).read_text()),
                energy_vad(wav, sr),
                strip_bos=(config == "hf-mps"),
            )

        # Les deux vides group8 hors silence doivent être détectés.
        for clip in ("gen_en_03", "gen_en_14"):
            result = detection("ane/group8", clip, "text.txt", "generated_ids.json")
            self.assertTrue(result["triggered"], (clip, result))
            self.assertIn("empty_text", result["reasons"])

        # Le vide pal4 réel est détecté ; les 39 autres sorties pal4 ne le sont pas.
        triggered = []
        for clip in manifest:
            result = detection("ane/pal4", clip, "text.txt", "generated_ids.json")
            if result["triggered"]:
                triggered.append(clip)
        self.assertEqual(triggered, ["gen_en_04"], triggered)

        # HF a également deux vides, et non un seul : gen_en_04 et gen_en_08.
        hf_empty = [
            clip for clip in manifest
            if not (root / "hf-mps" / clip / "hf_text.txt").read_text().strip()
        ]
        self.assertEqual(set(hf_empty), {"gen_en_04", "gen_en_08"}, hf_empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
