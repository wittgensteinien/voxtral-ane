#!/usr/bin/env python3
"""Tests purs de runtime/fusion.py (stdlib uniquement, sans ANE ni numpy).

Les fonctions sont extraites de eval/long_chunk_validate.py ; les attentes
reprennent les cas validés par le `--self-test` de ce script.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.fusion import (  # noqa: E402
    FUSION_THRESHOLD,
    MAX_OVERLAP_WORDS,
    MIN_OVERLAP_WORDS,
    find_overlap,
    normalize_word,
    tokenize,
    word_similarity,
)

ROOT = Path(__file__).resolve().parents[1]


class FusionConstantsTest(unittest.TestCase):
    def test_validated_thresholds_are_unchanged(self):
        self.assertEqual(FUSION_THRESHOLD, 0.55)
        self.assertEqual(MIN_OVERLAP_WORDS, 3)
        self.assertEqual(MAX_OVERLAP_WORDS, 30)


class NormalizeWordTest(unittest.TestCase):
    def test_case_and_border_punctuation(self):
        self.assertEqual(normalize_word("Système."), "système")
        self.assertEqual(normalize_word("«Bonjour»"), "bonjour")

    def test_typographic_apostrophe_becomes_ascii(self):
        self.assertEqual(normalize_word("L’Heure"), "l'heure")
        self.assertEqual(normalize_word("L‘Heure"), "l'heure")

    def test_accents_and_interior_apostrophe_are_preserved(self):
        self.assertEqual(normalize_word("Été"), "été")
        self.assertEqual(normalize_word("aujourd'hui"), "aujourd'hui")


class TokenizeTest(unittest.TestCase):
    def test_returns_original_and_normalized_tokens(self):
        tokens, norms = tokenize("Voici le Nouveau Système.")
        self.assertEqual(tokens, ["Voici", "le", "Nouveau", "Système."])
        self.assertEqual(norms, ["voici", "le", "nouveau", "système"])


class WordSimilarityTest(unittest.TestCase):
    def test_empty_sequence_scores_zero(self):
        self.assertEqual(word_similarity([], ["a"]), 0.0)
        self.assertEqual(word_similarity(["a"], []), 0.0)

    def test_identical_and_disjoint(self):
        self.assertEqual(word_similarity(["a", "b"], ["a", "b"]), 1.0)
        self.assertEqual(word_similarity(["a"], ["b"]), 0.0)

    def test_partial_match_ratio(self):
        # Cas du self-test validé : une substitution sur 4 mots -> 0.75.
        score = word_similarity(
            ["echo", "foxtrot", "golf", "hotel"],
            ["echo", "foxtrot", "xray", "hotel"],
        )
        self.assertAlmostEqual(score, 0.75)


class FindOverlapTest(unittest.TestCase):
    def test_exact_overlap(self):
        acc = "un deux trois quatre cinq six sept".split()
        seg = "cinq six sept huit neuf dix".split()
        k, score = find_overlap(acc, seg)
        self.assertEqual(k, 3)
        self.assertEqual(score, 1.0)

    def test_no_common_word(self):
        k, score = find_overlap(
            "alpha bravo charlie delta".split(), "one two three four".split()
        )
        self.assertEqual((k, score), (0, 0.0))

    def test_largest_k_wins_on_equal_score(self):
        # k=2 et k=1 atteignent tous deux 1.0 : le parcours décroissant avec
        # comparaison stricte conserve k=2.
        k, score = find_overlap(["a", "b", "b"], ["b", "b", "c"])
        self.assertEqual((k, score), (2, 1.0))

    def test_search_is_bounded_by_max_words(self):
        k, score = find_overlap(["x"] * 40, ["x"] * 40)
        self.assertEqual(k, MAX_OVERLAP_WORDS)
        self.assertEqual(score, 1.0)
        k, _ = find_overlap(["x"] * 40, ["x"] * 40, max_words=2)
        self.assertEqual(k, 2)


class NoDuplicationGuardTest(unittest.TestCase):
    """runtime/vad_chunking.py doit importer ces fonctions, pas les redéfinir."""

    def test_vad_chunking_imports_fusion_without_redefining(self):
        source = (ROOT / "runtime" / "vad_chunking.py").read_text(encoding="utf-8")
        self.assertIn("from runtime.fusion import", source)
        self.assertNotIn("from long_chunk_validate import", source)
        for name in ("normalize_word", "tokenize", "word_similarity", "find_overlap"):
            self.assertNotIn(f"def {name}", source, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
