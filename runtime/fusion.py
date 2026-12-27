"""Constants and functions for merging segment transcripts (canonical source).

Extracted from eval/long_chunk_validate.py without logic changes: the merge
rule is documented there and validated by its `--self-test`. This module
depends only on the standard library so that runtime/vad_chunking.py can
import it without introducing a runtime/eval import cycle.

Rule: compare the suffix of the accumulated text against the prefix of the new
segment on normalized words (lowercase, curly apostrophes normalized to ',
edge punctuation stripped, accents preserved); for k from MAX_OVERLAP_WORDS
down to 1, compute SequenceMatcher similarity 2*M/(len(a)+len(b)) between the
last k accumulated words and the first k segment words; keep the best k (on a
tie, the largest k wins); a seam is reliable if k >= MIN_OVERLAP_WORDS words
AND score >= FUSION_THRESHOLD.
"""
import difflib
import string

# Documented merge rule (see docstring): a seam is reliable if the best overlap
# covers at least MIN_OVERLAP_WORDS words AND reaches the similarity threshold
# FUSION_THRESHOLD; the search is bounded by MAX_OVERLAP_WORDS words.
FUSION_THRESHOLD = 0.55
MIN_OVERLAP_WORDS = 3
MAX_OVERLAP_WORDS = 30

_PUNCT_BORD = string.punctuation + "«»“”‘’…—–"


# ---------------------------------------------------------------------------
# Segment text merging
# ---------------------------------------------------------------------------

def normalize_word(word):
    """Normalized form for comparison: lowercase, curly apostrophes normalized
    to ', edge punctuation stripped. Accents are preserved."""
    return word.lower().replace("’", "'").replace("‘", "'").strip(_PUNCT_BORD)


def tokenize(text):
    """Return (original tokens, normalized form of each token)."""
    tokens = text.split()
    return tokens, [normalize_word(t) for t in tokens]


def word_similarity(a, b):
    """Similarity between two sequences of normalized words: SequenceMatcher
    ratio 2*M/(len(a)+len(b)) — 1.0 if identical, 0.0 if no shared words."""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def find_overlap(acc_words, seg_words, max_words=MAX_OVERLAP_WORDS):
    """Best suffix/prefix overlap: for k descending from max_words to 1,
    compare the last k words of the accumulated text to the first k words of
    the segment. Returns (k, score); (0, 0.0) if no common words. On a tie,
    the largest k wins (descending scan, strict comparison)."""
    best_k, best_score = 0, 0.0
    for k in range(min(max_words, len(acc_words), len(seg_words)), 0, -1):
        score = word_similarity(acc_words[-k:], seg_words[:k])
        if score > best_score:
            best_k, best_score = k, score
    return best_k, best_score
