"""Degeneracy detection and energy-based VAD, with no ANE dependency.

Intentionally explicit and testable rules:
- VAD: 30 ms frames, 10 ms hop; noise = 20th percentile of frame dBFS;
  margin = clamp(0.35 * (frame peak - noise), 3..18 dB). The absolute floor
  is configurable (`threshold_db`, -80 dBFS by default); speech must span at
  least 120 ms continuously and cover at least 2% of frames.
- Waiting: fraction of generated tokens equal to 32 or 33; alert if > 90%.
  Excluding the initial BOS `1` is explicit with `strip_bos=True` for HF
  outputs; ANE IDs must not be modified implicitly.
- Repetition: raw/compressed zlib ratio >= 2.4 on at least 80 characters,
  or a token 4-gram repeated three consecutive times.
- Invalid token: the empty/padding special token `0` is always flagged.
- Fallback triggers only if VAD detects speech AND at least one degeneracy
  condition holds. This energy-based VAD is not a semantic speech/music
  classifier.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter

import numpy as np

WAIT_TOKENS = frozenset({32, 33})
INVALID_TOKENS = frozenset({0})  # empty/padding special token, never a valid text output


def frame_dbfs(wav: np.ndarray, sr: int, frame_ms: int = 30, hop_ms: int = 10) -> np.ndarray:
    """Per-frame RMS level in dBFS, ignoring incomplete trailing frames."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if not len(wav):
        return np.array([-240.0], dtype=np.float32)
    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    if len(wav) < frame:
        return np.array([20 * np.log10(max(float(np.sqrt(np.mean(wav * wav))), 1e-12))])
    starts = range(0, len(wav) - frame + 1, hop)
    values = []
    for start in starts:
        chunk = wav[start:start + frame]
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        values.append(20 * np.log10(max(rms, 1e-12)))
    return np.asarray(values, dtype=np.float32)


def energy_vad(
    wav: np.ndarray,
    sr: int,
    threshold_db: float | None = -80.0,
    min_margin_db: float = 3.0,
    max_margin_db: float = 18.0,
    min_speech_ms: int = 120,
    frame_ms: int = 30,
    hop_ms: int = 10,
) -> dict:
    """Energy-based VAD with adaptive noise floor; `threshold_db=None` removes the floor."""
    db = frame_dbfs(wav, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    noise = float(np.percentile(db, 20))
    peak = float(db.max())
    dynamic = max(0.0, peak - noise)
    # Relative threshold: FLEURS clips can differ by 40 dB in level. The
    # absolute floor is applied only when requested so that `None` and values
    # below -80 actually take effect.
    relative_margin = min(float(max_margin_db), max(float(min_margin_db), 0.35 * dynamic))
    threshold = noise + relative_margin
    if threshold_db is not None:
        threshold = max(threshold, float(threshold_db))
    active = db > threshold
    longest = current = 0
    for value in active:
        current = current + 1 if value else 0
        longest = max(longest, current)
    hop_seconds = hop_ms / 1000.0
    # A run of N frames spans (N-1) hops + one frame width.
    longest_ms = 0 if longest == 0 else (longest - 1) * hop_ms + frame_ms
    duration_seconds = max(len(wav) / sr, hop_seconds)
    speech_seconds = float(active.sum()) * hop_seconds
    if active.any():
        speech_seconds += max(0.0, (frame_ms - hop_ms) / 1000.0)
    speech_seconds = min(speech_seconds, duration_seconds)
    speech_ratio = speech_seconds / duration_seconds
    speech = longest_ms >= min_speech_ms and speech_ratio >= 0.02
    return {
        "speech": bool(speech),
        "speech_ratio": float(speech_ratio),
        "longest_speech_ms": int(longest_ms),
        "noise_dbfs": noise,
        "peak_dbfs": peak,
        "dynamic_db": float(dynamic),
        "threshold_dbfs": float(threshold),
        "frames": int(len(db)),
    }


def waiting_ratio(generated_ids, strip_bos: bool = False) -> float:
    ids = list(generated_ids or [])
    if strip_bos and ids and ids[0] == 1:
        ids = ids[1:]
    if not ids:
        return 0.0
    return sum(token in WAIT_TOKENS for token in ids) / len(ids)


def compression_ratio(text: str) -> float:
    raw = text.strip().encode("utf-8")
    if not raw:
        return 0.0
    return len(raw) / max(len(zlib.compress(raw, level=9)), 1)


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def repeated_ngram(text: str, n: int = 4, repeats: int = 3) -> bool:
    """Detect `repeats` consecutive identical blocks of `n` tokens."""
    tokens = _tokens(text)
    if len(tokens) < n * repeats:
        return False
    for start in range(0, len(tokens) - n * repeats + 1):
        gram = tokens[start:start + n]
        if all(
            tokens[start + block * n:start + (block + 1) * n] == gram
            for block in range(1, repeats)
        ):
            return True
    return False


def detect_degeneracy(
    text: str,
    generated_ids,
    vad: dict,
    waiting_threshold: float = 0.90,
    compression_threshold: float = 2.4,
    strip_bos: bool = False,
) -> dict:
    """Return reasons and measurements; `triggered` always includes the VAD gate."""
    stripped = (text or "").strip()
    ids = list(generated_ids or [])
    wait = waiting_ratio(ids, strip_bos=strip_bos)
    invalid = [token for token in ids if token in INVALID_TOKENS]
    comp = compression_ratio(stripped)
    repeat_ngram = repeated_ngram(stripped)
    repeat_zlib = len(stripped.encode("utf-8")) >= 80 and comp >= compression_threshold
    reasons = []
    if not stripped:
        reasons.append("empty_text")
    if invalid:
        reasons.append("invalid_token")
    if wait > waiting_threshold:
        reasons.append("waiting_tokens")
    if repeat_ngram or repeat_zlib:
        reasons.append("repetition")
    return {
        "triggered": bool(vad.get("speech")) and bool(reasons),
        "reasons": reasons,
        "speech": bool(vad.get("speech")),
        "waiting_ratio": float(wait),
        "invalid_token_count": len(invalid),
        "invalid_tokens": invalid,
        "compression_ratio": float(comp),
        "repeated_ngram": bool(repeat_ngram),
        "repetition_zlib": bool(repeat_zlib),
        "text_chars": len(stripped),
        "vad": vad,
    }


def token_histogram(generated_ids) -> dict:
    counts = Counter(generated_ids or [])
    return {str(token): count for token, count in counts.most_common(8)}
