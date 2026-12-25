"""Détection de dégénérescence et VAD-énergie, sans dépendance ANE.

Règles volontairement explicites et testables :
- VAD : trames de 30 ms, hop 10 ms ; bruit = 20e percentile des dBFS ;
  marge = clamp(0,35 × (pic des trames - bruit), 3…18 dB). Le plancher
  absolu est configurable (`threshold_db`, -80 dBFS par défaut) ; la parole
  doit former au moins 120 ms continus et occuper au moins 2 % des trames.
- Attente : fraction des tokens générés égaux à 32 ou 33 ; alerte si > 90 %.
  L'exclusion du BOS initial `1` est explicite avec `strip_bos=True` pour les
  sorties HF ; les IDs ANE ne doivent pas être modifiés implicitement.
- Répétition : ratio zlib brut/compressé >= 2,4 sur au moins 80 caractères,
  ou un 4-gramme de tokens répété trois fois consécutives.
- Token invalide : le token spécial vide/padding `0` est toujours signalé.
- Le repli n'est déclenché que si la VAD détecte de la parole ET qu'au moins
  une condition de dégénérescence est vraie. Ce VAD-énergie n'est pas un
  classifieur sémantique parole/musique.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter

import numpy as np

WAIT_TOKENS = frozenset({32, 33})
INVALID_TOKENS = frozenset({0})  # token spécial vide / padding, jamais une sortie texte valide


def frame_dbfs(wav: np.ndarray, sr: int, frame_ms: int = 30, hop_ms: int = 10) -> np.ndarray:
    """Niveau RMS dBFS par trame, avec trames incomplètes ignorées."""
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
    """VAD-énergie avec bruit adaptatif ; `threshold_db=None` retire le plancher."""
    db = frame_dbfs(wav, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    noise = float(np.percentile(db, 20))
    peak = float(db.max())
    dynamic = max(0.0, peak - noise)
    # Seuil relatif : les fichiers FLEURS peuvent avoir 40 dB de différence
    # de niveau entre eux. Le plancher absolu est appliqué seulement s'il est
    # demandé, afin que `None` et les valeurs < -80 soient réellement utilisables.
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
    # Une suite de N trames couvre (N-1) hops + une largeur de trame.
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
    """Détecte `repeats` blocs consécutifs identiques de `n` tokens."""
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
    """Retourne les raisons et mesures ; `triggered` inclut toujours le gate VAD."""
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
