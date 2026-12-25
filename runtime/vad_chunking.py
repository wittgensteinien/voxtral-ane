#!/usr/bin/env python3
"""Découpage audio long sur silences et fusion avec garde-fous.

Le planificateur utilise une hystérésis simple : les trames basses sont fusionnées
à travers de courtes interruptions modérées, puis seules les silences assez longs
sont des candidats. Les coupes par défaut sont sans recouvrement ; un mode
`allow_forced` explicite ajoute un recouvrement et marque la fusion non fiable si
le recouvrement textual ne peut pas être résolu.
"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from runtime.degeneracy import frame_dbfs
from runtime.fusion import (
    FUSION_THRESHOLD,
    MAX_OVERLAP_WORDS,
    MIN_OVERLAP_WORDS,
    find_overlap,
    tokenize,
)


class NoSilenceCutError(ValueError):
    pass


@dataclass
class SilenceRun:
    start_frame: int
    end_frame: int  # exclusif
    start_seconds: float
    end_seconds: float
    safe_start_seconds: float
    safe_end_seconds: float

    def view(self):
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "safe_start_seconds": self.safe_start_seconds,
            "safe_end_seconds": self.safe_end_seconds,
            "duration_seconds": self.end_seconds - self.start_seconds,
        }


def silence_runs(
    wav: np.ndarray,
    sr: int,
    threshold_db: float | None = -80.0,
    min_silence_ms: int = 250,
    max_gap_ms: int = 80,
    edge_ms: int = 40,
    frame_ms: int = 30,
    hop_ms: int = 10,
):
    """Retourne `(runs, metrics)` pour les silences utilisables comme coupes.

    `low` déclenche une zone candidate, `high` interdit de combler une interruption
    trop sonore. Les trous de <= max_gap_ms entre deux zones basses sont fusionnés
    seulement s'ils restent sous `high` : c'est l'hystérésis anti-mots coupés.
    """
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if not len(wav):
        raise ValueError("WAV vide")
    db = frame_dbfs(wav, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    noise = float(np.percentile(db, 20))
    peak = float(db.max())
    dynamic = max(0.0, peak - noise)
    low = noise + max(3.0, 0.20 * dynamic)
    high = noise + max(6.0, 0.35 * dynamic)
    if threshold_db is not None:
        low = max(low, float(threshold_db))
        high = max(high, float(threshold_db))
    low_mask = db <= low

    raw = []
    start = None
    for index, value in enumerate(low_mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            raw.append([start, index])
            start = None
    if start is not None:
        raw.append([start, len(low_mask)])

    merged = []
    for start, end in raw:
        if merged:
            previous = merged[-1]
            gap_start, gap_end = previous[1], start
            gap_ms = (gap_end - gap_start) * hop_ms
            gap_loud = gap_end > gap_start and float(db[gap_start:gap_end].max()) > high
            if gap_ms <= max_gap_ms and not gap_loud:
                previous[1] = end
                continue
        merged.append([start, end])

    duration_seconds = len(wav) / sr
    runs = []
    for start, end in merged:
        start_s = start * hop_ms / 1000.0
        end_s = min(duration_seconds, (end - 1) * hop_ms / 1000.0 + frame_ms / 1000.0)
        duration_ms = (end_s - start_s) * 1000.0
        if duration_ms < min_silence_ms:
            continue
        safe_start = start_s + edge_ms / 1000.0
        safe_end = end_s - edge_ms / 1000.0
        if safe_end < safe_start:
            continue
        runs.append(SilenceRun(start, end, start_s, end_s, safe_start, safe_end))
    metrics = {
        "noise_dbfs": noise,
        "peak_dbfs": peak,
        "dynamic_db": float(dynamic),
        "low_threshold_dbfs": float(low),
        "high_threshold_dbfs": float(high),
        "frames": int(len(db)),
        "frame_ms": frame_ms,
        "hop_ms": hop_ms,
        "min_silence_ms": min_silence_ms,
        "max_gap_ms": max_gap_ms,
        "edge_ms": edge_ms,
        "raw_low_runs": len(raw),
        "merged_low_runs": len(merged),
        "usable_silences": len(runs),
    }
    return runs, metrics


def _choose_cut(runs, start, duration, target, min_segment, max_segment):
    window_start = start + min_segment
    # Si une coupe laisse moins de `min_segment` à la fin, la dernière tranche
    # serait trop courte. On réserve donc cette queue avant de chercher un silence.
    window_end = min(start + max_segment, duration - min_segment)
    if window_end < window_start:
        return None
    candidates = []
    for run in runs:
        left = max(window_start, run.safe_start_seconds)
        right = min(window_end, run.safe_end_seconds)
        if left > right:
            continue
        cut = min(max(target, left), right)
        # Privilégie la proximité de la cible, puis la plus longue silence.
        score = (abs(cut - target), -(run.end_seconds - run.start_seconds), cut)
        candidates.append((score, cut, run))
    if not candidates:
        return None
    _, cut, run = min(candidates, key=lambda item: item[0])
    return cut, run


def plan_vad_segments(
    wav: np.ndarray,
    sr: int,
    target_seconds: float = 8.5,
    max_seconds: float = 10.5,
    min_seconds: float = 3.0,
    overlap_seconds: float = 0.5,
    allow_forced: bool = False,
    **vad_kwargs,
):
    """Plan glouton **sans backtracking** de segments.

    Chaque coupe réserve au moins `min_seconds` pour la queue. Sans mode forcé,
    `NoSilenceCutError` signifie que *ce parcours glouton* n'a pas trouvé de
    silence sûr : une autre combinaison de coupes peut encore exister. Il faut
    alors changer cible/maximum ou demander explicitement les coupes forcées.
    """
    if not (0 < min_seconds <= target_seconds <= max_seconds):
        raise ValueError("il faut 0 < min <= target <= max")
    if overlap_seconds < 0 or overlap_seconds >= min_seconds:
        raise ValueError("recouvrement invalide")
    duration = len(wav) / sr
    if duration <= 0:
        raise ValueError("durée audio nulle")
    runs, metrics = silence_runs(wav, sr, **vad_kwargs)
    segments = []
    start = 0.0
    index = 0
    while duration - start > max_seconds:
        target = start + target_seconds
        choice = _choose_cut(runs, start, duration, target, min_seconds, max_seconds)
        forced = choice is None
        if forced:
            if not allow_forced:
                latest_cut = min(start + max_seconds, duration - min_seconds)
                raise NoSilenceCutError(
                    f"aucun silence sûr dans [{start + min_seconds:.2f}, "
                    f"{latest_cut:.2f}] s (queue minimale réservée) ; recherche gloutonne "
                    "sans retour en arrière : une autre combinaison peut exister. "
                    "Changer target/max_seconds, utiliser encoder3000 ou autoriser les coupes forcées"
                )
            # En mode forcé, respecter aussi la queue minimale au lieu de créer
            # une dernière tranche de quelques centaines de millisecondes.
            cut = min(start + max_seconds, duration - min_seconds)
            run = None
        else:
            cut, run = choice
        if cut <= start + 0.05:
            raise NoSilenceCutError(f"coupe sans progression à {cut:.3f} s")
        if cut < start + min_seconds - 1e-9:
            raise NoSilenceCutError(
                f"impossible de réserver {min_seconds:.2f} s pour chaque tranche "
                f"à partir de {start:.3f} s"
            )
        segments.append({
            "index": index,
            "start_seconds": round(start, 6),
            "end_seconds": round(cut, 6),
            "duration_seconds": round(cut - start, 6),
            "start_sample": int(round(start * sr)),
            "end_sample": int(round(cut * sr)),
            "forced": bool(forced),
            "cut_in_silence": not forced,
            "overlap_seconds": 0.0,
            "silence": run.view() if run is not None else None,
        })
        index += 1
        # Une coupe forcée utilise le recouvrement demandé ; une coupe dans un
        # silence n'en utilise aucun et ne duplique donc pas l'audio.
        start = max(start + 0.05, cut - overlap_seconds) if forced else cut

    if segments and duration - start < min_seconds - 1e-6:
        raise NoSilenceCutError(
            f"dernière tranche trop courte ({duration - start:.3f} s < {min_seconds:.3f} s)"
        )
    if start < duration:
        segments.append({
            "index": index,
            "start_seconds": round(start, 6),
            "end_seconds": round(duration, 6),
            "duration_seconds": round(duration - start, 6),
            "start_sample": int(round(start * sr)),
            "end_sample": int(round(duration * sr)),
            "forced": False,
            "cut_in_silence": True,
            "overlap_seconds": (overlap_seconds if segments and segments[-1]["forced"] else 0.0),
            "silence": None,
        })
    # Le recouvrement appartient au segment qui commence après la coupe.
    for i in range(1, len(segments)):
        previous = segments[i - 1]
        current = segments[i]
        current["overlap_seconds"] = round(max(0.0, previous["end_seconds"] - current["start_seconds"]), 6)
        current["forced_seam"] = bool(previous["forced"])
    for segment in segments:
        segment.setdefault("forced_seam", False)
    return segments, {
        "duration_seconds": duration,
        "target_seconds": target_seconds,
        "max_seconds": max_seconds,
        "min_seconds": min_seconds,
        "allow_forced": allow_forced,
        "vad": metrics,
        "silences": [run.view() for run in runs],
    }


def read_pcm16_wav(path: Path, expected_sr: int = 16000):
    """Lit un WAV mono PCM16 sans réencodage pour des coupes exactes."""
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            sr = handle.getframerate()
            frames = handle.getnframes()
            raw = handle.readframes(frames)
    except (wave.Error, EOFError) as error:
        raise ValueError(f"{path}: WAV PCM16 illisible: {error}") from error
    if channels != 1 or width != 2:
        raise ValueError(f"{path}: WAV mono PCM16 requis")
    if sr != expected_sr:
        raise ValueError(f"{path}: {sr} Hz reçu, {expected_sr} Hz attendu")
    wav = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return wav, sr, raw


def write_pcm16_segment(path: Path, raw: bytes, sr: int, start_sample: int, end_sample: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(raw[start_sample * 2:end_sample * 2])


def merge_vad_texts(texts, segments, threshold=FUSION_THRESHOLD):
    """Fusionne les textes en respectant le recouvrement audio de chaque couture.

    Sans recouvrement, on concatène sans supprimer de mots ; une duplication
    textuelle suspecte rend la couture non fiable au lieu d'être silencieusement
    corrigée. Avec recouvrement, on réutilise la règle de similarité de
    `runtime/fusion.py` et on signale tout échec.
    """
    if len(texts) != len(segments):
        raise ValueError("textes et segments désalignés")
    merged_tokens, merged_norms = [], []
    seams, warnings = [], []
    for index, (text, meta) in enumerate(zip(texts, segments)):
        tokens, norms = tokenize(text)
        if index == 0:
            merged_tokens.extend(tokens)
            merged_norms.extend(norms)
            continue
        acc_idx = [j for j, value in enumerate(merged_norms) if value]
        seg_idx = [j for j, value in enumerate(norms) if value]
        acc_words = [merged_norms[j] for j in acc_idx]
        seg_words = [norms[j] for j in seg_idx]
        k, score = find_overlap(acc_words, seg_words, MAX_OVERLAP_WORDS)
        overlap = float(meta.get("overlap_seconds", 0.0) or 0.0)
        textual_overlap = k >= MIN_OVERLAP_WORDS and score >= threshold
        if overlap > 0:
            reliable = textual_overlap
            cut = seg_idx[k - 1] + 1 if reliable else 0
            kind = "overlap"
            if not reliable:
                warnings.append(
                    f"segment {index}: recouvrement non fiable (k={k}, score={score:.3f}) ; "
                    "concaténation directe"
                )
        else:
            # Pas de duplication audio à supprimer. Si le texte se recouvre
            # malgré tout, on conserve les mots et on invalide la couture.
            reliable = not textual_overlap
            cut = 0
            kind = "silence"
            if not reliable:
                warnings.append(
                    f"segment {index}: duplication textuelle possible sans recouvrement audio "
                    f"(k={k}, score={score:.3f}) ; mots conservés"
                )
        seams.append({
            "segment": index,
            "kind": kind,
            "overlap_seconds": overlap,
            "forced_seam": bool(meta.get("forced_seam", False)),
            "overlap_words": k,
            "score": round(score, 4),
            "reliable": bool(reliable),
        })
        merged_tokens.extend(tokens[cut:])
        merged_norms.extend(norms[cut:])
    return " ".join(merged_tokens), seams, warnings
