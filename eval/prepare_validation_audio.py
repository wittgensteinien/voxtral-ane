#!/usr/bin/env python3
"""Télécharge un petit corpus ASR réel et crée les variantes de validation.

Sources publiques CC-BY-4.0 : LibriSpeech et Multilingual LibriSpeech.
Les fichiers longs sont des concaténations avec 0,5 s de silence ; leurs
transcriptions de référence sont concaténées dans le même ordre.

Sortie par défaut : tools.paths.validation_dir() (variable VOXTRAL_VALIDATION_DIR,
sinon <work_dir>/voxtral-validation) — audio + manifest.json.
"""
import argparse
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
from datasets import load_dataset
from tools.paths import validation_dir  # noqa: E402

LIBRISPEECH = "openslr/librispeech_asr"
MLS = "facebook/multilingual_librispeech"
LICENSE = "CC-BY-4.0"

# name, dataset, config, split, row index, transcript key
SPECS = [
    ("en_clean_03", LIBRISPEECH, "clean", "test", 0, "text"),
    ("en_clean_14", LIBRISPEECH, "clean", "test", 1, "text"),
    ("en_clean_05", LIBRISPEECH, "clean", "test", 2, "text"),
    ("en_clean_23", LIBRISPEECH, "clean", "test", 3, "text"),
    ("en_clean_11", LIBRISPEECH, "clean", "test", 4, "text"),
    ("en_clean_13", LIBRISPEECH, "clean", "test", 5, "text"),
    ("en_other_05", LIBRISPEECH, "other", "test", 2, "text"),
    ("fr_10", MLS, "french", "test", 3, "transcript"),
    ("fr_13", MLS, "french", "test", 5, "transcript"),
]

SHORT_NAMES = {"en_clean_03", "en_clean_14", "en_clean_05", "en_other_05", "fr_10", "fr_13"}
LONG_SPECS = {
    "fr_long_24": ["fr_10", "fr_13"],
    "en_long_35": ["en_clean_14", "en_clean_05", "en_clean_11", "en_clean_03"],
    "en_long_58": ["en_clean_03", "en_clean_05", "en_clean_23", "en_clean_11", "en_clean_13"],
}


def decode_row(row, transcript_key):
    wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Échantillonnage inattendu : {sr} Hz")
    return wav.astype(np.float32), row[transcript_key]


def write_wav(path, wav):
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.999:
        wav = wav * (0.999 / peak)
    sf.write(str(path), wav, 16000, subtype="PCM_16")


def source_meta(name, dataset, config, split, index, row, transcript_key):
    return {
        "name": name,
        "dataset": dataset,
        "config": config,
        "split": split,
        "row_index": index,
        "source_id": str(row.get("id")),
        "source_audio_path": row["audio"].get("path"),
        "transcript_key": transcript_key,
        "license": LICENSE,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=validation_dir())
    args = ap.parse_args()
    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    for spec in SPECS:
        grouped[spec[1:4]].append(spec)

    clips = {}
    metadata = {}
    for (dataset, config, split), specs in grouped.items():
        wanted = {spec[4]: spec for spec in specs}
        print(f"Streaming {dataset} {config} {split} : indices {sorted(wanted)}", flush=True)
        ds = load_dataset(dataset, config, split=split, streaming=True).decode(False)
        for index, row in enumerate(ds):
            if index not in wanted:
                continue
            name, _, _, _, _, transcript_key = wanted[index]
            wav, transcript = decode_row(row, transcript_key)
            clips[name] = wav
            metadata[name] = source_meta(name, dataset, config, split, index, row, transcript_key)
            metadata[name]["transcript"] = transcript
            metadata[name]["duration_seconds"] = len(wav) / 16000
            if name in SHORT_NAMES:
                write_wav(audio_dir / f"{name}.wav", wav)
                print(f"  {name}: {len(wav) / 16000:.2f}s", flush=True)
            if index >= max(wanted):
                break
        del ds

    missing = set(metadata) ^ {spec[0] for spec in SPECS}
    if missing:
        raise RuntimeError(f"Extraits manquants : {sorted(missing)}")

    # Bruit blanc synthétique déterministe sur parole réelle, SNR = 15 dB.
    rng = np.random.default_rng(20261224)
    speech = clips["fr_10"]
    noise = rng.standard_normal(len(speech)).astype(np.float32)
    speech_rms = float(np.sqrt(np.mean(speech ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    target_noise_rms = speech_rms / (10 ** (15 / 20))
    noisy = speech + noise * (target_noise_rms / max(noise_rms, 1e-9))
    clips["fr_10_noise15"] = noisy.astype(np.float32)
    write_wav(audio_dir / "fr_10_noise15.wav", noisy)
    metadata["fr_10_noise15"] = {
        **metadata["fr_10"],
        "name": "fr_10_noise15",
        "duration_seconds": len(noisy) / 16000,
        "noise": "white synthetic, deterministic seed 20261224, SNR 15 dB",
    }

    manifest = {
        "sample_rate": 16000,
        "license": LICENSE,
        "sources": [LIBRISPEECH, MLS],
        "long_file_method": "real utterances concatenated with 0.5 s digital silence; references concatenated in the same order",
        "clips": {},
    }
    for name in sorted(SHORT_NAMES | {"fr_10_noise15"}):
        meta = metadata[name]
        manifest["clips"][name] = {
            **meta,
            "wav": f"audio/{name}.wav",
            "kind": "short",
        }

    for long_name, parts in LONG_SPECS.items():
        silence = np.zeros(8000, dtype=np.float32)  # 0,5 s
        wav_parts = []
        transcripts = []
        sources = []
        for index, part in enumerate(parts):
            if index:
                wav_parts.append(silence)
            wav_parts.append(clips[part])
            transcripts.append(metadata[part]["transcript"].strip())
            sources.append(metadata[part]["source_id"])
        wav = np.concatenate(wav_parts)
        transcript = " ".join(transcripts)
        write_wav(audio_dir / f"{long_name}.wav", wav)
        manifest["clips"][long_name] = {
            "name": long_name,
            "kind": "long_concatenated",
            "wav": f"audio/{long_name}.wav",
            "duration_seconds": len(wav) / 16000,
            "transcript": transcript,
            "parts": parts,
            "source_ids": sources,
            "license": LICENSE,
        }
        print(f"  {long_name}: {len(wav) / 16000:.2f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
    # Les threads de streaming HF peuvent survivre à la fin du téléchargement.
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
