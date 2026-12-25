"""Prépare des clips de généralisation jamais vus pendant les réglages.

Source : google/fleurs (FLEURS), CC-BY-4.0, voix différentes de LibriSpeech/MLS.
On prend les PREMIERS clips qui respectent les contraintes de durée, de façon
déterministe, sans les avoir utilisés pour exporter ou choisir les assets.

Sortie : <out>/audio/<name>.wav + <out>/manifest.json (même format que
prepare_validation_audio.py, donc compatible ane_batch_validate.py,
hf_batch_reference.py et compute_validation_metrics.py).

Usage (depuis la racine du projet, avec le venv coreai) :
  python3 eval/prepare_generalization_audio.py \
      --out "${VOXTRAL_ATTRIBUTION_DIR}" --per-lang 3
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_dataset

CONFIGS = [("fr_fr", "fr"), ("en_us", "en")]  # filtré par --configs


def decode_row(row):
    audio = row["audio"]
    if audio.get("array") is not None:  # dataset non streamé : audio déjà décodé
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio["sampling_rate"])
    else:
        if audio.get("bytes") is None:
            raise ValueError("audio sans bytes ni array")
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Échantillonnage inattendu : {sr} Hz")
    text = row.get("transcription") or row.get("normalized_transcription") or ""
    return wav.astype(np.float32), text.strip()


def write_wav(path, wav):
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.999:
        wav = wav * (0.999 / peak)
    sf.write(str(path), wav, 16000, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-lang", type=int, default=3)
    ap.add_argument("--min-duration", type=float, default=2.0)
    ap.add_argument("--max-duration", type=float, default=11.0,
                    help="reste sous t-mel 1600 avec l'encodeur1600")
    ap.add_argument("--split", default="test")
    ap.add_argument("--configs", nargs="*", default=None,
                    help="sous-ensemble de fr_fr/en_us (défaut : les deux)")
    ap.add_argument("--no-stream", action="store_true",
                    help="télécharge le split en une fois (plus robuste que le streaming)")
    ap.add_argument("--max-scan", type=int, default=400,
                    help="nombre maximum de lignes examinées par langue")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "sample_rate": 16000,
        "license": "CC-BY-4.0",
        "sources": ["google/fleurs"],
        "note": "clips de généralisation, jamais utilisés pour les exports/réglages",
        "clips": {},
    }

    selected = [c for c in CONFIGS if args.configs is None or c[0] in args.configs]
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():  # reprise : conserver les clips déjà préparés
        manifest = json.loads(manifest_path.read_text())
        print(f"reprise : {len(manifest['clips'])} clips déjà présents", flush=True)

    for config, lang in selected:
        print(f"=== {config} (split {args.split}) ===", flush=True)
        if args.no_stream:
            ds = load_dataset("google/fleurs", config, split=args.split)
        else:
            ds = load_dataset("google/fleurs", config, split=args.split, streaming=True).decode(False)
        kept = 0
        for i, row in enumerate(ds):
            if i >= args.max_scan or kept >= args.per_lang:
                break
            try:
                wav, text = decode_row(row)
            except Exception as exc:
                print(f"  ligne {i} ignorée : {exc}", flush=True)
                continue
            duration = len(wav) / 16000.0
            if not (args.min_duration <= duration <= args.max_duration) or not text:
                continue
            kept += 1
            name = f"gen_{lang}_{kept:02d}"
            if name in manifest["clips"]:
                print(f"  {name} déjà présent, ignoré", flush=True)
                continue
            write_wav(args.out / "audio" / f"{name}.wav", wav)
            manifest["clips"][name] = {
                "name": name,
                "kind": "short",
                "wav": f"audio/{name}.wav",
                "duration_seconds": round(duration, 3),
                "transcript": text,
                "source_ids": [f"fleurs:{config}:{row.get('id', i)}"],
                "license": "CC-BY-4.0",
            }
            print(f"  {name}: {duration:.2f} s | {text[:90]}", flush=True)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        if kept == 0:
            print(f"  /!\\ aucun clip retenu pour {config}", flush=True)

    path = args.out / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Manifeste : {path} ({len(manifest['clips'])} clips)", flush=True)
    # Les threads de streaming HF peuvent survivre au script : on termine net.
    import os
    time.sleep(0.2)
    os._exit(0)


if __name__ == "__main__":
    main()
