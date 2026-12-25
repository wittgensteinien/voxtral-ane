#!/usr/bin/env python3
"""Transcription Voxtral sur ANE, avec détecteur de dégénérescence optionnel.

Le CLI conserve les options de l'ancien monolithe. La chaîne est maintenant
portée par `ane_pipeline.AnePipeline`, réutilisable par le worker chaud :
les AIModel et la table d'embedding sont chargés une fois, tandis que les
states KV et les wrappers NDArray sont recréés à chaque essai.

Exemples (depuis la racine du projet) :
  python3 runtime/transcribe_ane.py \
      --wav assets/ane/test_fr.wav --encoder assets/ane/encoder1600/encoder.aimodel \
      --chunks assets/ane/pal4/chunk0/decoder.aimodel assets/ane/pal4/chunk1/decoder.aimodel \
      --lm-head assets/ane/lmhead/lmhead.aimodel --spec-draft 32 --fallback auto

`total_seconds` dans timing.json est le temps CLI froid (lecture, chargement
des assets et tous les essais). `hot_total_seconds` isole le temps de la ou
des passes de transcription, hors chargement initial.
"""
import argparse
import asyncio
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np

from runtime.ane_defaults import (  # noqa: E402
    DEFAULT_MIN_RMS_DB,
    DEFAULT_MIN_TEXT_LOGPROB,
    DEFAULT_MIN_TEXT_MARGIN,
    DEFAULT_VAD_THRESHOLD_DB,
)
from runtime.ane_pipeline import AnePipeline, PipelineConfig  # noqa: E402

# Le paquet « export » s'importe via importlib (pas de syntaxe import dédiée).
ex_dec = importlib.import_module("export.export_voxtral_decoder")


def _temperatures(value: str) -> tuple[float, ...]:
    try:
        result = tuple(float(item) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("températures attendues, ex. 0.2,0.4") from error
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("les températures doivent être > 0")
    return result


def _strict_json(value):
    """Remplace les flottants non finis avant une écriture JSON stricte."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _strict_json(value.item())
    if isinstance(value, np.ndarray):
        return f"<ndarray shape={list(value.shape)} dtype={value.dtype}>"
    if isinstance(value, dict):
        return {str(key): _strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json(item) for item in value]
    return value


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, default=None,
                    help="asset encodeur ANE (requis sauf si --audio-embeds est fourni)")
    ap.add_argument("--chunks", type=Path, nargs="+", required=True)
    ap.add_argument("--lm-head", type=Path, default=None,
                    help="asset lm_head ANE (requis seulement si --lm-device ane)")
    ap.add_argument("--t-mel", type=int, default=1600)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--prefill-qlen", type=int, default=8, choices=(8, 16, 64),
                    help="qlen du prefill ; les states KV sont partagés avec le decode q8")
    ap.add_argument("--model-dir", type=Path, default=ex_dec.MODEL_DIR)
    ap.add_argument("--compute-unit", type=str, default="neural-engine",
                    choices=["neural-engine", "gpu", "cpu"])
    ap.add_argument("--lm-device", type=str, default="ane",
                    choices=["ane", "gpu", "cpu"],
                    help="device du lm_head : ANE, ou table torch hors ANE sur gpu/cpu")
    ap.add_argument("--spec-draft", type=int, default=-1,
                    help="token de draft spéculatif ; -1 désactive (32 = token d'attente)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--audio-embeds", type=Path, default=None,
                    help="injecte des audio_embeds précalculés (.npy [1,T,3072]) au lieu de l'encodeur ANE")
    ap.add_argument("--save-embeds", type=Path, default=None,
                    help="sauvegarde les audio_embeds de l'essai sélectionné (.npy)")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="écrit generated_ids.json, text.txt, timing.json et detection.json")
    ap.add_argument("--fallback", choices=("none", "auto", "shift", "sample"), default="none",
                    help="repli résident après dégénérescence + parole VAD (défaut: none, compatible avec les anciens benchmarks)")
    ap.add_argument("--fallback-shift-ms", type=int, default=120,
                    help="préfixe de silence déterministe du premier repli (défaut: 120 ms)")
    ap.add_argument("--fallback-temperatures", type=_temperatures, default=(0.2, 0.4),
                    help="températures de sampling sur les logits, ex. 0.2,0.4")
    ap.add_argument("--seed", type=int, default=0, help="graine du sampling de repli")
    ap.add_argument("--vad-threshold-db", type=float, default=DEFAULT_VAD_THRESHOLD_DB,
                    help="plancher absolu du VAD relatif ; -80 rejette le silence numérique")
    ap.add_argument("--min-rms-db", type=float, default=DEFAULT_MIN_RMS_DB,
                    help="plancher RMS global pour autoriser un repli")
    ap.add_argument("--min-text-margin", type=float, default=DEFAULT_MIN_TEXT_MARGIN,
                    help="marge top1-top2 moyenne minimale pour accepter un candidat de repli (défaut provisoire: 2.0)")
    ap.add_argument("--min-text-logprob", type=float, default=DEFAULT_MIN_TEXT_LOGPROB,
                    help="log-probabilité moyenne minimale pour accepter un candidat de repli (défaut provisoire: -2.0)")
    ap.add_argument("--no-suppress-non-speech", action="store_true",
                    help="désactive la suppression des seuls textes suspects quand la VAD dit non-parole")
    args = ap.parse_args()

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.audio_embeds is None and args.encoder is None:
        raise ValueError("--encoder requis sauf si --audio-embeds est fourni")
    if args.lm_device == "ane" and args.lm_head is None:
        raise ValueError("--lm-head requis avec --lm-device ane")

    # Le temps froid inclut la lecture du WAV, le processeur, le chargement
    # des assets et tous les essais, comme dans l'ancien CLI.
    cold_started = time.perf_counter()
    import soundfile as sf

    wav, sr = sf.read(str(args.wav), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"PoC : WAV 16 kHz requis (reçu {sr} Hz)")
    injected = np.load(args.audio_embeds) if args.audio_embeds is not None else None

    config = PipelineConfig(
        model_dir=args.model_dir,
        chunks=list(args.chunks),
        encoder=args.encoder,
        lm_head=args.lm_head,
        t_mel=args.t_mel,
        ctx=args.ctx,
        prefill_qlen=args.prefill_qlen,
        compute_unit=args.compute_unit,
        lm_device=args.lm_device,
        max_new=args.max_new,
    )
    pipeline = AnePipeline(config)
    await pipeline.load(load_encoder=injected is None)
    result = await pipeline.transcribe(
        wav,
        sr=sr,
        audio_embeds=injected,
        spec_draft=args.spec_draft,
        max_new=args.max_new,
        fallback=args.fallback,
        shift_ms=args.fallback_shift_ms,
        temperatures=args.fallback_temperatures,
        seed=args.seed,
        vad_threshold_db=args.vad_threshold_db,
        min_rms_db=args.min_rms_db,
        min_text_margin=args.min_text_margin,
        min_text_logprob=args.min_text_logprob,
        suppress_non_speech=not args.no_suppress_non_speech,
    )
    cold_total = time.perf_counter() - cold_started
    hot_total = float(result["timing"]["total_seconds"])
    timing = dict(result["timing"])
    timing["asset_load_seconds"] = float(pipeline.load_seconds)
    timing["hot_total_seconds"] = hot_total
    timing["total_seconds"] = float(cold_total)
    timing["fallback_temperatures"] = list(args.fallback_temperatures)
    timing["seed"] = int(args.seed)

    generated = [int(token) for token in result["generated_ids"]]
    text = str(result["text"])
    if args.output_dir is not None:
        (args.output_dir / "generated_ids.json").write_text(json.dumps(generated))
    print(f"ids générés: {generated}", flush=True)
    print(f"\n=== TRANSCRIPTION ===\n{text}\n =====================", flush=True)
    print(
        f"total froid: {cold_total:.2f}s | chaud: {hot_total:.2f}s | "
        f"assets: {pipeline.load_seconds:.2f}s | fallback: {timing['fallback_gate']} "
        f"({timing['selected_attempt']})",
        flush=True,
    )
    for attempt in timing["attempts"]:
        print(
            "essai {attempt}: {seconds} | chars={chars} | raisons={reasons} | "
            "marge={margin} | logprob={logprob} {error}".format(
                attempt=attempt["attempt"],
                seconds=(f"{attempt['total_seconds']:.2f}s" if attempt["total_seconds"] is not None else "erreur"),
                chars=attempt["text_chars"],
                reasons=attempt["reasons"],
                margin=attempt["mean_text_margin"],
                logprob=attempt["mean_text_logprob"],
                error=(f"| {attempt['error_type']}: {attempt['error']}" if attempt["error"] else ""),
            ),
            flush=True,
        )

    if args.save_embeds is not None:
        args.save_embeds.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_embeds, result["_audio_embeds"])
        print(f"embeds sauvegardés : {args.save_embeds}", flush=True)
    if args.output_dir is not None:
        (args.output_dir / "text.txt").write_text(text)
        (args.output_dir / "timing.json").write_text(json.dumps(_strict_json(timing), indent=2, allow_nan=False))
        detection = {
            "initial": result["initial_detection"],
            "selected": result["detection"],
            "attempts": timing["attempts"],
        }
        (args.output_dir / "detection.json").write_text(json.dumps(_strict_json(detection), indent=2, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())
