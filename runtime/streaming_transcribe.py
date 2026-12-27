#!/usr/bin/env python3
"""Validate the genuine incremental pipeline on a WAV played in small blocks."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.streaming_audio import FIRST_USER_SAMPLES
from runtime.streaming_decoder import StreamingDecoderConfig
from runtime.streaming_encoder import StreamingEncoderConfig
from runtime.streaming_pipeline import (
    AneStreamingPipeline,
    StreamingPipelineConfig,
    resolve_streaming_assets,
)
from tools.paths import DEFAULT_MODEL_DIR


def median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path,
                        help="verified Hugging Face snapshot directory containing streaming/")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--chunk0", type=Path)
    parser.add_argument("--chunk1", type=Path)
    parser.add_argument("--lm-head", type=Path)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--context", type=int, default=520)
    parser.add_argument("--query-len", type=int, default=8)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--rope-positions", type=int, default=8192)
    parser.add_argument("--prefill-mel", type=int, default=312, choices=(312,),
                        help="312 is required by the matched HF framer/prompt contract")
    parser.add_argument("--chunk-samples", type=int, default=1280)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--show-timing", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    args = parser.parse_args()
    if args.chunk_samples <= 0:
        raise ValueError("--chunk-samples must be positive")

    import soundfile as sf

    wav, sample_rate = sf.read(str(args.wav), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sample_rate != 16000:
        raise ValueError(f"16 kHz mono WAV required, got {sample_rate} Hz")
    if len(wav) < FIRST_USER_SAMPLES:
        raise ValueError(f"At least {FIRST_USER_SAMPLES} samples are required, got {len(wav)}")

    try:
        assets = resolve_streaming_assets(
            snapshot=args.snapshot,
            model_dir=args.model_dir if args.model_dir is not None else (
                None if args.snapshot is not None else DEFAULT_MODEL_DIR
            ),
            encoder=args.encoder,
            chunk0=args.chunk0,
            chunk1=args.chunk1,
            lm_head=args.lm_head,
        )
    except ValueError as error:
        parser.error(str(error))

    config = StreamingPipelineConfig(
        model_dir=assets["model_dir"],
        encoder=StreamingEncoderConfig(
            asset=assets["encoder"],
            model_dir=assets["model_dir"],
            prefill_mel=args.prefill_mel,
        ),
        decoder=StreamingDecoderConfig(
            chunk0=assets["chunk0"],
            chunk1=assets["chunk1"],
            lm_head=assets["lm_head"],
            model_dir=assets["model_dir"],
            context=args.context,
            ring_size=args.context,
            query_len=args.query_len,
            window=args.window,
            rope_positions=args.rope_positions,
        ),
    )
    pipeline = AneStreamingPipeline(config)
    await pipeline.load()
    warmup_stats = None
    if args.warmup:
        warmup_stats = await pipeline.warmup()
        if args.show_timing:
            print(f"Warmup: {warmup_stats}", flush=True)
    else:
        pipeline.start()

    def print_emissions(emissions):
        for emission in emissions:
            print(emission["delta"], end="", flush=True)
            if args.show_timing:
                timing = emission["timing"]
                print(
                    f"\n[token={emission['token']} total={timing['total_ms']:.2f} ms "
                    f"mel={timing['mel_ms']:.2f} enc={timing['encoder_wall_ms']:.2f} "
                    f"dec={timing['decoder_ms']:.2f} text={timing['text_ms']:.2f}]",
                    end="", flush=True,
                )

    for start in range(0, len(wav), args.chunk_samples):
        emissions = await pipeline.append(wav[start:start + args.chunk_samples])
        print_emissions(emissions)
        if pipeline.finished:
            break
    if not pipeline.finished:
        print_emissions(await pipeline.finalize())
    print("\n", flush=True)

    steady = [e["timing"] for e in pipeline.emissions[1:]]
    summary = {
        "text": pipeline.text,
        "emission_count": len(pipeline.emissions),
        "finished_eos": pipeline.finished,
        "encoder_load_seconds": pipeline.encoder.load_seconds,
        "decoder_load_seconds": pipeline.decoder.load_seconds,
        "warmup": warmup_stats,
        "encoder_allowed_compute_units": pipeline.encoder.allowed_compute_units,
        "decoder_allowed_compute_units": pipeline.decoder.allowed_compute_units,
        "steady_timing_ms": {
            key: {
                "median": median([timing[key] for timing in steady]),
                "p95": float(np.percentile([timing[key] for timing in steady], 95)) if steady else None,
                "max": max((timing[key] for timing in steady), default=None),
            }
            for key in ("total_ms", "mel_ms", "encoder_wall_ms", "decoder_ms", "text_ms")
        },
        "emissions": pipeline.emissions,
    }
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "result.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        (args.output_dir / "text.txt").write_text(pipeline.text + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "emissions"},
                     indent=2, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
