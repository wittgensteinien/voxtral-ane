#!/usr/bin/env python3
"""Live localhost microphone -> incremental text on the Apple Neural Engine."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.microphone import MicrophoneCapture, list_audio_devices, select_device
from runtime.streaming_decoder import StreamingDecoderConfig
from runtime.streaming_encoder import StreamingEncoderConfig
from runtime.streaming_pipeline import (
    AneStreamingPipeline,
    StreamingPipelineConfig,
    resolve_streaming_assets,
)
from tools.paths import DEFAULT_MODEL_DIR


async def run_capture_loop(
    pipeline, capture, chunk_samples: int, print_emissions,
    record_wav: Path | None = None,
) -> None:
    """Run capture without letting Ctrl-C cancel an in-flight ANE request."""
    recording = None
    if record_wav is not None:
        record_wav.parent.mkdir(parents=True, exist_ok=True)
        recording = wave.open(str(record_wav), "wb")
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(16000)
    pending_append = None
    try:
        while True:
            samples = await asyncio.to_thread(capture.read, chunk_samples)
            if recording is not None:
                # MicrophoneCapture returns int16/32768 exactly in float32;
                # rounding + clipping restores PCM16 safely without +1.0 wrap.
                pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2")
                recording.writeframesraw(pcm.tobytes())
            pending_append = asyncio.create_task(pipeline.append(samples))
            emissions = await asyncio.shield(pending_append)
            pending_append = None
            print_emissions(emissions)
            if pipeline.finished:
                return
    except asyncio.CancelledError:
        if pending_append is not None:
            # Shield leaves the inner append running. Let its ANE future finish
            # before finalize() reuses the encoder/decoder mutable states.
            print_emissions(await pending_append)
        raise
    finally:
        if recording is not None:
            recording.close()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path,
                        help="verified Hugging Face snapshot directory containing streaming/")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--chunk0", type=Path)
    parser.add_argument("--chunk1", type=Path)
    parser.add_argument("--lm-head", type=Path)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--ffmpeg", type=Path,
                        default=Path(shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"))
    parser.add_argument("--device", help="AVFoundation audio index or device name")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--context", type=int, default=520)
    parser.add_argument("--query-len", type=int, default=8)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--rope-positions", type=int, default=8192)
    parser.add_argument("--prefill-mel", type=int, default=312, choices=(312,),
                        help="312 is required by the matched HF framer/prompt contract")
    parser.add_argument("--chunk-samples", type=int, default=1280)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--record-wav", type=Path,
                        help="record the exact mono 16 kHz PCM16 samples sent to the pipeline")
    parser.add_argument("--show-timing", action="store_true")
    args = parser.parse_args()

    devices, listing = list_audio_devices(args.ffmpeg)
    print(listing, flush=True)
    if args.list_devices:
        return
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
    device = select_device(devices, args.device)
    print(f"Selected audio device: [{device.index}] {device.name}", flush=True)

    pipeline = AneStreamingPipeline(StreamingPipelineConfig(
        model_dir=assets["model_dir"],
        encoder=StreamingEncoderConfig(
            asset=assets["encoder"], model_dir=assets["model_dir"], prefill_mel=args.prefill_mel,
        ),
        decoder=StreamingDecoderConfig(
            chunk0=assets["chunk0"], chunk1=assets["chunk1"], lm_head=assets["lm_head"],
            model_dir=assets["model_dir"],
            context=args.context, ring_size=args.context, query_len=args.query_len,
            window=args.window, rope_positions=args.rope_positions,
        ),
    ))
    await pipeline.load()
    warmup_stats = await pipeline.warmup()
    print(
        f"Warmup complete: prefill={warmup_stats['prefill_ms']:.1f} ms, "
        f"step={warmup_stats['step_ms']:.1f} ms",
        flush=True,
    )
    capture = MicrophoneCapture(device, args.ffmpeg)

    def print_emissions(emissions):
        for emission in emissions:
            if emission.get("reset"):
                print("\n" + emission["delta"], end="", flush=True)
            else:
                print(emission["delta"], end="", flush=True)
            if args.show_timing:
                timing = emission["timing"]
                print(
                    f"\n[token={emission['token']} total={timing['total_ms']:.2f} ms "
                    f"mel={timing['mel_ms']:.2f} enc={timing['encoder_wall_ms']:.2f} "
                    f"dec={timing['decoder_ms']:.2f} text={timing['text_ms']:.2f}]",
                    end="", flush=True,
                )

    def save_result():
        if not args.output_dir:
            return
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result = {
            "text": pipeline.text,
            "device": {"index": device.index, "name": device.name},
            "encoder_load_seconds": pipeline.encoder.load_seconds,
            "decoder_load_seconds": pipeline.decoder.load_seconds,
            "warmup": warmup_stats,
            "encoder_allowed_compute_units": pipeline.encoder.allowed_compute_units,
            "decoder_allowed_compute_units": pipeline.decoder.allowed_compute_units,
            "user_samples": pipeline.user_samples,
            "finished": pipeline.finished,
            "failed": pipeline.failed,
            "fatal_error": str(pipeline.fatal_error) if pipeline.fatal_error else None,
            "record_wav": str(args.record_wav) if args.record_wav else None,
            "emissions": pipeline.emissions,
        }
        (args.output_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        (args.output_dir / "text.txt").write_text(pipeline.text + "\n")

    capture.start()
    if args.record_wav:
        print(f"Recording mono 16 kHz PCM16 to {args.record_wav}", flush=True)
    print("READY — speak; Ctrl-C stops capture and drains right padding.", flush=True)
    try:
        await run_capture_loop(
            pipeline, capture, args.chunk_samples, print_emissions,
            record_wav=args.record_wav,
        )
    except asyncio.CancelledError:
        print("\nCapture interrupted; finalizing…", flush=True)
    finally:
        capture.close()
        try:
            if not pipeline.finished and not pipeline.failed:
                if pipeline.can_finalize:
                    print_emissions(await pipeline.finalize())
                else:
                    print(
                        f"\nCapture too short ({pipeline.user_samples} samples); no transcription.",
                        flush=True,
                    )
        finally:
            save_result()
    print(f"\n=== FINAL ===\n{pipeline.text}\n===========", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
