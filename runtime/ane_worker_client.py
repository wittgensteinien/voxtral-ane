#!/usr/bin/env python3
"""Client local lightweight pour runtime/ane_worker.py (stdlib uniquement)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.ane_defaults import (
    DEFAULT_MIN_RMS_DB,
    DEFAULT_MIN_TEXT_LOGPROB,
    DEFAULT_MIN_TEXT_MARGIN,
    DEFAULT_VAD_THRESHOLD_DB,
)
from runtime.ane_worker_protocol import WorkerProtocolError, request
from tools.paths import worker_socket


def _path(value: str | Path) -> str:
    return str(Path(value).expanduser().resolve())


def _temperatures(value: str) -> list[float]:
    try:
        result = [float(item) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("températures attendues, ex. 0.2,0.4") from error
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("les températures doivent être > 0")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path, default=worker_socket())
    parser.add_argument("--timeout", type=float, default=900.0)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("health")
    subparsers.add_parser("stats")
    subparsers.add_parser("shutdown")
    transcribe = subparsers.add_parser("transcribe")
    transcribe.add_argument("--wav", type=Path, required=True)
    transcribe.add_argument("--audio-embeds", type=Path, default=None)
    transcribe.add_argument("--save-embeds", type=Path, default=None)
    transcribe.add_argument("--output-dir", type=Path, default=None)
    transcribe.add_argument("--spec-draft", type=int, default=32)
    transcribe.add_argument("--max-new", type=int, default=None)
    transcribe.add_argument("--fallback", choices=("none", "auto", "shift", "sample"), default="auto")
    transcribe.add_argument("--shift-ms", type=int, default=120)
    transcribe.add_argument("--temperatures", type=_temperatures, default=[0.2, 0.4])
    transcribe.add_argument("--seed", type=int, default=0)
    transcribe.add_argument("--vad-threshold-db", type=float, default=DEFAULT_VAD_THRESHOLD_DB)
    transcribe.add_argument("--min-rms-db", type=float, default=DEFAULT_MIN_RMS_DB)
    transcribe.add_argument("--min-text-margin", type=float, default=DEFAULT_MIN_TEXT_MARGIN)
    transcribe.add_argument("--min-text-logprob", type=float, default=DEFAULT_MIN_TEXT_LOGPROB)
    transcribe.add_argument("--no-suppress-non-speech", action="store_true")
    args = parser.parse_args()

    payload = {"op": args.command}
    if args.command == "transcribe":
        payload.update({
            "wav": _path(args.wav),
            "spec_draft": args.spec_draft,
            "fallback": args.fallback,
            "shift_ms": args.shift_ms,
            "temperatures": args.temperatures,
            "seed": args.seed,
            "vad_threshold_db": args.vad_threshold_db,
            "min_rms_db": args.min_rms_db,
            "min_text_margin": args.min_text_margin,
            "min_text_logprob": args.min_text_logprob,
            "suppress_non_speech": not args.no_suppress_non_speech,
        })
        if args.audio_embeds is not None:
            payload["audio_embeds"] = _path(args.audio_embeds)
        if args.save_embeds is not None:
            payload["save_embeds"] = _path(args.save_embeds)
        if args.max_new is not None:
            payload["max_new"] = args.max_new

    started = time.perf_counter()
    try:
        result = request(args.socket, payload, timeout=args.timeout)
    except WorkerProtocolError as error:
        parser.exit(1, f"erreur: {error}\n")
    wall_seconds = time.perf_counter() - started

    if args.command != "transcribe":
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return

    timing = dict(result["timing"])
    # `total_seconds` reste le temps chaud du worker, hors chargement initial.
    timing["client_wall_seconds"] = float(wall_seconds)
    timing["worker_load_seconds"] = float(result["worker"]["load_seconds"])
    timing["worker_startup_seconds"] = float(result["worker"]["startup_seconds"])
    timing["worker_request_count"] = int(result["worker"]["request_count"])
    text = str(result["text"])
    generated = result["generated_ids"]
    print(f"\n=== TRANSCRIPTION WORKER ===\n{text}\n =============================", flush=True)
    print(
        f"worker chaud: {timing['total_seconds']:.3f}s | wall client: {wall_seconds:.3f}s | "
        f"chargement initial: {timing['worker_load_seconds']:.3f}s | "
        f"fallback: {timing['fallback_gate']} ({timing['selected_attempt']})",
        flush=True,
    )
    if args.output_dir is not None:
        destination = args.output_dir.expanduser()
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "text.txt").write_text(text)
        (destination / "generated_ids.json").write_text(json.dumps(generated))
        (destination / "timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2, allow_nan=False))
        detection = {
            "initial": result["initial_detection"],
            "selected": result["detection"],
            "attempts": result["attempts"],
        }
        (destination / "detection.json").write_text(
            json.dumps(detection, ensure_ascii=False, indent=2, allow_nan=False)
        )
        print(f"artefacts: {destination}", flush=True)


if __name__ == "__main__":
    main()
