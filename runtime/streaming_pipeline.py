"""End-to-end incremental audio -> mel -> ANE encoder -> ANE decoder pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from runtime.streaming_audio import FIRST_USER_SAMPLES, StreamingMelStream, initial_prompt_ids
from runtime.streaming_decoder import AneStreamingDecoder, StreamingDecoderConfig
from runtime.streaming_encoder import AneStreamingEncoder, StreamingEncoderConfig

EOS_TOKEN_ID = 2


@dataclass
class StreamingPipelineConfig:
    model_dir: Path
    encoder: StreamingEncoderConfig
    decoder: StreamingDecoderConfig


def resolve_streaming_assets(
    *,
    snapshot: Path | None = None,
    model_dir: Path | None = None,
    encoder: Path | None = None,
    chunk0: Path | None = None,
    chunk1: Path | None = None,
    lm_head: Path | None = None,
) -> dict[str, Path]:
    """Resolve streaming asset paths from an HF snapshot or explicit overrides."""
    base = snapshot
    if base is None and model_dir is not None and (model_dir / "streaming").is_dir():
        base = model_dir
    resolved_model_dir = model_dir if model_dir is not None else base
    defaults = (
        {
            "encoder": base / "streaming/encoder/encoder.aimodel",
            "chunk0": base / "streaming/decoder/chunk0/decoder.aimodel",
            "chunk1": base / "streaming/decoder/chunk1/decoder.aimodel",
            "lm_head": base / "streaming/lmhead/lmhead.aimodel",
        }
        if base is not None
        else {}
    )
    resolved = {
        "encoder": encoder or defaults.get("encoder"),
        "chunk0": chunk0 or defaults.get("chunk0"),
        "chunk1": chunk1 or defaults.get("chunk1"),
        "lm_head": lm_head or defaults.get("lm_head"),
    }
    missing = [name for name, value in resolved.items() if value is None]
    if missing:
        flags = ", ".join("--" + name.replace("_", "-") for name in missing)
        raise ValueError(f"missing required arguments (or pass --snapshot): {flags}")
    if resolved_model_dir is None:
        raise ValueError("missing --model-dir (or pass --snapshot)")
    resolved["model_dir"] = resolved_model_dir
    return resolved  # type: ignore[return-value]


class AneStreamingPipeline:
    """Single-owner incremental pipeline; every emitted token follows real audio."""

    def __init__(self, config: StreamingPipelineConfig) -> None:
        self.cfg = config
        if config.decoder.model_dir is None:
            config.decoder.model_dir = config.model_dir
        self.encoder = AneStreamingEncoder(config.encoder)
        self.decoder = AneStreamingDecoder(config.decoder)
        self.loaded = False
        self._audio: StreamingMelStream | None = None
        self._started = False
        self._finalized = False
        self.finished = False
        self.failed = False
        self.fatal_error: Exception | None = None
        self.emissions: list[dict] = []
        self._previous_text = ""

    async def load(self) -> None:
        if self.loaded:
            return
        from transformers import AutoProcessor
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.processor = AutoProcessor.from_pretrained(str(self.cfg.model_dir))
        expected_processor = {
            "num_delay_tokens": 6,
            "audio_length_per_tok": 8,
            "raw_audio_length_per_tok": 1280,
            "num_mel_frames_first_audio_chunk": 56,
            "num_samples_first_audio_chunk": 9000,
            "num_samples_per_audio_chunk": 1680,
        }
        for name, expected in expected_processor.items():
            actual = getattr(self.processor, name, None)
            if actual != expected:
                raise RuntimeError(
                    f"Unsupported model-dir processor contract: {name}={actual!r}, expected {expected!r}"
                )
        expected_features = {
            "sampling_rate": 16000,
            "n_fft": 400,
            "win_length": 400,
            "hop_length": 160,
        }
        for name, expected in expected_features.items():
            actual = getattr(self.processor.feature_extractor, name, None)
            if actual != expected:
                raise RuntimeError(
                    f"Unsupported feature-extractor contract: {name}={actual!r}, expected {expected!r}"
                )
        mel_filters = getattr(self.processor.feature_extractor, "mel_filters", None)
        mel_shape = getattr(mel_filters, "shape", None)
        if mel_shape != (201, 128):
            raise RuntimeError(
                f"Unsupported feature-extractor contract: mel_filters {mel_shape} != (201, 128)"
            )
        self.tokenizer = MistralTokenizer.from_file(str(self.cfg.model_dir / "tekken.json"))
        await self.encoder.load()
        await self.decoder.load()
        self.loaded = True

    @property
    def text(self) -> str:
        return self._previous_text

    @property
    def user_samples(self) -> int:
        return self._audio.user_samples if self._audio is not None else 0

    @property
    def can_finalize(self) -> bool:
        return self.user_samples >= FIRST_USER_SAMPLES

    def _raise_if_failed(self) -> None:
        if self.failed:
            raise RuntimeError("Stream failed; call start() with fresh audio and states") from self.fatal_error

    def _fail(self, error: Exception) -> None:
        self.failed = True
        self.fatal_error = error

    def start(self) -> None:
        if not self.loaded:
            raise RuntimeError("load() must complete before start()")
        self._audio = StreamingMelStream(self.processor.feature_extractor)
        self._started = False
        self._finalized = False
        self.finished = False
        self.failed = False
        self.fatal_error = None
        self.emissions = []
        self._previous_text = ""

    async def warmup(self) -> dict:
        """Execute every graph once before capture, then reset the stream."""
        if not self.loaded:
            raise RuntimeError("load() must complete before warmup()")
        started = time.perf_counter()
        initial_mel = np.full(
            (1, 128, self.cfg.encoder.prefill_mel), -0.625, dtype=np.float32
        )
        step_mel = np.full((1, 128, self.cfg.encoder.step_mel), -0.625, dtype=np.float32)
        encoded = await self.encoder.prefill(initial_mel)
        decoded = await self.decoder.prefill(initial_prompt_ids(), encoded["audio_embeds"])
        prefill_ms = (time.perf_counter() - started) * 1000.0
        step_started = time.perf_counter()
        encoded_step = await self.encoder.step(step_mel)
        decoded_step = await self.decoder.step(encoded_step["audio_embeds"])
        step_ms = (time.perf_counter() - step_started) * 1000.0
        self.start()
        return {
            "prefill_ms": prefill_ms,
            "step_ms": step_ms,
            "total_ms": (time.perf_counter() - started) * 1000.0,
            "prefill_token": int(decoded["token"]),
            "step_token": int(decoded_step["token"]),
        }

    def _decode(self) -> str:
        ids = [token for token in self.decoder.host.generated_ids if token != EOS_TOKEN_ID]
        return self.tokenizer.decode(ids) if ids else ""

    def _emit(self, token: int, timing: dict) -> dict:
        started = time.perf_counter()
        text = self._decode()
        if text.startswith(self._previous_text):
            delta = text[len(self._previous_text):]
            reset = False
        else:
            delta = text
            reset = True
        self._previous_text = text
        timing["text_ms"] = (time.perf_counter() - started) * 1000.0
        if token == EOS_TOKEN_ID:
            self.finished = True
        return {
            "token": int(token),
            "delta": delta,
            "text": text,
            "reset": reset,
            "generated_tokens": len(self.decoder.host.generated_ids),
            "timing": timing,
        }

    async def _drain(self) -> list[dict]:
        if self._audio is None:
            raise RuntimeError("start() must be called before appending audio")
        emissions = []
        while not self.finished:
            iteration_started = time.perf_counter()
            mel_started = time.perf_counter()
            mel = self._audio.next_mel()
            if mel is None:
                break
            mel_ms = (time.perf_counter() - mel_started) * 1000.0
            if not self._started:
                encoded = await self.encoder.prefill(mel)
                decoded = await self.decoder.prefill(
                    initial_prompt_ids(), encoded["audio_embeds"]
                )
                self._started = True
            else:
                encoded = await self.encoder.step(mel)
                decoded = await self.decoder.step(encoded["audio_embeds"])
            timing = {
                "mel_ms": mel_ms,
                "encoder_call_ms": encoded["call_ms"],
                "encoder_wall_ms": encoded["wall_ms"],
                "decoder_ms": sum(batch["total_ms"] for batch in decoded["batches"]),
                "decoder_batches": decoded["batches"],
            }
            emission = self._emit(int(decoded["token"]), timing)
            emission["timing"]["total_ms"] = (time.perf_counter() - iteration_started) * 1000.0
            emissions.append(emission)
            self.emissions.append(emission)
        return emissions

    async def append(self, samples: np.ndarray) -> list[dict]:
        self._raise_if_failed()
        if self._finalized:
            raise RuntimeError("Cannot append after finalize()")
        if self.finished:
            raise RuntimeError("EOS was emitted; call start() for a new stream")
        if self._audio is None:
            self.start()
        self._audio.append(samples)
        try:
            return await self._drain()
        except Exception as error:
            self._fail(error)
            raise

    async def finalize(self) -> list[dict]:
        self._raise_if_failed()
        if self._audio is None:
            raise RuntimeError("start() must be called before finalize()")
        if self._finalized or self.finished:
            return []
        # Short input is a user error, not an ANE failure: more audio may be appended.
        self._audio.finalize()
        try:
            emissions = await self._drain()
        except Exception as error:
            self._fail(error)
            raise
        self._finalized = True
        return emissions
