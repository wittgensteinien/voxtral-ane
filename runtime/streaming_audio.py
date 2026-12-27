"""Incremental raw-audio -> log-mel framing for Voxtral Realtime.

The absolute sample timeline starts with 32 left-padding tokens (40960 zeros).
User audio starts at absolute sample 40960. The first emission is the fused HF
online initialization: 40960 zeros + the first 9000 user samples, center=True,
which produces 312 mel frames / 39 audio tokens. Computing left padding and the
first chunk separately is incorrect at their junction.

Later emissions use 1680-sample windows, center=False, stride 1280. The first
window starts at absolute 49720 (user sample 8760), and produces 8 mel frames /
one audio token. Finalization pads the user audio to a whole 1280-sample token,
adds 17 right-padding tokens and drains the remaining windows.

This module only does host framing. It owns no ANE asset or mutable KV state.
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
SAMPLES_PER_TOKEN = 1280
MEL_FRAMES_PER_TOKEN = 8
LEFT_PAD_TOKENS = 32
DELAY_TOKENS = 6
RIGHT_PAD_TOKENS = 17  # 6 delay + 1 BOS + 10 word-buffer tokens
LEFT_PAD_SAMPLES = LEFT_PAD_TOKENS * SAMPLES_PER_TOKEN
RIGHT_PAD_SAMPLES = RIGHT_PAD_TOKENS * SAMPLES_PER_TOKEN
FIRST_USER_SAMPLES = 9000
INITIAL_ABSOLUTE_SAMPLES = LEFT_PAD_SAMPLES + FIRST_USER_SAMPLES  # 49960
INITIAL_MEL_FRAMES = 312
INITIAL_USER_TOKENS = 7
FIRST_STEP_ABSOLUTE = 49720  # user sample 8760
STEP_WINDOW_SAMPLES = 1680
STEP_STRIDE_SAMPLES = SAMPLES_PER_TOKEN
STEP_MEL_FRAMES = 8
FINAL_EXTRA_SAMPLES = 4096  # host slack only; never emitted as extra tokens
BOS_TOKEN_ID = 1
STREAMING_PAD_TOKEN_ID = 32


def initial_prompt_ids() -> np.ndarray:
    """HF online prompt: BOS + 32 left pads + 6 delay pads (39 tokens)."""
    return np.array(
        [BOS_TOKEN_ID] + [STREAMING_PAD_TOKEN_ID] * (LEFT_PAD_TOKENS + DELAY_TOKENS),
        dtype=np.int32,
    )


def _numpy_features(result) -> np.ndarray:
    value = result["input_features"]
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)


class StreamingMelStream:
    """Pull-based incremental mel framer; call `next_mel()` after appends."""

    def __init__(self, feature_extractor) -> None:
        self.feature_extractor = feature_extractor
        self._start = 0
        self._data = np.zeros(LEFT_PAD_SAMPLES, dtype=np.float32)
        self._user_samples = 0
        self._next_step = FIRST_STEP_ABSOLUTE
        self._initial_emitted = False
        self._steps_emitted = 0
        self._finalized = False
        self._remaining_final_steps = 0

    @property
    def user_samples(self) -> int:
        return self._user_samples

    @property
    def initial_emitted(self) -> bool:
        return self._initial_emitted

    @property
    def steps_emitted(self) -> int:
        return self._steps_emitted

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def remaining_final_steps(self) -> int:
        return self._remaining_final_steps

    def _append_absolute(self, samples: np.ndarray) -> None:
        if not len(samples):
            return
        self._data = np.concatenate([self._data, samples])

    def append(self, samples: np.ndarray) -> None:
        """Append mono 16 kHz float32 user samples (not absolute padding)."""
        if self._finalized:
            raise RuntimeError("Cannot append user audio after finalize()")
        values = np.asarray(samples, dtype=np.float32)
        if values.ndim != 1:
            raise ValueError("Expected mono 1D samples")
        if not np.isfinite(values).all():
            raise ValueError("Audio samples must be finite")
        self._append_absolute(values)
        self._user_samples += len(values)

    def _prune(self) -> None:
        drop = self._next_step - self._start
        if drop < 0:
            raise RuntimeError("Invalid audio buffer position")
        if drop:
            self._data = self._data[drop:].copy()
            self._start = self._next_step

    def _extract(self, start: int, length: int, center: bool) -> np.ndarray:
        end = start + length
        available = self._start + len(self._data) - start
        if start < self._start or available < length:
            raise RuntimeError(f"Audio window [{start}, {end}) is no longer buffered")
        window = np.ascontiguousarray(self._data[start - self._start:end - self._start])
        result = self.feature_extractor(
            window,
            center=center,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
        return _numpy_features(result)

    def _emit_initial(self) -> np.ndarray:
        mel = self._extract(0, INITIAL_ABSOLUTE_SAMPLES, center=True)
        if mel.shape != (1, 128, INITIAL_MEL_FRAMES):
            raise RuntimeError(f"Unexpected initial mel shape: {mel.shape}")
        self._initial_emitted = True
        self._prune()
        return mel

    def _emit_step(self) -> np.ndarray:
        mel = self._extract(self._next_step, STEP_WINDOW_SAMPLES, center=False)
        if mel.shape != (1, 128, STEP_MEL_FRAMES):
            raise RuntimeError(f"Unexpected step mel shape: {mel.shape}")
        self._next_step += STEP_STRIDE_SAMPLES
        self._steps_emitted += 1
        if self._finalized:
            self._remaining_final_steps -= 1
        self._prune()
        return mel

    def next_mel(self) -> np.ndarray | None:
        """Return the next 312-frame initial or 8-frame step, or None if waiting."""
        if not self._initial_emitted:
            if self._user_samples < FIRST_USER_SAMPLES:
                return None
            return self._emit_initial()
        if self._finalized and self._remaining_final_steps == 0:
            return None
        available = self._start + len(self._data) - self._next_step
        if available < STEP_WINDOW_SAMPLES:
            if self._finalized:
                raise RuntimeError("Final padding ended before the planned step count")
            return None
        return self._emit_step()

    def finalize(self) -> None:
        """Pad the final partial user token and schedule the 17 right-pad steps."""
        if self._finalized:
            return
        if self._user_samples < FIRST_USER_SAMPLES:
            raise ValueError(f"At least {FIRST_USER_SAMPLES} user samples are required")
        expected_end = LEFT_PAD_SAMPLES + self._user_samples
        actual_end = self._start + len(self._data)
        if actual_end != expected_end:
            raise RuntimeError(f"Audio timeline mismatch: {actual_end} != {expected_end}")
        target_user_samples = (
            (self._user_samples + SAMPLES_PER_TOKEN - 1) // SAMPLES_PER_TOKEN
        ) * SAMPLES_PER_TOKEN
        target_user_tokens = target_user_samples // SAMPLES_PER_TOKEN
        target_steps = target_user_tokens - INITIAL_USER_TOKENS + RIGHT_PAD_TOKENS
        if self._steps_emitted > target_steps:
            raise RuntimeError("More steps were emitted than the finalized audio contains")
        user_padding = target_user_samples - self._user_samples
        self._append_absolute(np.zeros(
            user_padding + RIGHT_PAD_SAMPLES + FINAL_EXTRA_SAMPLES,
            dtype=np.float32,
        ))
        self._remaining_final_steps = target_steps - self._steps_emitted
        self._finalized = True
