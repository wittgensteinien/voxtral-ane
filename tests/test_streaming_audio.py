#!/usr/bin/env python3
"""Host-only tests for incremental Voxtral mel framing (no ANE)."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.streaming_audio import (  # noqa: E402
    FIRST_USER_SAMPLES,
    StreamingMelStream,
    initial_prompt_ids,
)


class FakeFeatureExtractor:
    def __init__(self):
        self.calls = []

    def __call__(self, window, center, sampling_rate, return_tensors):
        self.calls.append({
            "length": len(window),
            "center": center,
            "sampling_rate": sampling_rate,
            "first": float(window[0]),
            "last": float(window[-1]),
        })
        frames = 312 if center else 8
        return {"input_features": np.zeros((1, 128, frames), dtype=np.float32)}


def user_samples(count, start=1):
    return np.arange(start, start + count, dtype=np.float32)


def drain(stream):
    outputs = []
    while True:
        mel = stream.next_mel()
        if mel is None:
            return outputs
        outputs.append(mel)


class StreamingAudioTest(unittest.TestCase):
    def test_online_prompt(self):
        ids = initial_prompt_ids()
        self.assertEqual(ids.shape, (39,))
        self.assertEqual(ids[0], 1)
        np.testing.assert_array_equal(ids[1:], np.full(38, 32))

    def test_initial_and_step_window_geometry(self):
        extractor = FakeFeatureExtractor()
        stream = StreamingMelStream(extractor)
        stream.append(user_samples(FIRST_USER_SAMPLES - 1))
        self.assertIsNone(stream.next_mel())
        stream.append(user_samples(1, start=FIRST_USER_SAMPLES))
        initial = stream.next_mel()
        self.assertEqual(initial.shape, (1, 128, 312))
        self.assertEqual(extractor.calls[-1]["length"], 49960)
        self.assertTrue(extractor.calls[-1]["center"])
        self.assertIsNone(stream.next_mel())

        stream.append(user_samples(1440, start=FIRST_USER_SAMPLES + 1))
        step = stream.next_mel()
        self.assertEqual(step.shape, (1, 128, 8))
        first = extractor.calls[-1]
        self.assertEqual(first["length"], 1680)
        self.assertFalse(first["center"])
        self.assertEqual(first["first"], 8761.0)
        self.assertEqual(first["last"], 10440.0)

        stream.append(user_samples(1280, start=10441))
        stream.next_mel()
        second = extractor.calls[-1]
        self.assertEqual(second["first"], 10041.0)
        self.assertEqual(second["last"], 11720.0)
        self.assertEqual(second["first"] - first["first"], 1280.0)

    def test_full_utterance_finalization_has_17_right_pad_steps(self):
        stream = StreamingMelStream(FakeFeatureExtractor())
        stream.append(user_samples(92160))
        self.assertEqual(stream.next_mel().shape, (1, 128, 312))
        before_final = drain(stream)
        self.assertEqual(len(before_final), 64)
        stream.finalize()
        self.assertEqual(stream.remaining_final_steps, 18)  # last user + 17 right
        after_final = drain(stream)
        self.assertEqual(len(after_final), 18)
        self.assertEqual(stream.steps_emitted, 82)
        self.assertEqual(stream.remaining_final_steps, 0)
        self.assertIsNone(stream.next_mel())
        with self.assertRaisesRegex(RuntimeError, "after finalize"):
            stream.append(user_samples(1))

    def test_partial_first_token_is_padded_before_right_padding(self):
        stream = StreamingMelStream(FakeFeatureExtractor())
        stream.append(user_samples(9000))
        stream.next_mel()
        self.assertEqual(drain(stream), [])
        stream.finalize()
        self.assertEqual(stream.remaining_final_steps, 18)  # 1 user + 17 right
        self.assertEqual(len(drain(stream)), 18)
        self.assertEqual(stream.steps_emitted, 18)
        # 39 initial tokens + 18 steps = 32 left + 8 user + 17 right = 57.
        self.assertEqual(39 + stream.steps_emitted, 57)

    def test_rejects_non_finite_and_multichannel_audio(self):
        stream = StreamingMelStream(FakeFeatureExtractor())
        with self.assertRaisesRegex(ValueError, "finite"):
            stream.append(np.array([np.nan], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "mono"):
            stream.append(np.zeros((2, 2), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
