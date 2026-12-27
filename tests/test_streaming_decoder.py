#!/usr/bin/env python3
"""Host-only protocol tests for genuine incremental decoder scheduling."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.streaming_decoder import (  # noqa: E402
    AneStreamingDecoder,
    StreamingDecoderConfig,
    StreamingDecoderHost,
)


def audio(length, hidden=4):
    result = np.zeros((1, length, hidden), dtype=np.float32)
    for position in range(length):
        result[0, position] = position
    return result


class StreamingDecoderHostTest(unittest.TestCase):
    def test_prefill_prediction_and_audio_catch_up(self):
        host = StreamingDecoderHost(hidden_size=4)
        host.start(list(range(39)), audio(39))
        batches = []
        while True:
            batch = host.next_batch()
            if batch is None:
                break
            batches.append(batch)
            if batch.predict:
                self.assertEqual(batch.logit_index, 6)
                host.commit(batch, 100)
                break
            host.commit(batch)
        self.assertEqual([batch.batch_start for batch in batches], [0, 8, 16, 24, 32])
        self.assertEqual([len(batch.valid_positions) for batch in batches], [8, 8, 8, 8, 7])
        self.assertEqual(host.generated_ids, [100])
        self.assertEqual(len(host.token_ids), 40)
        self.assertEqual(host.audio_length, 39)
        self.assertEqual(host.ring.slot_positions[39], -1)
        self.assertIsNone(host.next_batch())

        batch = host.append_audio(np.full(4, 39, dtype=np.float32))
        self.assertEqual(batch.batch_start, 32)
        self.assertEqual(len(batch.valid_positions), 8)
        self.assertEqual(batch.logit_index, 7)
        self.assertEqual(batch.token_ids[0, -1], 100)
        host.commit(batch, 101)
        self.assertEqual(host.ring.slot_positions[39], 39)

        batch = host.append_audio(np.full(4, 40, dtype=np.float32))
        self.assertEqual(batch.batch_start, 40)
        self.assertEqual(batch.valid_positions, (40,))
        self.assertEqual(batch.logit_index, 0)
        self.assertEqual(batch.token_ids[0, 0], 101)
        np.testing.assert_array_equal(batch.token_ids[0, 1:], np.zeros(7))
        host.commit(batch, 102)

        batch = host.append_audio(np.full(4, 41, dtype=np.float32))
        self.assertEqual(batch.batch_start, 40)
        self.assertEqual(batch.valid_positions, (40, 41))
        self.assertEqual(batch.logit_index, 1)
        np.testing.assert_array_equal(batch.token_ids[0, :2], [101, 102])
        host.commit(batch, 103)
        self.assertEqual(host.generated_ids, [100, 101, 102, 103])

    def test_host_schedule_preserves_window_across_wrap(self):
        host = StreamingDecoderHost(hidden_size=4)
        host.start(list(range(39)), audio(39))
        while True:
            batch = host.next_batch()
            if batch.predict:
                host.commit(batch, 1000)
                break
            host.commit(batch)
        for position in range(40, 701):
            batch = host.append_audio(np.zeros(4, dtype=np.float32))
            for column, query in enumerate(batch.valid_positions):
                allowed_slots = np.where(batch.plan.causal_mask[0, :, 0, column] == 0)[0]
                allowed = set(batch.plan.slot_positions[allowed_slots].tolist())
                self.assertEqual(allowed, set(range(max(0, query - 511), query + 1)))
            host.commit(batch, 1000 + position)
        self.assertEqual(host.audio_length, 700)

    def test_commit_validates_token_before_ring_mutation(self):
        host = StreamingDecoderHost(hidden_size=4)
        host.start(list(range(16)), audio(16))
        batch = host.next_batch()
        self.assertFalse(batch.predict)
        before = host.ring.slot_positions.copy()
        with self.assertRaisesRegex(RuntimeError, "does not take a token"):
            host.commit(batch, 123)
        np.testing.assert_array_equal(host.ring.slot_positions, before)
        self.assertIs(host._pending, batch)
        host.commit(batch)

        while True:
            batch = host.next_batch()
            if batch.predict:
                break
            host.commit(batch)
        before = host.ring.slot_positions.copy()
        with self.assertRaisesRegex(RuntimeError, "requires predicted_token"):
            host.commit(batch)
        np.testing.assert_array_equal(host.ring.slot_positions, before)
        self.assertIs(host._pending, batch)
        host.commit(batch, 100)
        self.assertEqual(host.generated_ids, [100])

    def test_q4_schedule_uses_four_position_batches(self):
        host = StreamingDecoderHost(hidden_size=4, query_len=4)
        host.start(list(range(10)), audio(10))
        batches = []
        while True:
            batch = host.next_batch()
            batches.append(batch)
            if batch.predict:
                self.assertEqual(batch.logit_index, 1)
                host.commit(batch, 100)
                break
            host.commit(batch)
        self.assertEqual([batch.batch_start for batch in batches], [0, 4, 8])
        self.assertEqual([len(batch.valid_positions) for batch in batches], [4, 4, 2])
        batch = host.append_audio(np.zeros(4, dtype=np.float32))
        self.assertEqual(batch.batch_start, 8)
        self.assertEqual(batch.valid_positions, (8, 9, 10))
        self.assertEqual(batch.logit_index, 2)
        self.assertEqual(batch.token_ids[0, 2], 100)
        host.commit(batch, 101)
        batch = host.append_audio(np.zeros(4, dtype=np.float32))
        self.assertEqual(batch.valid_positions, (8, 9, 10, 11))
        self.assertEqual(batch.logit_index, 3)
        host.commit(batch, 102)
        batch = host.append_audio(np.zeros(4, dtype=np.float32))
        self.assertEqual(batch.batch_start, 12)
        self.assertEqual(batch.valid_positions, (12,))

    def test_rope_exhaustion_is_explicit(self):
        host = StreamingDecoderHost(hidden_size=4, rope_positions=64)
        host.start(list(range(63)), audio(63))
        while True:
            batch = host.next_batch()
            if batch.predict:
                host.commit(batch, 100)
                break
            host.commit(batch)
        host.commit(host.append_audio(np.zeros(4, dtype=np.float32)), 101)
        with self.assertRaisesRegex(ValueError, "RoPE table exhausted"):
            host.append_audio(np.zeros(4, dtype=np.float32))
        self.assertEqual(host.audio_length, 64)
        self.assertEqual(len(host.token_ids), 65)
        self.assertIsNone(host._pending)

    def test_audio_cannot_arrive_before_initial_prediction(self):
        host = StreamingDecoderHost(hidden_size=4)
        host.start(list(range(39)), audio(39))
        with self.assertRaisesRegex(RuntimeError, "after a committed prediction"):
            host.append_audio(np.zeros(4, dtype=np.float32))

    def test_graph_context_must_match_ring(self):
        config = StreamingDecoderConfig(
            chunk0=Path("chunk0"), chunk1=Path("chunk1"), lm_head=Path("lm"),
            context=512, ring_size=520,
        )
        with self.assertRaisesRegex(ValueError, "context must equal ring_size"):
            AneStreamingDecoder(config)

    def test_load_cpu_embed_table_from_npy(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = np.arange(12, dtype=np.float16).reshape(3, 4)
            np.save(root / "embed_tokens.fp16.npy", table)
            dec = AneStreamingDecoder(StreamingDecoderConfig(
                chunk0=root / "chunk0/decoder.aimodel",
                chunk1=root / "chunk1/decoder.aimodel",
                lm_head=root / "lm/lmhead.aimodel",
                model_dir=root,
                hidden_size=4,
            ))
            loaded = dec._load_cpu_embed_table()
            np.testing.assert_array_equal(loaded, table)

    def test_load_cpu_embed_table_from_hf_snapshot_layout(self) -> None:
        import tempfile
        from pathlib import Path
        from runtime.streaming_decoder import AneStreamingDecoder, StreamingDecoderConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = np.arange(16, dtype=np.float16).reshape(4, 4)
            (root / "streaming").mkdir()
            np.save(root / "streaming/embed_tokens.fp16.npy", table)
            dec = AneStreamingDecoder(StreamingDecoderConfig(
                chunk0=root / "streaming/decoder/chunk0/decoder.aimodel",
                chunk1=root / "streaming/decoder/chunk1/decoder.aimodel",
                lm_head=root / "streaming/lmhead/lmhead.aimodel",
                model_dir=root,
                hidden_size=4,
            ))
            loaded = dec._load_cpu_embed_table()
            np.testing.assert_array_equal(loaded, table)

    def test_invoke_coreai_function_clears_retained_raw_result_dict(self) -> None:
        import asyncio
        from runtime.coreai_call import invoke_coreai_function

        class FakeTensor:
            def __init__(self, value: str) -> None:
                self.value = value

            def to_dlpack(self):
                return self.value

        class FakeNDArray:
            def __init__(self, tensor: FakeTensor) -> None:
                self._tensor = tensor

            @classmethod
            def _wrap(cls, tensor: FakeTensor) -> "FakeNDArray":
                return cls(tensor)

        leaked_refs: list[dict] = []

        class FakeInferenceFunction:
            async def _function(self, *, inputs, state):
                raw = {"out": FakeTensor("payload"), "plain": 7}
                leaked_refs.append(raw)
                return raw

            async def __call__(self, *, inputs, state):
                raise AssertionError("should call _function directly when available")

        result = asyncio.run(
            invoke_coreai_function(
                FakeInferenceFunction(),
                inputs={"x": FakeNDArray(FakeTensor("in"))},
                state={"s": FakeNDArray(FakeTensor("st"))},
                ndarray_cls=FakeNDArray,
            )
        )
        self.assertIsInstance(result["out"], FakeNDArray)
        self.assertEqual(result["out"]._tensor.value, "payload")
        self.assertEqual(result["plain"], 7)
        self.assertEqual(leaked_refs[0], {})

    def test_invoke_coreai_function_falls_back_for_plain_mocks(self) -> None:
        import asyncio
        from runtime.coreai_call import invoke_coreai_function

        async def mock_fn(*, inputs, state):
            return {"echo": inputs["x"], "state_keys": sorted(state)}

        result = asyncio.run(
            invoke_coreai_function(mock_fn, inputs={"x": 42}, state={"k": 1}, ndarray_cls=None)
        )
        self.assertEqual(result, {"echo": 42, "state_keys": ["k"]})


if __name__ == "__main__":
    unittest.main()
