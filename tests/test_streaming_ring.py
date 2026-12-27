#!/usr/bin/env python3
"""Pure host tests for ring-KV position and mask bookkeeping (no ANE)."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.streaming_ring import RingPositions  # noqa: E402


class StreamingRingTest(unittest.TestCase):
    def test_plan_does_not_commit_until_success(self):
        ring = RingPositions(756)
        plan = ring.plan(list(range(28)), 750)
        self.assertTrue(np.all(ring.slot_positions == -1))
        ring.commit(plan)
        np.testing.assert_array_equal(ring.slot_positions[:28], np.arange(28))
        self.assertTrue(np.all(ring.slot_positions[28:] == -1))

    def test_prefill_mask_is_causal_and_hf_windowed(self):
        ring = RingPositions(756)
        plan = ring.plan(list(range(28)), 750)
        self.assertEqual(int(plan.in_step[0]), 0)
        for query in (0, 13, 27):
            allowed = set(np.where(plan.causal_mask[0, :, 0, query] == 0)[0].tolist())
            self.assertEqual(allowed, set(range(query + 1)))
            self.assertTrue(np.all(plan.causal_mask[0, query + 1:, 0, query] == -40000.0))

    def test_encoder_wrap_never_loses_required_window_positions(self):
        ring = RingPositions(756)
        plan = ring.plan(list(range(28)), 750)
        ring.commit(plan)
        for start in range(28, 2000, 4):
            positions = list(range(start, start + 4))
            plan = ring.plan(positions, 750)
            for column, query in enumerate(positions):
                allowed_slots = np.where(plan.causal_mask[0, :, 0, column] == 0)[0]
                allowed_positions = set(plan.slot_positions[allowed_slots].tolist())
                expected = set(range(max(0, query - 749), query + 1))
                self.assertEqual(allowed_positions, expected, f"query={query}")
            ring.commit(plan)

    def test_decoder_ring_masks_future_and_stale_slots_after_wrap(self):
        ring = RingPositions(512)
        for start in range(0, 1024, 8):
            positions = list(range(start, start + 8))
            plan = ring.plan(positions, 8192)
            for column, query in enumerate(positions):
                allowed_slots = np.where(plan.causal_mask[0, :, 0, column] == 0)[0]
                allowed_positions = set(plan.slot_positions[allowed_slots].tolist())
                available = set(plan.slot_positions[plan.slot_positions >= 0].tolist())
                expected = {position for position in available if position <= query}
                self.assertEqual(allowed_positions, expected, f"query={query}")
                self.assertNotIn(query + 1, allowed_positions)
            ring.commit(plan)

    def test_partial_write_never_commits_padded_future(self):
        ring = RingPositions(520)
        for start in range(0, 32, 8):
            plan = ring.plan(list(range(start, start + 8)), 512)
            ring.commit(plan)
        plan = ring.plan_partial(list(range(32, 40)), list(range(32, 39)), 512)
        self.assertEqual(plan.slot_positions[39], -1)
        allowed = np.where(plan.causal_mask[0, :, 0, 6] == 0)[0]
        self.assertEqual(set(plan.slot_positions[allowed]), set(range(39)))
        ring.commit(plan)
        plan = ring.plan_partial(list(range(32, 40)), list(range(32, 40)), 512)
        allowed = np.where(plan.causal_mask[0, :, 0, 7] == 0)[0]
        self.assertEqual(set(plan.slot_positions[allowed]), set(range(40)))

    def test_decoder_guard_slots_preserve_window_with_partial_writes(self):
        ring = RingPositions(520)
        for start in range(0, 32, 8):
            plan = ring.plan(list(range(start, start + 8)), 512)
            ring.commit(plan)
        ring.commit(ring.plan_partial(list(range(32, 40)), list(range(32, 39)), 512))
        for position in range(40, 2500):
            batch_start = ((position - 1) // 8) * 8
            physical = list(range(batch_start, batch_start + 8))
            valid = list(range(batch_start, position))
            plan = ring.plan_partial(physical, valid, 512)
            for column, query in enumerate(valid):
                allowed_slots = np.where(plan.causal_mask[0, :, 0, column] == 0)[0]
                allowed_positions = set(plan.slot_positions[allowed_slots].tolist())
                expected = set(range(max(0, query - 511), query + 1))
                self.assertEqual(allowed_positions, expected, f"position={position} query={query}")
            ring.commit(plan)

    def test_wrapped_single_write_is_rejected(self):
        ring = RingPositions(8)
        with self.assertRaisesRegex(ValueError, "Wrapped write"):
            ring.plan([6, 7, 8], 750)


if __name__ == "__main__":
    unittest.main()
