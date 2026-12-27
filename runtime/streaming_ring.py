"""Host-side slot bookkeeping for genuine ring-KV streaming.

No ANE state values are read. The host knows which absolute position occupies each
slot, plans the mask for the upcoming write, and commits only after a successful call.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class RingPlan:
    in_step: np.ndarray
    causal_mask: np.ndarray
    slot_positions: np.ndarray


class RingPositions:
    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError("Ring size must be positive")
        self.size = int(size)
        self.slot_positions = np.full(self.size, -1, dtype=np.int64)

    def reset(self) -> None:
        self.slot_positions.fill(-1)

    def plan(self, absolute_positions: list[int] | np.ndarray, window: int) -> RingPlan:
        positions = np.asarray(absolute_positions, dtype=np.int64)
        if positions.ndim != 1 or len(positions) == 0:
            raise ValueError("absolute_positions must be a non-empty 1D sequence")
        if window <= 0:
            raise ValueError("window must be positive")
        if len(positions) > 1 and not np.all(np.diff(positions) == 1):
            raise ValueError("Ring writes must be consecutive")
        start = int(positions[0])
        offset = start % self.size
        if offset + len(positions) > self.size:
            raise ValueError(
                f"Wrapped write requires two updates: offset={offset}, q={len(positions)}, size={self.size}"
            )
        slots = (start + np.arange(len(positions))) % self.size
        updated = self.slot_positions.copy()
        # The graph writes the whole query batch before attention. Include those
        # positions in the mask plan; key_pos > query_pos remains masked below.
        updated[slots] = positions
        queries = positions.reshape(1, 1, 1, -1)
        keys = updated.reshape(1, -1, 1, 1)
        allowed = (keys >= 0) & (keys <= queries) & (keys >= queries - window + 1)
        mask = np.where(allowed, 0.0, -40000.0).astype(np.float16)
        return RingPlan(
            in_step=np.array([offset], dtype=np.int32),
            causal_mask=mask,
            slot_positions=updated,
        )

    def plan_partial(
        self,
        physical_positions: list[int] | np.ndarray,
        valid_positions: list[int] | np.ndarray,
        window: int,
    ) -> RingPlan:
        """Plan a static-q write whose suffix may be padding.

        Physical writes overwrite their slots even when their outputs are unused.
        Only the valid prefix is committed and visible to attention. The caller
        must size the ring with enough guard slots that padded writes cannot
        overwrite history still required by the sliding window.
        """
        physical = np.asarray(physical_positions, dtype=np.int64)
        valid = np.asarray(valid_positions, dtype=np.int64)
        if physical.ndim != 1 or len(physical) == 0:
            raise ValueError("physical_positions must be a non-empty 1D sequence")
        if valid.ndim != 1 or len(valid) == 0 or len(valid) > len(physical):
            raise ValueError("valid_positions must be a non-empty prefix of physical_positions")
        if len(physical) > 1 and not np.all(np.diff(physical) == 1):
            raise ValueError("Ring writes must be consecutive")
        if not np.array_equal(valid, physical[:len(valid)]):
            raise ValueError("valid_positions must be a prefix of physical_positions")
        if window <= 0:
            raise ValueError("window must be positive")
        start = int(physical[0])
        offset = start % self.size
        if offset + len(physical) > self.size:
            raise ValueError(
                f"Wrapped write requires two updates: offset={offset}, q={len(physical)}, size={self.size}"
            )
        slots = (start + np.arange(len(physical))) % self.size
        visible = self.slot_positions.copy()
        visible[slots] = -1
        visible[slots[:len(valid)]] = valid
        queries = physical.reshape(1, 1, 1, -1)
        keys = visible.reshape(1, -1, 1, 1)
        allowed = (keys >= 0) & (keys <= queries) & (keys >= queries - window + 1)
        mask = np.where(allowed, 0.0, -40000.0).astype(np.float16)
        return RingPlan(
            in_step=np.array([offset], dtype=np.int32),
            causal_mask=mask,
            slot_positions=visible,
        )

    def commit(self, plan: RingPlan) -> None:
        if plan.slot_positions.shape != self.slot_positions.shape:
            raise ValueError("Ring plan shape mismatch")
        self.slot_positions = plan.slot_positions.copy()
