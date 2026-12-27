"""Genuine incremental Voxtral decoder scheduling and Core AI runner.

The host follows the HF online invariant: after a prediction, token IDs are one
position ahead of audio embeddings. Appending the next audio embedding catches
up to that position and enables the next prediction. Static-query calls may have
a padded suffix, but only the valid prefix is committed to the ring.

The research ring defaults to 520 slots: a 512-position attention window plus
8 guard slots, so padded q8 writes cannot destroy required history at wrap.
This is still a truncated 512-token history, not HF's full 8192-token window.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from runtime.coreai_call import invoke_coreai_function
from runtime.streaming_ring import RingPlan, RingPositions


@dataclass
class DecoderBatch:
    batch_start: int
    physical_positions: tuple[int, ...]
    valid_positions: tuple[int, ...]
    token_ids: np.ndarray  # [1, Q], zero-padded suffix
    audio_embeds: np.ndarray  # [1, Q, hidden], zero-padded suffix
    plan: RingPlan
    logit_index: int | None  # None for KV-only prefill blocks

    @property
    def predict(self) -> bool:
        return self.logit_index is not None


class StreamingDecoderHost:
    """Pull-based token/audio scheduler; no Core AI imports or asset ownership."""

    def __init__(self, ring_size: int = 520, window: int = 512,
                 query_len: int = 8, hidden_size: int = 3072,
                 rope_positions: int = 8192) -> None:
        if not 0 < rope_positions <= 65536:
            raise ValueError("rope_positions must be in [1, 65536]")
        if query_len <= 0 or ring_size < window + query_len:
            raise ValueError("ring_size must include the window and q-length guard slots")
        if ring_size % query_len:
            raise ValueError("ring_size must be a multiple of query_len")
        self.query_len = int(query_len)
        self.hidden_size = int(hidden_size)
        self.window = int(window)
        self.rope_positions = int(rope_positions)
        self.ring = RingPositions(ring_size)
        self._ids: list[int] = []
        self._generated: list[int] = []
        self._audio_vecs: list[np.ndarray] = []
        self._prompt_length = 0
        self._offset = 0
        self._phase = "empty"
        self._pending: DecoderBatch | None = None

    @property
    def generated_ids(self) -> list[int]:
        return list(self._generated)

    @property
    def token_ids(self) -> list[int]:
        return list(self._ids)

    @property
    def audio_length(self) -> int:
        return len(self._audio_vecs)

    @property
    def phase(self) -> str:
        return self._phase

    def start(self, initial_ids: list[int] | np.ndarray, initial_audio: np.ndarray) -> None:
        ids = [int(value) for value in np.asarray(initial_ids).reshape(-1)]
        audio = np.asarray(initial_audio, dtype=np.float32)
        if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[2] != self.hidden_size:
            raise ValueError(f"initial_audio must be [1, T, {self.hidden_size}]")
        if not ids or audio.shape[1] != len(ids):
            raise ValueError("Initial token/audio lengths must be equal and non-zero")
        self.ring.reset()
        self._ids = ids
        self._generated = []
        self._audio_vecs = [audio[0, i].copy() for i in range(audio.shape[1])]
        self._prompt_length = len(ids)
        self._offset = 0
        self._phase = "prefill"
        self._pending = None

    def _make_batch(self, start: int, valid_count: int, predict: bool) -> DecoderBatch:
        if valid_count < 1 or valid_count > self.query_len:
            raise ValueError("Invalid valid prefix length")
        physical = tuple(range(start, start + self.query_len))
        if physical[-1] >= self.rope_positions:
            raise ValueError(
                f"Absolute RoPE table exhausted at position {physical[-1]} "
                f"(table size {self.rope_positions})"
            )
        valid = physical[:valid_count]
        token_ids = np.zeros((1, self.query_len), dtype=np.int32)
        token_ids[0, :valid_count] = self._ids[start:start + valid_count]
        audio = np.zeros((1, self.query_len, self.hidden_size), dtype=np.float32)
        audio[0, :valid_count] = np.stack(self._audio_vecs[start:start + valid_count], axis=0)
        plan = self.ring.plan_partial(list(physical), list(valid), self.window)
        return DecoderBatch(
            batch_start=start,
            physical_positions=physical,
            valid_positions=valid,
            token_ids=token_ids,
            audio_embeds=audio,
            plan=plan,
            logit_index=valid_count - 1 if predict else None,
        )

    def next_batch(self) -> DecoderBatch | None:
        """Return the next prefill batch, or None when audio is required."""
        if self._pending is not None:
            raise RuntimeError("Commit the pending batch before requesting another")
        if self._phase != "prefill":
            return None
        remaining = self._prompt_length - self._offset
        if remaining > self.query_len:
            batch = self._make_batch(self._offset, self.query_len, predict=False)
        else:
            start = ((self._prompt_length - 1) // self.query_len) * self.query_len
            batch = self._make_batch(start, self._prompt_length - start, predict=True)
        self._pending = batch
        return batch

    def append_audio(self, audio_embed: np.ndarray) -> DecoderBatch:
        """Append one [hidden] audio token and return the next prediction batch."""
        if self._phase != "audio" or self._pending is not None:
            raise RuntimeError("Audio is accepted only after a committed prediction")
        if len(self._ids) != self.audio_length + 1:
            raise RuntimeError("Token/audio invariant violated before append")
        value = np.asarray(audio_embed, dtype=np.float32)
        if value.size != self.hidden_size:
            raise ValueError(f"Expected one audio embedding with {self.hidden_size} values")
        self._audio_vecs.append(value.reshape(self.hidden_size).copy())
        try:
            position_count = self.audio_length
            if len(self._ids) != position_count:
                raise RuntimeError("Token/audio invariant violated after append")
            start = ((position_count - 1) // self.query_len) * self.query_len
            batch = self._make_batch(start, position_count - start, predict=True)
        except Exception:
            self._audio_vecs.pop()
            raise
        self._pending = batch
        return batch

    def commit(self, batch: DecoderBatch, predicted_token: int | None = None) -> None:
        """Commit host bookkeeping only after the ANE calls completed successfully."""
        if batch is not self._pending:
            raise RuntimeError("Batch is not the pending request")
        token = None
        if batch.predict:
            if predicted_token is None:
                raise RuntimeError("A prediction batch requires predicted_token")
            token = int(predicted_token)
        elif predicted_token is not None:
            raise RuntimeError("KV-only prefill batch does not take a token")
        self.ring.commit(batch.plan)
        if batch.predict:
            self._ids.append(token)
            self._generated.append(token)
            self._phase = "audio"
        else:
            self._offset += self.query_len
        self._pending = None


@dataclass
class StreamingDecoderConfig:
    chunk0: Path
    chunk1: Path
    lm_head: Path
    model_dir: Path | None = None
    context: int = 520
    ring_size: int = 520
    window: int = 512
    query_len: int = 8
    hidden_size: int = 3072
    kv_dim: int = 1024
    chunk_layers: tuple[int, int] = (13, 13)
    expected_total_layers: int = 26
    rope_positions: int = 8192


class AneStreamingDecoder:
    """Core AI execution for `StreamingDecoderHost` (one owner, sequential calls)."""

    def __init__(self, config: StreamingDecoderConfig) -> None:
        self.cfg = config
        if config.context != config.ring_size:
            raise ValueError("context must equal ring_size so in_step addresses the graph cache")
        if len(config.chunk_layers) != 2 or sum(config.chunk_layers) != config.expected_total_layers:
            raise ValueError(
                f"chunk_layers must contain two positive chunks summing to {config.expected_total_layers}"
            )
        if any(layers <= 0 for layers in config.chunk_layers):
            raise ValueError("chunk_layers must be positive")
        self.host = StreamingDecoderHost(
            ring_size=config.ring_size,
            window=config.window,
            query_len=config.query_len,
            hidden_size=config.hidden_size,
            rope_positions=config.rope_positions,
        )
        self.loaded = False
        self.load_seconds = 0.0
        self.allowed_compute_units: list[str] = []
        self.capture_logits = False
        self.last_logits: np.ndarray | None = None
        self.last_hidden: np.ndarray | None = None

    async def load(self) -> None:
        if self.loaded:
            return
        from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

        self._NDArray = NDArray
        options = SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine()
        )
        self.allowed_compute_units = [str(value) for value in options.allowed_compute_unit_kinds]
        started = time.perf_counter()
        self.chunk0_ai = await AIModel.load(self.cfg.chunk0, specialization_options=options)
        self.chunk1_ai = await AIModel.load(self.cfg.chunk1, specialization_options=options)
        self.lm_ai = await AIModel.load(self.cfg.lm_head, specialization_options=options)
        name = f"extend_{self.cfg.context}_{self.cfg.query_len}"

        def required(ai, path: Path, function_name: str):
            if function_name not in ai.function_names:
                raise RuntimeError(
                    f"{function_name} missing from {path}; available={sorted(ai.function_names)}. "
                    f"Re-export with context={self.cfg.context}, query/gather={self.cfg.query_len}, "
                    f"min-cache-len={self.cfg.context}, and --split-lm-head."
                )
            return ai.load_function(function_name)

        self.chunk0_fn = required(self.chunk0_ai, self.cfg.chunk0, name)
        self.chunk1_fn = required(self.chunk1_ai, self.cfg.chunk1, name)
        gather_name = f"gather_embeddings_{self.cfg.query_len}"
        self.gather_fn = None
        self.table = None
        self._cpu_embed_table: np.ndarray | None = None
        if gather_name in self.chunk0_ai.function_names and "load_embeddings" in self.chunk0_ai.function_names:
            self.gather_fn = self.chunk0_ai.load_function(gather_name)
            load_embeddings = self.chunk0_ai.load_function("load_embeddings")
            self.table = (
                await invoke_coreai_function(
                    load_embeddings, inputs={}, state={}, ndarray_cls=self._NDArray
                )
            )["embedding_table"]
        else:
            self._cpu_embed_table = self._load_cpu_embed_table()
            for fn in (self.chunk0_fn, self.chunk1_fn):
                if "embedding_table" in fn.desc.input_names:
                    self.table = self._NDArray.from_descriptor(
                        fn.desc.input_descriptor("embedding_table")
                    )
                    break
        self.lm_fn = required(self.lm_ai, self.cfg.lm_head, "lm_head")
        for fn, path, layers in (
            (self.chunk0_fn, self.cfg.chunk0, self.cfg.chunk_layers[0]),
            (self.chunk1_fn, self.cfg.chunk1, self.cfg.chunk_layers[1]),
        ):
            desc = fn.desc
            if "out_hidden" not in desc.output_names:
                raise RuntimeError(f"{path} does not return out_hidden; export with --split-lm-head")
            input_shape = tuple(desc.input_descriptor("transformer_input").shape)
            expected_input = (1, self.cfg.query_len, 1, self.cfg.hidden_size)
            if input_shape != expected_input:
                raise RuntimeError(f"{path} transformer_input {input_shape} != {expected_input}")
            for state_name in ("key_cache", "value_cache"):
                if state_name not in desc.state_names:
                    raise RuntimeError(f"{path} is missing mutable state {state_name}")
                state_shape = tuple(desc.state_descriptor(state_name).shape)
                expected_state = (layers, 1, self.cfg.kv_dim, 1, self.cfg.context)
                if state_shape != expected_state:
                    raise RuntimeError(
                        f"{path} {state_name} {state_shape} != {expected_state}; "
                        "check chunk layer offset/count and context"
                    )
        self.lm_input_shape = tuple(self.lm_fn.desc.input_descriptor("hidden").shape)
        if (
            len(self.lm_input_shape) != 4
            or self.lm_input_shape[0] != 1
            or self.lm_input_shape[2] != 1
            or self.lm_input_shape[3] != self.cfg.hidden_size
            or self.lm_input_shape[1] not in (1, self.cfg.query_len)
        ):
            raise RuntimeError(
                f"Unsupported lm_head hidden shape {self.lm_input_shape}; expected "
                f"(1, 1, 1, {self.cfg.hidden_size}) or "
                f"(1, {self.cfg.query_len}, 1, {self.cfg.hidden_size})"
            )
        self.lm_query_len = self.lm_input_shape[1]
        self.load_seconds = time.perf_counter() - started
        self.loaded = True

    def _load_cpu_embed_table(self) -> np.ndarray:
        """Load exact FP16 token embeddings on CPU when chunk0 omits ANE embeddings."""
        candidates: list[Path] = [
            self.cfg.chunk0.parent / "embed_tokens.fp16.npy",
            self.cfg.chunk0.parent.parent / "embed_tokens.fp16.npy",
            self.cfg.chunk0.parent.parent.parent / "embed_tokens.fp16.npy",
        ]
        if self.cfg.model_dir is not None:
            candidates.append(self.cfg.model_dir / "streaming" / "embed_tokens.fp16.npy")
            candidates.append(self.cfg.model_dir / "embed_tokens.fp16.npy")
        for npy_path in candidates:
            if npy_path.exists():
                arr = np.load(str(npy_path), mmap_mode="r")
                if arr.ndim == 2 and arr.shape[1] == self.cfg.hidden_size:
                    return arr
        if self.cfg.model_dir is not None:
            safetensors_path = self.cfg.model_dir / "model.safetensors"
            if safetensors_path.exists():
                import torch
                from safetensors import safe_open

                with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
                    weight = handle.get_tensor("language_model.model.embed_tokens.weight")
                return weight.to(torch.float16).contiguous().numpy()
        raise RuntimeError(
            f"{self.cfg.chunk0} omits load_embeddings/gather_embeddings_{self.cfg.query_len}; "
            "provide model_dir containing model.safetensors or embed_tokens.fp16.npy"
        )

    def reset(self, initial_ids: list[int] | np.ndarray, initial_audio: np.ndarray) -> None:
        if not self.loaded:
            raise RuntimeError("load() must complete before reset()")
        self.host.start(initial_ids, initial_audio)
        self._states = []
        for fn in (self.chunk0_fn, self.chunk1_fn):
            self._states.append({
                name: self._NDArray.from_descriptor(fn.desc.state_descriptor(name))
                for name in fn.desc.state_names
            })

    async def _execute(self, batch: DecoderBatch) -> tuple[int | None, dict]:
        started = time.perf_counter()
        gather_started = time.perf_counter()
        if self._cpu_embed_table is not None:
            hidden = self._cpu_embed_table[batch.token_ids].astype(np.float32)[:, :, None, :]
        else:
            gathered = await invoke_coreai_function(
                self.gather_fn,
                inputs={
                    "in_new_token_ids": self._NDArray(batch.token_ids),
                    "embedding_table": self.table,
                },
                state={},
                ndarray_cls=self._NDArray,
            )
            hidden = gathered["gathered_embeddings"].numpy().astype(np.float32)
            if hidden.ndim == 3:
                hidden = hidden[:, :, None, :]
        expected_hidden = (1, self.cfg.query_len, 1, self.cfg.hidden_size)
        if hidden.shape != expected_hidden:
            raise RuntimeError(f"Gathered shape {hidden.shape} != {expected_hidden}")
        audio = batch.audio_embeds[:, :, None, :]
        hidden_nd = self._NDArray(np.ascontiguousarray(hidden + audio, dtype=np.float16))
        timing = {"gather_ms": (time.perf_counter() - gather_started) * 1000.0}

        position_ids = np.asarray([batch.physical_positions], dtype=np.uint16)
        for label, fn, state in (
            ("chunk0_ms", self.chunk0_fn, self._states[0]),
            ("chunk1_ms", self.chunk1_fn, self._states[1]),
        ):
            call_started = time.perf_counter()
            inputs = {
                "transformer_input": hidden_nd,
                "position_ids": self._NDArray(position_ids),
                "in_step": self._NDArray(batch.plan.in_step),
                "causal_mask": self._NDArray(batch.plan.causal_mask),
            }
            if "embedding_table" in fn.desc.input_names:
                inputs["embedding_table"] = self.table
            out = await invoke_coreai_function(
                fn, inputs=inputs, state=state, ndarray_cls=self._NDArray
            )
            hidden_nd = out["out_hidden"]
            timing[label] = (time.perf_counter() - call_started) * 1000.0

        token = None
        if batch.predict:
            lm_started = time.perf_counter()
            hidden_np = hidden_nd.numpy()
            row = np.ascontiguousarray(
                hidden_np[0:1, batch.logit_index:batch.logit_index + 1], dtype=np.float16
            )
            if self.lm_query_len == 1:
                lm_input = row.reshape(self.lm_input_shape)
                logits_row = 0
            else:
                lm_input = np.ascontiguousarray(hidden_np, dtype=np.float16)
                logits_row = batch.logit_index
            logits_out = await invoke_coreai_function(
                self.lm_fn,
                inputs={"hidden": self._NDArray(lm_input)},
                state={},
                ndarray_cls=self._NDArray,
            )
            logits_np = logits_out["logits"].numpy()
            if self.lm_query_len == 1:
                logits = logits_np.reshape(-1).astype(np.float32)
            else:
                logits = logits_np[0, logits_row, 0, :].reshape(-1).astype(np.float32)
            if not np.isfinite(logits).all():
                raise RuntimeError("Non-finite lm_head logits")
            self.last_logits = logits if self.capture_logits else None
            self.last_hidden = row if self.capture_logits else None
            token = int(logits.argmax())
            timing["lm_head_ms"] = (time.perf_counter() - lm_started) * 1000.0
        timing["total_ms"] = (time.perf_counter() - started) * 1000.0
        return token, timing

    async def _run_and_commit(self, batch: DecoderBatch) -> tuple[int | None, dict]:
        token, timing = await self._execute(batch)
        self.host.commit(batch, token)
        return token, timing

    async def prefill(self, initial_ids: list[int] | np.ndarray,
                      initial_audio: np.ndarray) -> dict:
        self.reset(initial_ids, initial_audio)
        batches = []
        while True:
            batch = self.host.next_batch()
            if batch is None:
                break
            token, timing = await self._run_and_commit(batch)
            batches.append(timing)
            if batch.predict:
                return {"token": token, "generated_ids": self.host.generated_ids,
                        "batches": batches}
        raise RuntimeError("Prefill ended without a prediction")

    async def step(self, audio_embed: np.ndarray) -> dict:
        batch = self.host.append_audio(audio_embed)
        token, timing = await self._run_and_commit(batch)
        return {"token": token, "generated_ids": self.host.generated_ids,
                "batches": [timing]}
