"""Reusable Core AI runtime for the stateful Voxtral streaming encoder."""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import time

import numpy as np

from runtime.coreai_call import invoke_coreai_function
from runtime.streaming_ring import RingPositions


@dataclass
class StreamingEncoderConfig:
    asset: Path
    model_dir: Path
    layers: int = 32
    prefill_mel: int = 312
    step_mel: int = 8
    ring_size: int = 756
    window: int = 750
    hidden_size: int = 3072


class AneStreamingEncoder:
    """One owner of encode_prefill/encode_step and their mutable KV state."""

    def __init__(self, config: StreamingEncoderConfig) -> None:
        if config.prefill_mel <= 0 or config.prefill_mel % 8:
            raise ValueError("prefill_mel must be a positive multiple of 8")
        if config.step_mel != 8:
            raise ValueError("The research streaming contract uses 8-mel steps")
        self.cfg = config
        self.ring = RingPositions(config.ring_size)
        self.loaded = False
        self.load_seconds = 0.0
        self.allowed_compute_units: list[str] = []
        self._position = 0
        self._initialized = False
        self.tokens_emitted = 0

    async def load(self) -> None:
        if self.loaded:
            return
        from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

        self._NDArray = NDArray
        self._torch = importlib.import_module("torch")
        self._rope_ops = importlib.import_module("coreai_models.primitives.ios.rope")
        encoder_export = importlib.import_module("export.export_voxtral_encoder")
        self._audio_cfg, _ = encoder_export.build_encoder_config(self.cfg.model_dir)
        self._inv_freq = self._rope_ops.rope_inv_freq(
            self._audio_cfg["head_dim"],
            self._audio_cfg["rope_parameters"]["rope_theta"],
        )
        options = SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine()
        )
        self.allowed_compute_units = [str(value) for value in options.allowed_compute_unit_kinds]
        started = time.perf_counter()
        self.ai = await AIModel.load(self.cfg.asset, specialization_options=options)
        for function_name in ("encode_prefill", "encode_step"):
            if function_name not in self.ai.function_names:
                raise RuntimeError(
                    f"{function_name} missing from {self.cfg.asset}; "
                    f"available={sorted(self.ai.function_names)}"
                )
        self.prefill_fn = self.ai.load_function("encode_prefill")
        self.step_fn = self.ai.load_function("encode_step")
        if tuple(self.prefill_fn.desc.state_names) != tuple(self.step_fn.desc.state_names):
            raise RuntimeError("Prefill/step state names differ")
        if set(self.prefill_fn.desc.state_names) != {"key_cache", "value_cache"}:
            raise RuntimeError(f"Unexpected encoder states: {self.prefill_fn.desc.state_names}")
        kv_dim = self._audio_cfg["num_key_value_heads"] * self._audio_cfg["head_dim"]
        encoder_hidden = self._audio_cfg["hidden_size"]
        for name in self.prefill_fn.desc.state_names:
            left = self.prefill_fn.desc.state_descriptor(name)
            right = self.step_fn.desc.state_descriptor(name)
            if tuple(left.shape) != tuple(right.shape) or str(left.dtype) != str(right.dtype):
                raise RuntimeError(f"Prefill/step state descriptor mismatch: {name}")
            expected_state = (self.cfg.layers, 1, kv_dim, 1, self.cfg.ring_size)
            if tuple(left.shape) != expected_state:
                raise RuntimeError(
                    f"{name} shape {tuple(left.shape)} != {expected_state}; "
                    "check layers and ring size"
                )
        for fn, t_mel in ((self.prefill_fn, self.cfg.prefill_mel), (self.step_fn, self.cfg.step_mel)):
            desc = fn.desc
            frames = t_mel // 2
            expected_inputs = {
                "input_features": (1, 128, t_mel),
                "conv1_tail": (1, 128, 2),
                "conv2_tail": (1, encoder_hidden, 1, 1),
                "rope_cos": (1, frames, self._audio_cfg["head_dim"]),
                "rope_sin": (1, frames, self._audio_cfg["head_dim"]),
                "causal_mask": (1, self.cfg.ring_size, 1, frames),
                "in_step": (1,),
            }
            for input_name, expected in expected_inputs.items():
                actual = tuple(desc.input_descriptor(input_name).shape)
                if actual != expected:
                    raise RuntimeError(f"{input_name} shape {actual} != {expected}")
            embeds_shape = tuple(desc.output_descriptor("audio_embeds").shape)
            expected_embeds = (1, t_mel // 8, self.cfg.hidden_size)
            if embeds_shape != expected_embeds:
                raise RuntimeError(f"audio_embeds shape {embeds_shape} != {expected_embeds}")
        self.load_seconds = time.perf_counter() - started
        self.loaded = True

    def reset(self) -> None:
        if not self.loaded:
            raise RuntimeError("load() must complete before reset()")
        self.ring.reset()
        self._state = {
            name: self._NDArray.from_descriptor(self.prefill_fn.desc.state_descriptor(name))
            for name in self.prefill_fn.desc.state_names
        }
        self._position = 0
        self._initialized = False
        self.tokens_emitted = 0
        encoder_hidden = int(getattr(self, "_audio_cfg", {}).get("hidden_size", 1280))
        self._conv1_tail = np.zeros((1, 128, 2), dtype=np.float16)
        self._conv2_tail = np.zeros((1, encoder_hidden, 1, 1), dtype=np.float16)

    def _rope(self, start: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        positions = self._torch.arange(start, start + count, dtype=self._torch.int32)
        cos, sin = self._rope_ops.rope_cos_sin(
            positions, self._inv_freq, self._torch.float16, full=True
        )
        return cos.unsqueeze(0).numpy(), sin.unsqueeze(0).numpy()

    async def _execute(self, fn, inputs: dict[str, np.ndarray]) -> tuple[dict, float]:
        started = time.perf_counter()
        out = await invoke_coreai_function(
            fn,
            inputs={key: self._NDArray(np.ascontiguousarray(value)) for key, value in inputs.items()},
            state=self._state,
            ndarray_cls=self._NDArray,
        )
        return out, (time.perf_counter() - started) * 1000.0

    async def prefill(self, initial_mel: np.ndarray) -> dict:
        mel = np.asarray(initial_mel, dtype=np.float16)
        expected = (1, 128, self.cfg.prefill_mel)
        if mel.shape != expected:
            raise ValueError(f"initial_mel must have shape {expected}")
        self.reset()
        wall_started = time.perf_counter()
        frames = self.cfg.prefill_mel // 2
        plan = self.ring.plan(list(range(frames)), self.cfg.window)
        rope_cos, rope_sin = self._rope(0, frames)
        inputs = {
            "input_features": mel,
            "conv1_tail": self._conv1_tail,
            "conv2_tail": self._conv2_tail,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "causal_mask": plan.causal_mask,
            "in_step": plan.in_step,
        }
        out, call_ms = await self._execute(self.prefill_fn, inputs)
        self.ring.commit(plan)
        self._position = frames
        self._initialized = True
        self.tokens_emitted = self.cfg.prefill_mel // 8
        self._conv1_tail = mel[:, :, -2:].copy()
        self._conv2_tail = out["conv2_tail_out"].numpy().copy()
        embeds = out["audio_embeds"].numpy().astype(np.float32)
        return {
            "audio_embeds": embeds,
            "call_ms": call_ms,
            "wall_ms": (time.perf_counter() - wall_started) * 1000.0,
            "tokens": self.tokens_emitted,
        }

    async def step(self, step_mel: np.ndarray) -> dict:
        if not self._initialized:
            raise RuntimeError("prefill() must complete before step()")
        mel = np.asarray(step_mel, dtype=np.float16)
        if mel.shape != (1, 128, self.cfg.step_mel):
            raise ValueError(f"step_mel must have shape (1, 128, {self.cfg.step_mel})")
        wall_started = time.perf_counter()
        position = self._position
        positions = list(range(position, position + 4))
        plan = self.ring.plan(positions, self.cfg.window)
        rope_cos, rope_sin = self._rope(position, 4)
        inputs = {
            "input_features": mel,
            "conv1_tail": self._conv1_tail,
            "conv2_tail": self._conv2_tail,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "causal_mask": plan.causal_mask,
            "in_step": plan.in_step,
        }
        out, call_ms = await self._execute(self.step_fn, inputs)
        self.ring.commit(plan)
        self._position += 4
        self.tokens_emitted += 1
        self._conv1_tail = mel[:, :, -2:].copy()
        self._conv2_tail = out["conv2_tail_out"].numpy().copy()
        embeds = out["audio_embeds"].numpy().astype(np.float32)
        return {
            "audio_embeds": embeds,
            "call_ms": call_ms,
            "wall_ms": (time.perf_counter() - wall_started) * 1000.0,
            "tokens": self.tokens_emitted,
            "position": position,
        }
