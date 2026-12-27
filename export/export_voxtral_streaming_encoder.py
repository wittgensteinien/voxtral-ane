#!/usr/bin/env python3
"""Research export for genuine incremental Voxtral audio encoding on ANE.

Unified prefill/step contract:
  input_features [1,128,T] (T=56 or 312 prefill, T=8 step)
  conv1_tail     [1,128,2] (zeros at prefill, previous mel tail afterwards)
  conv2_tail     [1,1280,1,1] (zeros at prefill, previous post-GELU conv1 frame)
  rope_cos/sin   [1,T/2,64] (absolute positions, computed by host)
  causal_mask    [1,756,1,T/2] (host slot-order sliding mask)
  in_step        [1] int32 (absolute write position modulo 756)
  key/value_cache [L,1,2048,1,756] mutable state

Outputs: audio_embeds [1,T/8,3072], conv2_tail_out [1,1280,1,1].
T is always even and T/2 is divisible by 4, preserving conv stride and projector phase.
This file is additive: release encoder source and assets are not modified.
"""
from __future__ import annotations
import argparse
import asyncio
import gc
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MistralConfig

from coreai_torch import TorchConverter
from coreai.authoring.types import AllocationType, HardwareConstraints
from coreai_models.export.mlir_ops import (
    place_state_reads_first,
    register_custom_torch_lowering,
    remove_functionalization,
)
from coreai_models.primitives.ios.cache import KVCacheHandler
from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm
from coreai_models.primitives.ios.rope import rope_cos_sin, rope_inv_freq

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from export.export_voxtral_encoder import (  # noqa: E402
    EncAttention,
    EncMLP,
    build_encoder_config,
    load_encoder_weights,
    remap_encoder_state_dict,
)
from tools.paths import DEFAULT_MODEL_DIR  # noqa: E402

RING_SIZE = 756
KV_DIM = 2048
INPUT_NAMES = [
    "input_features", "conv1_tail", "conv2_tail", "rope_cos", "rope_sin",
    "causal_mask", "in_step",
]
STATE_NAMES = ["key_cache", "value_cache"]
OUTPUT_NAMES = ["audio_embeds", "conv2_tail_out"]


class StreamingEncLayer(nn.Module):
    """Existing encoder block with the decoder-proven mutable KV call path."""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = EncAttention(config, layer_idx)
        self.self_attn_layer_norm = MaxAbsRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, floor="add"
        )
        self.final_layer_norm = MaxAbsRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, floor="add"
        )
        self.mlp = EncMLP(config.hidden_size, config.intermediate_size)

    def forward(self, x, rope_cos, rope_sin, causal_mask, in_step, cache):
        h = x + self.self_attn(
            self.self_attn_layer_norm(x), rope_cos, rope_sin,
            in_step, causal_mask, cache,
        )
        return h + self.mlp(self.final_layer_norm(h))


class StreamingVoxtralEncoder(nn.Module):
    def __init__(self, audio_config: dict, text_hidden: int, layers: int) -> None:
        super().__init__()
        self.audio_config = dict(audio_config)
        self.num_layers = layers
        hidden = audio_config["hidden_size"]
        head_dim = audio_config["head_dim"]
        config = MistralConfig(
            hidden_size=hidden,
            intermediate_size=audio_config["intermediate_size"],
            num_hidden_layers=layers,
            num_attention_heads=audio_config["num_attention_heads"],
            num_key_value_heads=audio_config["num_key_value_heads"],
            head_dim=head_dim,
            rms_norm_eps=audio_config["rms_norm_eps"],
            max_position_embeddings=RING_SIZE,
        )
        self.conv1 = nn.Conv2d(audio_config["num_mel_bins"], hidden, kernel_size=(1, 3), bias=True)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=(1, 3), stride=(1, 2), bias=True)
        self.layers = nn.ModuleList([StreamingEncLayer(config, index) for index in range(layers)])
        self.norm = MaxAbsRMSNorm(hidden, eps=audio_config["rms_norm_eps"], floor="add")
        self.downsample = audio_config["downsample_factor"]
        self.linear_1 = nn.Conv2d(hidden * self.downsample, text_hidden, kernel_size=1, bias=False)
        self.linear_2 = nn.Conv2d(text_hidden, text_hidden, kernel_size=1, bias=False)
        # KVCacheHandler's dim-2 slice end must equal n_kv_heads * head_dim (2048),
        # not the encoder hidden size (1280).
        self.kv_cache = KVCacheHandler(layers, KV_DIM)

    def forward(
        self,
        input_features,
        conv1_tail,
        conv2_tail,
        rope_cos,
        rope_sin,
        causal_mask,
        in_step,
        key_cache,
        value_cache,
    ):
        self.kv_cache.register_kv_cache(key_cache, value_cache)
        # conv1_tail includes the two left-context frames; zeros reproduce prefill pad=2.
        x = torch.cat((conv1_tail, input_features), dim=-1).unsqueeze(2)
        x = F.gelu(self.conv1(x))  # exact HF GELU, validated on ANE in research export
        conv2_tail_out = x[..., -1:].contiguous()
        # conv2_tail includes the one left-context frame; zeros reproduce prefill pad=1.
        x = torch.cat((conv2_tail, x), dim=-1)
        x = F.gelu(self.conv2(x))
        x = x.transpose(-3, -1)
        for layer in self.layers:
            x = layer(x, rope_cos, rope_sin, causal_mask, in_step, self.kv_cache)
        x = self.norm(x)
        x = x.squeeze(2)
        batch, frames, hidden = x.shape
        if frames % self.downsample:
            raise RuntimeError(f"Encoder frames {frames} not divisible by {self.downsample}")
        x = x.reshape(batch, frames // self.downsample, hidden * self.downsample)
        x = x.transpose(1, 2).unsqueeze(2)
        x = F.gelu(self.linear_1(x))
        x = self.linear_2(x)
        audio_embeds = x.transpose(-3, -1).squeeze(2)
        return audio_embeds, conv2_tail_out


def load_streaming_weights(model_dir: Path, layers: int, layer_offset: int = 0) -> dict:
    source = remap_encoder_state_dict(load_encoder_weights(model_dir / "model.safetensors", torch.float16))
    selected = {}
    for key, value in source.items():
        match = re.match(r"layers\.(\d+)\.", key)
        if match:
            global_index = int(match.group(1))
            if global_index < layer_offset or global_index >= layer_offset + layers:
                continue
            local_index = global_index - layer_offset
            key = f"layers.{local_index}." + key.split(".", 2)[2]
        selected[key] = value
    return selected


def reference_inputs(audio_config: dict, layers: int, t_mel: int) -> dict:
    frames = t_mel // 2
    positions = torch.arange(frames, dtype=torch.int32)
    inv_freq = rope_inv_freq(audio_config["head_dim"], audio_config["rope_parameters"]["rope_theta"])
    rope_cos, rope_sin = rope_cos_sin(positions, inv_freq, torch.float16, full=True)
    cache = torch.zeros(layers, 1, KV_DIM, 1, RING_SIZE, dtype=torch.float16)
    return {
        "input_features": torch.zeros(1, audio_config["num_mel_bins"], t_mel, dtype=torch.float16),
        "conv1_tail": torch.zeros(1, audio_config["num_mel_bins"], 2, dtype=torch.float16),
        "conv2_tail": torch.zeros(1, audio_config["hidden_size"], 1, 1, dtype=torch.float16),
        "rope_cos": rope_cos.unsqueeze(0),
        "rope_sin": rope_sin.unsqueeze(0),
        "causal_mask": torch.zeros(1, RING_SIZE, 1, frames, dtype=torch.float16),
        "in_step": torch.zeros(1, dtype=torch.int32),
        "key_cache": cache,
        "value_cache": cache.clone(),
    }


def decomposition_table():
    table = torch.export.default_decompositions()
    table.pop(torch.ops.aten.silu.default)
    table.pop(torch.ops.aten.silu.out)
    return table


def trace_rung(model, inputs):
    exported = torch.export.export(model, args=(), kwargs=inputs)
    exported = exported.run_decompositions(decomposition_table())
    remove_functionalization(exported)
    return exported


def export_program(model, audio_config: dict, layers: int, out: Path, prefill_mel: int) -> None:
    if prefill_mel <= 0 or prefill_mel % 8:
        raise ValueError("prefill_mel must be a positive multiple of 8")
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    register_custom_torch_lowering(converter)
    entrypoints = (("encode_prefill", prefill_mel), ("encode_step", 8))
    for entrypoint, t_mel in entrypoints:
        print(f"tracing {entrypoint} t_mel={t_mel} frames={t_mel // 2}", flush=True)
        exported = trace_rung(model, reference_inputs(audio_config, layers, t_mel))
        converter.add_exported_program(
            exported_program=exported,
            input_names=INPUT_NAMES,
            state_names=STATE_NAMES,
            output_names=OUTPUT_NAMES,
            entrypoint_name=entrypoint,
        )
    program = converter.to_coreai()
    cache_constraint = HardwareConstraints(
        AllocationType.IOSurface,
        interleave=[1, 1, 8, 1, 1],
        alignments=[1, 1, 1, 1, 8 * RING_SIZE, 1],
    )
    constraints = {
        name: cache_constraint
        for name in ("key_cache", "value_cache", "new_k_cache", "new_v_cache")
    }
    for entrypoint, _ in entrypoints:
        program.set_hardware_constraints(entrypoint, constraints)
        place_state_reads_first(program, entrypoint)
    out.mkdir(parents=True, exist_ok=True)
    asset = out / "encoder.aimodel"
    program.save_asset(asset)
    print(f"saved: {asset}", flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--prefill-mel", type=int, default=312,
                        help="frames mel du prefill initial ; 312 pour left-pad + premier chunk HF")
    parser.add_argument("--layer-offset", type=int, default=0)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--palettize", choices=("4bit_weight_palettized_group32", "4bit_weight_palettized_group8"))
    parser.add_argument("--palettize-workers", type=int, default=4)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float16)
    audio_config, text_hidden = build_encoder_config(args.model_dir)
    model_config = json.loads((args.model_dir / "config.json").read_text())
    audio_config["downsample_factor"] = model_config.get("downsample_factor", 4)
    model = StreamingVoxtralEncoder(audio_config, text_hidden, args.layers)
    state = load_streaming_weights(args.model_dir, args.layers, args.layer_offset)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"missing={missing} unexpected={unexpected}", flush=True)
    if missing or unexpected:
        raise RuntimeError("Streaming encoder weight coverage mismatch")
    del state
    gc.collect()
    model = model.to(torch.float16).eval()

    if args.palettize:
        from coreai_opt.common import ExportBackend
        from coreai_opt.palettization import KMeansPalettizer
        from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
        from coreai_models.export.presets import get_preset
        example_inputs = reference_inputs(audio_config, args.layers, 8)
        example = tuple(example_inputs[name] for name in (*INPUT_NAMES, *STATE_NAMES))
        preset = get_preset(args.palettize)["torch_palettization_config"]
        config = KMeansPalettizerConfig.from_dict({"kmeans_palettization_config": preset})
        palettizer = KMeansPalettizer(model, config)
        prepared = palettizer.prepare(example_inputs=example, num_workers=args.palettize_workers)
        model = palettizer.finalize(prepared, backend=ExportBackend.CoreAI).eval()
        del palettizer, prepared, example, example_inputs
        gc.collect()

    export_program(model, audio_config, args.layers, args.out, args.prefill_mel)


if __name__ == "__main__":
    asyncio.run(main())
