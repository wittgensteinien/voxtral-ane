#!/usr/bin/env python3
"""Export the Voxtral Mini 4B Realtime text decoder to a static-shape Core AI asset (ANE path).

Adaptation of Apple's iOS Mistral recipe (apple/coreai-models) to the
VoxtralRealtimeText decoder: same primitives (1x1 Conv2d projections, per-head
SDPA, NeoX RoPE, KVCacheHandler, static-shape ladder), plus per-layer constant
precomputed ada_rms_norm conditioning (t_cond fixed at num_delay_tokens=6, the
model default; constant multiplication remains ANE-friendly with no GELU op in
the graph).

Usage (from the project root, with the export venv's python):
    python export/export_voxtral_decoder.py \
        --layers 2 --context 256 --out <output-dir>

Default paths (model, exports) come from tools/paths.py and can be overridden
via environment variables (VOXTRAL_WORK_DIR, VOXTRAL_EXPORTS_DIR).
"""
import argparse
import asyncio
import gc
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

# Project root on sys.path for qualified imports (tools.paths, ...),
# whether this script is run directly or via a wrapper.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import MistralConfig

from coreai_models._constants import GATHER_EMBEDDINGS_FUNCTION_NAME, TOKEN_IDS_INPUT_NAME
from coreai_models._hf import resolve_rope_theta
from coreai_models.models.base import BaseForCausalLMForiOS
from coreai_models.models.ios.mistral import (
    Attention as IOSAttention,
    MistralExtend,
    MistralForCausalLMForiOS,
    MistralModel,
)
from coreai_models.primitives.ios.cache import KVCacheHandler
from coreai_models.primitives.ios.mlp import MLP
from coreai_models.primitives.ios.rms_norm import RMSNorm
from coreai_models.primitives.ios.rope import RoPECache
from coreai_models.export.ios import export_ios_model

from tools.paths import DEFAULT_MODEL_DIR

NUM_DELAY_TOKENS = 6  # model config.default_num_delay_tokens
MODEL_DIR = DEFAULT_MODEL_DIR  # canonical default (tools/paths.py), overridable via --model-dir

# Chunking globals (set in main() before building the model):
# export layers [LAYER_OFFSET, LAYER_OFFSET + --layers) to chain
# multiple graphs of <=8 layers (beyond that, ANE inference aborts).
LAYER_OFFSET = 0
APPLY_FINAL_NORM = True


def compute_t_cond(num_delay_tokens: int, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """VoxtralRealtimeTimeEmbedding (sinusoidal, theta=10000) applied to num_delay_tokens."""
    inv_freq = torch.exp(-math.log(10000.0) * torch.arange(dim // 2).float() / (dim // 2))
    inv_freq = inv_freq.to(dtype)
    t = torch.full((1,), num_delay_tokens, dtype=dtype)
    emb = t * inv_freq
    return torch.cat((emb.cos(), emb.sin()), dim=-1).squeeze(0)  # (dim,)


class VoxtralBlock(nn.Module):
    """Voxtral decoder block = iOS Mistral block + constant ada_rms_norm conditioning."""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = IOSAttention(config, layer_idx=layer_idx)
        self.mlp = MLP(dim=config.hidden_size, hidden_dim=config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.register_buffer("ada_scale", torch.ones(1, 1, 1, config.hidden_size))

    def forward(self, x, rope_cos, rope_sin, in_step, causal_mask, cache=None):
        r = self.self_attn(
            self.input_layernorm(x), rope_cos, rope_sin, in_step, causal_mask, cache
        )
        h = x + r
        # HF VoxtralRealtimeTextDecoderLayer: the re-injected residual is the
        # UNNORMALIZED hidden state (h); only the MLP input is normalized + conditioned by ada_scale.
        r = self.mlp(self.post_attention_layernorm(h) * self.ada_scale)
        return h + r


class VoxtralModel(MistralModel):
    def __init__(self, config) -> None:
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(
            [VoxtralBlock(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, token_embeddings, rope_cos, rope_sin, in_step, causal_mask, cache=None):
        for layer in self.layers:
            token_embeddings = layer(
                token_embeddings, rope_cos, rope_sin, in_step, causal_mask, cache
            )
        # Final norm is applied only by the LAST chunk in the chain.
        return self.norm(token_embeddings) if APPLY_FINAL_NORM else token_embeddings


class VoxtralExtend(MistralExtend):
    def __init__(self, config) -> None:
        nn.Module.__init__(self)
        self.model = VoxtralModel(config)
        self.emb_zero_point = nn.Parameter(torch.zeros([], dtype=torch.int8), requires_grad=False)
        self.emb_scale = nn.Parameter(torch.ones([], dtype=torch.float16), requires_grad=False)
        self.prefill_mode = False
        self.lm_head = None  # tied embeddings (tie_word_embeddings=True)
        self.kv_cache = KVCacheHandler(config.num_hidden_layers, config.hidden_size)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.rope = RoPECache(head_dim, config.max_position_embeddings, resolve_rope_theta(config))


class VoxtralExtendNoHead(VoxtralExtend):
    """VoxtralExtend without lm_head: returns normalized hidden states [1, q, 1, hidden]
    instead of logits. The lm_head (dequant of the full int8 table = 805 MB fp16
    intermediate for a 131072 vocab) crashes ANE inference when fused into the
    26-layer extend graph (ANE error 47/0x15) — it is exported separately
    (export/export_voxtral_lmhead.py). The remaining graph matches prompt_opt
    (proven executable on ANE at 26 layers)."""

    def forward(
        self,
        transformer_input,
        position_ids,
        in_step,
        causal_mask,
        key_cache,
        value_cache,
        embedding_table=None,
    ):
        self.kv_cache.register_kv_cache(key_cache, value_cache)
        rope_cos, rope_sin = self.rope.gather_cos_sin(position_ids)
        out = self.model(
            transformer_input, rope_cos, rope_sin, in_step, causal_mask, self.kv_cache
        )
        if self.prefill_mode:
            return self.kv_cache.k_cache[0, 0, 0, 0, 0] + self.kv_cache.v_cache[0, 0, 0, 0, 0]
        return out


class VoxtralTextForCausalLMForiOS(MistralForCausalLMForiOS):
    """Voxtral text decoder exported via Apple's iOS Mistral recipe."""

    # Overridable static-shape ladder (Apple defaults below):
    # on-device ANE compilation costs ~1 graph per rung, so the ladder can be
    # shrunk to iterate faster (e.g. --query-lens 8 --min-cache-len <ctx>).
    # Note: shrinking the GATHER list breaks transformer compilation (empirical
    # observation, unknown cause) — hence a separate GATHER_QUERY_LENS attribute.
    IOS_STATIC_QUERY_LENS = (8, 16, 64)
    IOS_STATIC_MIN_CACHE_LEN = 256
    GATHER_QUERY_LENS: tuple[int, ...] | None = None  # None = same list as IOS_STATIC_QUERY_LENS
    SPLIT_LM_HEAD = False  # True: extend returns hidden states (lm_head exported separately)

    @classmethod
    def export_static_shape_configs(cls, config, max_context_length: int) -> dict:
        configs = super().export_static_shape_configs(config, max_context_length)
        if cls.GATHER_QUERY_LENS is not None:
            configs[GATHER_EMBEDDINGS_FUNCTION_NAME] = {
                f'"{q}"': {TOKEN_IDS_INPUT_NAME: (1, q)} for q in cls.GATHER_QUERY_LENS
            }
        return configs

    @classmethod
    def export_output_names(cls) -> dict[str, tuple[str, ...]]:
        names = super().export_output_names()
        if cls.SPLIT_LM_HEAD:
            from coreai_models._constants import EXTEND_FUNCTION_NAME

            names[EXTEND_FUNCTION_NAME] = ("out_hidden",)
        return names

    def _init_model(self, config) -> None:
        self.extend = (
            VoxtralExtendNoHead(config) if self.SPLIT_LM_HEAD else VoxtralExtend(config)
        )

    def _mutate_state_dict(self, state_dict: dict) -> None:
        # 1. Remap "language_model.model.*" -> "model.*" (with layer renumbering
        #    for chunking: checkpoint layer (LAYER_OFFSET+i) -> i),
        #    collect ada_rms_norm
        ada: dict[int, dict] = {}
        n_layers = self.config.num_hidden_layers
        for k in list(state_dict.keys()):
            if not k.startswith("language_model.model."):
                del state_dict[k]
                continue
            nk = k[len("language_model."):]
            m = re.match(r"model\.layers\.(\d+)\.(.*)", nk)
            if m:
                li = int(m.group(1))
                if li < LAYER_OFFSET or li >= LAYER_OFFSET + n_layers:
                    del state_dict[k]
                    continue
                nk = f"model.layers.{li - LAYER_OFFSET}.{m.group(2)}"
            m = re.match(r"model\.layers\.(\d+)\.ada_rms_norm\.(linear[12])\.weight", nk)
            if m:
                ada.setdefault(int(m.group(1)), {})[m.group(2)] = state_dict.pop(k)
                continue
            state_dict[nk] = state_dict.pop(k)
        # 2. Per-layer ada_scale: 1 + linear2(gelu(linear1(t_cond)))
        t_cond = compute_t_cond(NUM_DELAY_TOKENS, self.config.hidden_size, torch.float16)
        for layer, lins in ada.items():
            h = F.linear(t_cond, lins["linear1"].to(torch.float16))
            h = F.gelu(h)
            h = F.linear(h, lins["linear2"].to(torch.float16))
            scale = (1 + h).reshape(1, 1, 1, -1)
            state_dict[f"model.layers.{layer}.ada_scale"] = scale
        # 3. Conv2d reshapes, int8 embedding quantization, extend.* prefix (Apple logic)
        super()._mutate_state_dict(state_dict)


def palettize_model(model, config, context: int, preset_name: str, workers: int):
    """Apply coreai-opt weight palettization before iOS export.

    Imports are lazy to preserve the existing fp16 path without requiring
    coreai-opt. Unlike palettize_pytorch_model(), the worker count is
    configurable (Apple's helper hardcodes 32).
    """
    from coreai_models.export.presets import get_preset
    from coreai_opt.common import ExportBackend
    from coreai_opt.palettization import KMeansPalettizer
    from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig

    preset = get_preset(preset_name)
    palettization_config = preset.get("torch_palettization_config")
    if palettization_config is None:
        raise ValueError(f"{preset_name} is not an iOS palettization preset")
    config_obj = KMeansPalettizerConfig.from_dict(
        {"kmeans_palettization_config": palettization_config}
    )

    query_len = 8
    input_ids = torch.randint(1, config.vocab_size, (1, query_len), dtype=torch.int32)
    position_ids = torch.arange(query_len).to(torch.uint16).unsqueeze(0)
    in_step = torch.zeros((1,), dtype=torch.int32)
    causal_mask = torch.zeros(1, context, 1, query_len, dtype=torch.float16)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    key_cache = torch.zeros(
        config.num_hidden_layers,
        1,
        config.num_key_value_heads * head_dim,
        1,
        context,
        dtype=torch.float16,
    )
    value_cache = key_cache.clone()
    example_inputs = (
        input_ids,
        position_ids,
        in_step,
        causal_mask,
        key_cache,
        value_cache,
    )

    print(f"palettization: preset={preset_name} workers={workers}", flush=True)
    palettizer = KMeansPalettizer(model, config_obj)
    prepared = palettizer.prepare(example_inputs=example_inputs, num_workers=workers)
    finalized = palettizer.finalize(prepared, backend=ExportBackend.CoreAI)
    indices = [k for k in finalized.state_dict() if k.endswith(".indices")]
    print(f"palettization: {len(indices)} tensors with LUT indices", flush=True)
    return finalized


def build_config(voxtral_cfg: dict, layers: int, context: int) -> MistralConfig:
    tc = voxtral_cfg["text_config"]
    return MistralConfig(
        vocab_size=tc["vocab_size"],
        hidden_size=tc["hidden_size"],
        intermediate_size=tc["intermediate_size"],
        num_hidden_layers=layers,
        num_attention_heads=tc["num_attention_heads"],
        num_key_value_heads=tc["num_key_value_heads"],
        head_dim=tc["head_dim"],
        rms_norm_eps=tc["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": tc["rope_parameters"]["rope_theta"]},
        max_position_embeddings=context,  # capped: 8192 window == context => full causal
        sliding_window=None,
        tie_word_embeddings=True,
        hidden_act=tc["hidden_act"],
        bos_token_id=tc["bos_token_id"],
        eos_token_id=tc["eos_token_id"],
        pad_token_id=11,
        attention_dropout=0.0,
    )


def load_weights(path: Path, layers: int, dtype: torch.dtype, layer_offset: int = 0) -> dict:
    """Lazily load decoder tensors (layers [layer_offset, layer_offset+layers))."""
    sd = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith("language_model.model."):
                continue
            m = re.match(r"language_model\.model\.layers\.(\d+)\.", k)
            if m:
                li = int(m.group(1))
                if li < layer_offset or li >= layer_offset + layers:
                    continue
            sd[k] = f.get_tensor(k).to(dtype)
    return sd


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--query-lens", type=str, default="8,16,64",
                    help="query lengths for transformer rungs (Apple default: 8,16,64)")
    ap.add_argument("--gather-query-lens", type=str, default=None,
                    help="query lengths for gather (default: same as --query-lens)")
    ap.add_argument("--min-cache-len", type=int, default=256,
                    help="smallest cache length in the ladder (doubles up to context)")
    ap.add_argument("--fp16-default", action="store_true",
                    help="direct fp16 init via set_default_dtype (saves RAM at 26 layers)")
    ap.add_argument("--split-lm-head", action="store_true",
                    help="extend returns hidden states; lm_head exported in a separate asset "
                         "(works around the ANE limit on fused 805 MB dequant at 26 layers)")
    ap.add_argument("--layer-offset", type=int, default=0,
                    help="first checkpoint layer to export (chunking: chained graphs)")
    ap.add_argument("--no-final-norm", action="store_true",
                    help="skip final norm (intermediate chunks in the chain)")
    ap.add_argument("--disable-embedding-quantization", action="store_true",
                    help="keep embedding table in fp16 (not int8): fused lm_head graph then "
                         "does NOT embed per-call dequant (avoids the 805 MB fp16 intermediate "
                         "that crashes ANE inference)")
    ap.add_argument("--palettize", default=None,
                    choices=("4bit_weight_palettized_group32", "4bit_weight_palettized_group8"),
                    help="palettize weights with coreai-opt before iOS export (default: off)")
    ap.add_argument("--palettize-workers", type=int, default=1,
                    help="CPU workers for palettization k-means (default: 1)")
    args = ap.parse_args()

    global LAYER_OFFSET, APPLY_FINAL_NORM
    LAYER_OFFSET = args.layer_offset
    APPLY_FINAL_NORM = not args.no_final_norm

    # Params initialized directly in fp16: at 26 layers, an fp32 init (13.7 GB)
    # + fp16 state dict (6.9 GB) would overflow 32 GB of RAM.
    # WARNING: also affects constants created without an explicit dtype during
    # tracing — validate empirically (bisect in progress).
    if args.fp16_default:
        torch.set_default_dtype(torch.float16)

    # Configurable static rung ladder (class attributes read by
    # export_static_shape_configs at export time).
    VoxtralTextForCausalLMForiOS.IOS_STATIC_QUERY_LENS = tuple(
        int(x) for x in args.query_lens.split(",") if x.strip()
    )
    VoxtralTextForCausalLMForiOS.GATHER_QUERY_LENS = (
        tuple(int(x) for x in args.gather_query_lens.split(",") if x.strip())
        if args.gather_query_lens else None
    )
    VoxtralTextForCausalLMForiOS.IOS_STATIC_MIN_CACHE_LEN = args.min_cache_len
    VoxtralTextForCausalLMForiOS.SPLIT_LM_HEAD = args.split_lm_head
    print(f"ladder: query_lens={VoxtralTextForCausalLMForiOS.IOS_STATIC_QUERY_LENS} "
          f"gather_query_lens={VoxtralTextForCausalLMForiOS.GATHER_QUERY_LENS} "
          f"min_cache_len={VoxtralTextForCausalLMForiOS.IOS_STATIC_MIN_CACHE_LEN} "
          f"ctx={args.context}", flush=True)

    voxtral_cfg = json.loads((args.model_dir / "config.json").read_text())
    config = build_config(voxtral_cfg, args.layers, args.context)
    print(f"config: layers={config.num_hidden_layers} hidden={config.hidden_size} "
          f"heads={config.num_attention_heads}/{config.num_key_value_heads} "
          f"head_dim={config.head_dim} ctx={config.max_position_embeddings} "
          f"rope_theta={resolve_rope_theta(config)}", flush=True)

    model = VoxtralTextForCausalLMForiOS(
        config, model_device="cpu",
        disable_embedding_quantization=args.disable_embedding_quantization)
    sd = load_weights(args.model_dir / "model.safetensors", args.layers, torch.float16, LAYER_OFFSET)
    print(f"{len(sd)} tensors loaded", flush=True)
    model._mutate_state_dict(sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"missing keys: {missing}", flush=True)
    print(f"unexpected keys: {unexpected}", flush=True)
    del sd  # free the fp16 weight copy before tracing (RAM)
    gc.collect()
    model = model.to(torch.float16).eval()
    if args.palettize:
        model = palettize_model(
            model, config, args.context, args.palettize, args.palettize_workers
        )
        gc.collect()

    export_config = SimpleNamespace(
        max_context_length=args.context, include_debug_info=False
    )
    program = await export_ios_model(model, config, export_config)
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "decoder.aimodel"
    program.save_asset(out_file)
    print(f"saved: {out_file}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
