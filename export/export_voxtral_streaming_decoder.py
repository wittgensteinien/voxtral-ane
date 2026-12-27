#!/usr/bin/env python3
"""Research decoder export with extended absolute RoPE positions.

The release export, palettization and lm_head are unchanged. The baked RoPE
table is enlarged and the cache ladder is configurable so a host-driven ring
can use absolute positions beyond 512. The research runtime uses 520 slots:
512 useful positions plus 8 guard slots for padded static-q8 writes.
"""
from __future__ import annotations
import argparse
import asyncio
import importlib
import sys

from coreai_models._hf import resolve_rope_theta
from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm
from coreai_models.primitives.ios.rope import RoPECache

EX = importlib.import_module("export.export_voxtral_decoder")


def _install_overflow_safe_rms_norm(model, config) -> None:
    """Replace plain FP16 RMSNorm with overflow-safe MaxAbsRMSNorm(floor='add').

    Attention sinks at positions 0/1 reach max_abs > 800..3100 in layers 3..25,
    which overflows plain FP16 `x * x` (> 65504 -> inf) in eager PyTorch FP16
    and keeps exported graphs aligned with overflow-safe ANE normalization.
    """
    dim = config.hidden_size
    eps = config.rms_norm_eps
    for layer in model.layers:
        layer.input_layernorm = MaxAbsRMSNorm(dim, eps=eps, floor="add")
        layer.post_attention_layernorm = MaxAbsRMSNorm(dim, eps=eps, floor="add")
    model.norm = MaxAbsRMSNorm(dim, eps=eps, floor="add")


class StreamingVoxtralExtend(EX.VoxtralExtend):
    def __init__(self, config, rope_positions: int) -> None:
        super().__init__(config)
        _install_overflow_safe_rms_norm(self.model, config)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.rope = RoPECache(head_dim, rope_positions, resolve_rope_theta(config))


class StreamingVoxtralExtendNoHead(EX.VoxtralExtendNoHead):
    def __init__(self, config, rope_positions: int) -> None:
        super().__init__(config)
        _install_overflow_safe_rms_norm(self.model, config)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.rope = RoPECache(head_dim, rope_positions, resolve_rope_theta(config))


class StreamingVoxtralDecoder(EX.VoxtralTextForCausalLMForiOS):
    rope_positions = 8192

    def _init_model(self, config) -> None:
        if self.SPLIT_LM_HEAD:
            self.extend = StreamingVoxtralExtendNoHead(config, self.rope_positions)
        else:
            self.extend = StreamingVoxtralExtend(config, self.rope_positions)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--rope-positions", type=int, default=8192)
    parser.add_argument("--context", type=int, default=520)
    parser.add_argument("--final-norm", action="store_true",
                        help="keep final norm (default is a chunk0 without final norm)")
    args, remaining = parser.parse_known_args()

    def option_value(name: str, default: str) -> str:
        for index, value in enumerate(remaining):
            if value == name and index + 1 < len(remaining):
                return remaining[index + 1]
            if value.startswith(name + "="):
                return value.split("=", 1)[1]
        return default

    def has_option(name: str) -> bool:
        return any(value == name or value.startswith(name + "=") for value in remaining)

    query_option = option_value("--query-lens", "8")
    query_lens = [int(value) for value in query_option.split(",") if value.strip()]
    if not query_lens or any(value <= 0 for value in query_lens):
        raise ValueError("--query-lens must contain positive integers")
    if args.context <= 0 or any(args.context % value for value in query_lens):
        raise ValueError("--context must be a positive multiple of every query length")
    if not 0 < args.rope_positions <= 65536 or args.rope_positions < args.context:
        raise ValueError("--rope-positions must be in [context, 65536]")
    if args.final_norm and has_option("--no-final-norm"):
        raise ValueError("--final-norm and --no-final-norm are mutually exclusive")

    # Defaults form a runnable chunk0/runtime pair. Explicit research overrides win.
    if not has_option("--layers"):
        remaining.extend(["--layers", "13"])
    if not has_option("--split-lm-head"):
        remaining.append("--split-lm-head")
    if not has_option("--min-cache-len"):
        remaining.extend(["--min-cache-len", str(args.context)])
    if not has_option("--query-lens"):
        remaining.extend(["--query-lens", query_option])
    if not has_option("--gather-query-lens"):
        remaining.extend(["--gather-query-lens", query_option])
    if not args.final_norm and not has_option("--no-final-norm"):
        remaining.append("--no-final-norm")

    StreamingVoxtralDecoder.rope_positions = args.rope_positions
    EX.VoxtralTextForCausalLMForiOS = StreamingVoxtralDecoder
    print(
        f"research decoder: cache={args.context} rope_positions={args.rope_positions} "
        f"query_lens={query_lens} final_norm={args.final_norm}; release source untouched",
        flush=True,
    )
    sys.argv = [sys.argv[0], "--context", str(args.context), *remaining]
    asyncio.run(EX.main())


if __name__ == "__main__":
    main()
