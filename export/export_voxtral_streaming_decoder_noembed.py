#!/usr/bin/env python3
"""Export a streaming decoder chunk with selectable entrypoints.

Research path: extended absolute RoPE + configurable static-query cache ring.
By default, load/gather embeddings are omitted to avoid duplicating their
residency in every chunk. --include-embeddings produces the chunk0 owner;
--minimal-entrypoints also omits the unused prompt_opt graph.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from coreai_torch import TorchConverter
from coreai_models._constants import (
    EXTEND_FUNCTION_NAME,
    GATHER_EMBEDDINGS_FUNCTION_NAME,
    LOAD_EMBEDDINGS_FUNCTION_NAME,
    PROMPT_OPT_FUNCTION_NAME,
)
from coreai_models.export.ios import _export_programs
from coreai_models.export.mlir_ops import place_state_reads_first, register_custom_torch_lowering
from coreai_models.models.base import TraceSpec

ex = importlib.import_module("export.export_voxtral_decoder")
streaming = importlib.import_module("export.export_voxtral_streaming_decoder")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=13)
    parser.add_argument("--layer-offset", type=int, default=13)
    parser.add_argument("--context", type=int, default=520)
    parser.add_argument("--query-len", type=int, default=8)
    parser.add_argument("--rope-positions", type=int, default=8192)
    parser.add_argument("--model-dir", type=Path, default=ex.MODEL_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--palettize",
        default="4bit_weight_palettized_group32",
        choices=(
            "4bit_weight_palettized_group32",
            "4bit_weight_palettized_group8",
            "4bit_weight_palettized_group4",
            "6bit_weight_palettized_group64",
            "6bit_weight_palettized_group32",
            "mixed_attn6_mlp4",
            "mixed_attn_down6_mlp4",
            "mixed_down_kv6_p4g4",
            "mixed_down_kv6_p4g8",
        ),
    )
    parser.add_argument("--palettize-workers", type=int, default=4)
    parser.add_argument("--no-final-norm", action="store_true")
    parser.add_argument("--minimal-entrypoints", action="store_true",
                        help="omit prompt_opt; runtime uses extend only")
    parser.add_argument("--include-embeddings", action="store_true",
                        help="include load_embeddings/gather_embeddings for chunk0")
    args = parser.parse_args()
    if args.include_embeddings and args.layer_offset != 0:
        raise ValueError("--include-embeddings is only valid for chunk0 (layer offset 0)")
    if args.query_len <= 0 or args.context <= 0 or args.context % args.query_len:
        raise ValueError("--context must be a positive multiple of --query-len")
    if not 0 < args.rope_positions <= 65536 or args.rope_positions < args.context:
        raise ValueError("--rope-positions must be in [context, 65536]")

    result_path = args.out.parent / f"{args.out.name}-result.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(result: dict) -> None:
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        os.replace(temporary, result_path)
        print("CHECKPOINT " + json.dumps(result, ensure_ascii=False), flush=True)

    save({"status": "started", "layers": args.layers, "layer_offset": args.layer_offset,
          "context": args.context, "query_len": args.query_len,
          "rope_positions": args.rope_positions,
          "minimal_entrypoints": args.minimal_entrypoints,
          "include_embeddings": args.include_embeddings})
    ex.LAYER_OFFSET = args.layer_offset
    ex.APPLY_FINAL_NORM = not args.no_final_norm
    cls = streaming.StreamingVoxtralDecoder
    cls.rope_positions = args.rope_positions
    cls.IOS_STATIC_QUERY_LENS = (args.query_len,)
    cls.GATHER_QUERY_LENS = (args.query_len,)
    cls.IOS_STATIC_MIN_CACHE_LEN = args.context
    cls.SPLIT_LM_HEAD = True

    voxtral_cfg = json.loads((args.model_dir / "config.json").read_text())
    config = ex.build_config(voxtral_cfg, args.layers, args.context)
    model = cls(config, model_device="cpu")
    state = ex.load_weights(args.model_dir / "model.safetensors", args.layers, torch.float16, args.layer_offset)
    model._mutate_state_dict(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"missing={missing} unexpected={unexpected}", flush=True)
    if missing or unexpected:
        raise RuntimeError("Decoder weight coverage mismatch")
    del state
    gc.collect()
    model = model.to(torch.float16).eval()
    save({"status": "model_built"})

    started = time.perf_counter()
    if args.palettize.startswith(("4bit_weight_palettized_group4", "6bit_weight_palettized_group", "mixed_")):
        from coreai_opt.common import ExportBackend
        from coreai_opt.palettization import KMeansPalettizer
        from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig

        pal6_spec = {
            "op_state_spec": {
                "weight": {
                    "n_bits": 6,
                    "granularity": {"type": "per_grouped_channel", "axis": 0, "group_size": 64},
                }
            }
        }
        pal4_gsize = 4 if args.palettize.endswith(("group4", "p4g4")) else (
            8 if args.palettize.endswith("p4g8") else 32
        )
        pal4_spec = {
            "op_state_spec": {
                "weight": {
                    "n_bits": 4,
                    "granularity": {"type": "per_grouped_channel", "axis": 0, "group_size": pal4_gsize},
                }
            }
        }
        if args.palettize == "4bit_weight_palettized_group4":
            pal_dict = {
                "global_config": pal4_spec,
                "module_type_configs": {
                    "torch.nn.modules.sparse.Embedding": None,
                    "coreai_models.primitives.ios.embedding.LoadEmbeddings": None,
                },
            }
        elif args.palettize.startswith("6bit_weight_palettized_group"):
            group_size = int(args.palettize.rsplit("group", 1)[1])
            pal_dict = {
                "global_config": {
                    "op_state_spec": {
                        "weight": {
                            "n_bits": 6,
                            "granularity": {"type": "per_grouped_channel", "axis": 0, "group_size": group_size},
                        }
                    }
                },
                "module_type_configs": {
                    "torch.nn.modules.sparse.Embedding": None,
                    "coreai_models.primitives.ios.embedding.LoadEmbeddings": None,
                },
            }
        elif args.palettize in ("mixed_down_kv6_p4g4", "mixed_down_kv6_p4g8"):
            # Best accuracy-per-MiB within ANE residency: promote GQA K/V projections and
            # MLP down_proj to 6-bit group64, and tighten remaining projections to 4-bit group4/8.
            name_configs = {
                r".*\.self_attn\.(k|v)_proj$": pal6_spec,
                r".*\.mlp\.down_proj$": pal6_spec,
            }
            pal_dict = {
                "global_config": pal4_spec,
                "module_name_configs": name_configs,
                "module_type_configs": {
                    "torch.nn.modules.sparse.Embedding": None,
                    "coreai_models.primitives.ios.embedding.LoadEmbeddings": None,
                },
            }
        else:
            # Mixed 6-bit / 4-bit: keep attention projections (and optionally down_proj / final layer)
            # at 6-bit group64 while keeping MLP weights at 4-bit group32 to fit ANE residency.
            name_configs = {
                r".*\.self_attn\.(q|k|v|o)_proj$": pal6_spec,
            }
            if args.palettize == "mixed_attn_down6_mlp4":
                name_configs[r".*\.mlp\.down_proj$"] = pal6_spec
            elif not args.no_final_norm:
                # On the final chunk, keep the last transformer layer (global layer 25) full 6-bit (+20 MiB).
                last_local = args.layers - 1
                name_configs[rf".*\.layers\.{last_local}\.mlp\..*$"] = pal6_spec
            pal_dict = {
                "global_config": pal4_spec,
                "module_name_configs": name_configs,
                "module_type_configs": {
                    "torch.nn.modules.sparse.Embedding": None,
                    "coreai_models.primitives.ios.embedding.LoadEmbeddings": None,
                },
            }
        pal_cfg = KMeansPalettizerConfig.from_dict({"kmeans_palettization_config": pal_dict})
        qlen = args.query_len
        position_ids = torch.arange(qlen).to(torch.uint16).unsqueeze(0)
        in_step = torch.zeros((1,), dtype=torch.int32)
        kv_dim = config.num_key_value_heads * config.head_dim
        k_cache = torch.zeros((config.num_hidden_layers, 1, kv_dim, 1, args.context), dtype=torch.float16)
        v_cache = torch.zeros_like(k_cache)
        mask = torch.zeros((1, args.context, 1, qlen), dtype=torch.float16)
        transformer_input = torch.zeros((1, qlen, 1, config.hidden_size), dtype=torch.float16)
        palettizer = KMeansPalettizer(model.extend, pal_cfg)
        prepared = palettizer.prepare(
            example_inputs=(transformer_input, position_ids, in_step, mask, k_cache, v_cache),
            num_workers=args.palettize_workers,
        )
        n6 = sum(
            1 for _, mod in prepared.named_modules()
            if hasattr(mod, "parametrizations") and mod.parametrizations.weight[0].n_bits == 6
        )
        n4 = sum(
            1 for _, mod in prepared.named_modules()
            if hasattr(mod, "parametrizations") and mod.parametrizations.weight[0].n_bits == 4
        )
        print(f"palettization summary: 6-bit={n6} modules, 4-bit={n4} modules", flush=True)
        model.extend = palettizer.finalize(prepared, backend=ExportBackend.CoreAI).eval()
        del palettizer, prepared, k_cache, v_cache, mask, transformer_input
    else:
        model = ex.palettize_model(
            model, config, args.context, args.palettize, workers=args.palettize_workers
        ).eval()
    gc.collect()
    save({"status": "palettized", "seconds": time.perf_counter() - started})

    spec = TraceSpec(max_context_length=args.context, cache_seq_len=args.context)
    reference_inputs = model.build_reference_inputs(config, torch.float16, spec)
    dynamic_shapes = model.build_dynamic_shapes(config, spec)
    if not args.include_embeddings and args.minimal_entrypoints:
        # Trace extend directly without the unused 384 MiB embedding_table IOSurface input.
        ext_kwargs = {k: v for k, v in reference_inputs[EXTEND_FUNCTION_NAME].items() if k != "embedding_table"}
        raw_dyn = dynamic_shapes[EXTEND_FUNCTION_NAME]
        ext_dyn = {k: v for k, v in raw_dyn.items() if k != "embedding_table"} if isinstance(raw_dyn, dict) else None

        class _ExtendNoTable(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, transformer_input, position_ids, in_step, causal_mask, key_cache, value_cache):
                return self.inner(transformer_input, position_ids, in_step, causal_mask, key_cache, value_cache)

        from coreai_models.export.mlir_ops import remove_functionalization

        decomp_table = torch.export.default_decompositions()
        decomp_table.pop(torch.ops.aten.silu.default)
        decomp_table.pop(torch.ops.aten.silu.out)
        with torch.no_grad():
            ep = torch.export.export(_ExtendNoTable(model.extend), args=(), kwargs=ext_kwargs, dynamic_shapes=ext_dyn)
            ep = ep.run_decompositions(decomp_table)
            remove_functionalization(ep)
        programs = {EXTEND_FUNCTION_NAME: ep}
        inputs = {EXTEND_FUNCTION_NAME: tuple(n for n in model.export_input_names()[EXTEND_FUNCTION_NAME] if n != "embedding_table")}
    else:
        model.validate_export_contract(reference_inputs, dynamic_shapes)
        programs = _export_programs(model, reference_inputs, dynamic_shapes)
        inputs = model.export_input_names()
    save({"status": "traced", "programs": sorted(programs)})

    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    register_custom_torch_lowering(converter)
    states = model.export_state_names()
    outputs = model.export_output_names()
    entrypoints = []
    if args.include_embeddings:
        entrypoints.extend((LOAD_EMBEDDINGS_FUNCTION_NAME, GATHER_EMBEDDINGS_FUNCTION_NAME))
    entrypoints.append(EXTEND_FUNCTION_NAME)
    if not args.minimal_entrypoints:
        entrypoints.append(PROMPT_OPT_FUNCTION_NAME)
    # Same contract mapping as coreai_models.export.ios._convert_to_coreai.
    contract_for = {
        entrypoint: (
            entrypoint
            if entrypoint in (LOAD_EMBEDDINGS_FUNCTION_NAME, GATHER_EMBEDDINGS_FUNCTION_NAME)
            else EXTEND_FUNCTION_NAME
        )
        for entrypoint in entrypoints
    }
    for entrypoint, graph in contract_for.items():
        converter.add_exported_program(
            programs[entrypoint],
            input_names=list(inputs[graph]),
            state_names=list(states[graph]),
            output_names=list(outputs[graph]),
            entrypoint_name=entrypoint,
        )
    program = converter.to_coreai()
    static_shapes = model.export_static_shape_configs(config, args.context)
    constraints = model.export_hardware_constraints(args.context)
    for entrypoint, graph in contract_for.items():
        if constraints[graph]:
            program.set_hardware_constraints(entrypoint, constraints[graph])
            place_state_reads_first(program, entrypoint)
        if static_shapes[graph]:
            program.set_static_shape_config(entrypoint, static_shapes[graph])

    omitted = []
    if not args.include_embeddings:
        omitted.extend((LOAD_EMBEDDINGS_FUNCTION_NAME, GATHER_EMBEDDINGS_FUNCTION_NAME))
    if args.minimal_entrypoints:
        omitted.append(PROMPT_OPT_FUNCTION_NAME)
    args.out.mkdir(parents=True, exist_ok=True)
    asset = args.out / "decoder.aimodel"
    program.save_asset(asset)
    main_mlirb = asset / "main.mlirb"
    save({
        "status": "saved",
        "asset": str(asset),
        "main_mlirb_bytes": main_mlirb.stat().st_size,
        "main_mlirb_sha256": sha256(main_mlirb),
        "converted_entrypoints": list(entrypoints),
        "intentionally_omitted": omitted,
    })


if __name__ == "__main__":
    asyncio.run(main())
