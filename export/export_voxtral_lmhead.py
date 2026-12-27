#!/usr/bin/env python3
"""Export the Voxtral lm_head (tied embeddings) as a separate, fully-static Core AI asset.

Why a separate asset: in the decoder's `extend` graph, lm_head dequantizes the
full int8 embedding table ([131072, 1, 3072] -> 805 MB fp16 intermediate); when
fused with the 26-layer transformer, ANE inference aborts (error 47/0x15). Here
the graph is reduced to a SINGLE matmul with the fp16 table **baked as a constant**
(dequantized on host using the exact same quantize/dequantize functions as the
decoder export -> values identical to what the decoder graph would compute): no
dequant intermediate, no table input (no interleaving issues), minimal program.

Function `lm_head`:
  input  : hidden [1, 8, 1, 3072] fp16 (`out_hidden` output from the decoder asset)
  output : logits [1, 8, 1, 131072] fp16

Usage (from the project root, with the export venv's python):
    python export/export_voxtral_lmhead.py \
        --out <output-dir> [--query-len 8]
"""
import argparse
import asyncio
import sys
from pathlib import Path

# Project root on sys.path for qualified imports (tools.paths, ...),
# whether this script is run directly or via a wrapper.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn as nn
from safetensors import safe_open

from coreai_torch import TorchConverter, get_decomp_table
from coreai_models.primitives.ios.quantization import (
    dequantize_per_tensor,
    quantize_per_tensor,
)

from tools.paths import DEFAULT_MODEL_DIR

MODEL_DIR = DEFAULT_MODEL_DIR  # canonical default (tools/paths.py), overridable via --model-dir


class LmHeadModule(nn.Module):
    """Tied-embedding lm_head: logits = table_fp16 @ hidden, with table baked as a constant.

    Reproduces the exact tied-embeddings computation from MistralExtend.forward
    (same reshape/permute), with the table already dequantized (fp16 dtype => the
    dequant branch is skipped, matching the original graph for an fp16 table).
    """

    def __init__(self, table_fp16: torch.Tensor) -> None:
        super().__init__()
        # table_fp16: [vocab, 1, hidden] — layout of load_embeddings.embedding_table
        self.register_buffer("table", table_fp16, persistent=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _, hidden_dim = hidden.shape
        table = self.table.reshape(self.table.shape[1], self.table.shape[0], self.table.shape[2])
        out = hidden.transpose(-3, -1).reshape(batch_size, 1, hidden_dim, seq_len)
        return (table @ out).permute(0, 3, 1, 2)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--query-len", type=int, default=8, help="static query length (decode)")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float16)

    import json
    cfg = json.loads((args.model_dir / "config.json").read_text())
    vocab = cfg["text_config"]["vocab_size"]
    hidden = cfg["text_config"]["hidden_size"]
    print(f"lm_head: vocab={vocab} hidden={hidden} q={args.query_len}", flush=True)

    # fp16 table = dequantized identically to the decoder graph
    # (same quantize_per_tensor / dequantize_per_tensor, same weights).
    with safe_open(args.model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        embed = f.get_tensor("language_model.model.embed_tokens.weight").to(torch.float16)
    table = embed.unsqueeze(1)  # [vocab, 1, hidden]
    int8_table, scale, zero_point = quantize_per_tensor(table, nbits=8, symmetric=True)
    table_fp16 = dequantize_per_tensor(int8_table, scale, zero_point, torch.float16)
    print(f"table: int8 {tuple(int8_table.shape)} scale={float(scale):.6e} "
          f"-> fp16 {tuple(table_fp16.shape)} ({table_fp16.numel() * 2 / 1e6:.0f} MB)", flush=True)
    del embed, int8_table

    model = LmHeadModule(table_fp16).eval()
    del table_fp16

    ref_hidden = torch.zeros(1, args.query_len, 1, hidden, dtype=torch.float16)
    print("tracing (fully static)...", flush=True)
    exported = torch.export.export(model, args=(), kwargs={"hidden": ref_hidden})
    exported = exported.run_decompositions(get_decomp_table())

    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        exported_program=exported,
        input_names=["hidden"],
        output_names=["logits"],
        entrypoint_name="lm_head",
    )
    coreai_program = converter.to_coreai()
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "lmhead.aimodel"
    coreai_program.save_asset(out_file)
    print(f"saved: {out_file}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
