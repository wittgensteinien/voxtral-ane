#!/usr/bin/env python3
"""Exporte le lm_head Voxtral (embeddings liés) en asset Core AI séparé, fully-static.

Pourquoi un asset séparé : dans le graphe `extend` du décodeur, le lm_head déquantize la
table d'embedding int8 complète ([131072, 1, 3072] -> intermédiaire fp16 de 805 Mo) ;
fusionné au transformer 26 couches, l'inférence ANE avorte (erreur 47/0x15). Ici le
graphe est réduit à UNE matmul avec la table fp16 **bakée en constante** (déquantifiée
sur l'hôte avec les mêmes fonctions quantize/dequantize que l'export du décodeur ->
valeurs identiques à ce que le graphe décodeur calculerait) : pas d'intermédiaire de
dequant, pas d'input table (pas de souci d'interleave), programme minimal.

Fonction `lm_head` :
  input  : hidden [1, 8, 1, 3072] fp16 (sortie `out_hidden` de l'asset décodeur)
  output : logits [1, 8, 1, 131072] fp16

Usage (depuis la racine du projet, avec le python du venv d'export) :
    python export/export_voxtral_lmhead.py \
        --out <répertoire-de-sortie> [--query-len 8]
"""
import argparse
import asyncio
import sys
from pathlib import Path

# Racine du projet sur sys.path pour les imports qualifiés (tools.paths, ...),
# que ce script soit lancé directement ou via un wrapper.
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

MODEL_DIR = DEFAULT_MODEL_DIR  # défaut canonique (tools/paths.py), surchargeable via --model-dir


class LmHeadModule(nn.Module):
    """lm_head à embeddings liés : logits = table_fp16 @ hidden, table bakée en constante.

    Reproduit exactement le calcul tied-embeddings de MistralExtend.forward (même
    reshape/permute), avec la table déjà déquantifiée (dtype fp16 => le branche
    dequant de ce calcul est sautée, comme dans le graphe d'origine pour une table fp16).
    """

    def __init__(self, table_fp16: torch.Tensor) -> None:
        super().__init__()
        # table_fp16 : [vocab, 1, hidden] — layout de load_embeddings.embedding_table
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
    ap.add_argument("--query-len", type=int, default=8, help="longueur de requête static (decode)")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float16)

    import json
    cfg = json.loads((args.model_dir / "config.json").read_text())
    vocab = cfg["text_config"]["vocab_size"]
    hidden = cfg["text_config"]["hidden_size"]
    print(f"lm_head: vocab={vocab} hidden={hidden} q={args.query_len}", flush=True)

    # Table fp16 = déquantifiée exactement comme le graphe décodeur le fait
    # (mêmes quantize_per_tensor / dequantize_per_tensor, mêmes poids).
    with safe_open(args.model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        embed = f.get_tensor("language_model.model.embed_tokens.weight").to(torch.float16)
    table = embed.unsqueeze(1)  # [vocab, 1, hidden]
    int8_table, scale, zero_point = quantize_per_tensor(table, nbits=8, symmetric=True)
    table_fp16 = dequantize_per_tensor(int8_table, scale, zero_point, torch.float16)
    print(f"table: int8 {tuple(int8_table.shape)} scale={float(scale):.6e} "
          f"-> fp16 {tuple(table_fp16.shape)} ({table_fp16.numel() * 2 / 1e6:.0f} Mo)", flush=True)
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
