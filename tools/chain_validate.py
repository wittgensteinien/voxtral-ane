#!/usr/bin/env python3
"""Valide la CHAÎNE de chunks décodeur (4 assets ≤8 couches) + lm_head séparé sur ANE,
contre la référence eager 26 couches complète.

Flow (calqué sur validate_voxtral_decoder.py) :
  1. prefill : batch tokens[0:8] à offset 0 à travers les 4 chunks (remplit les caches)
  2. extend : batch tokens[8:16] à offset 8 à travers les 4 chunks -> out_hidden
  3. lm_head (asset séparé) : out_hidden -> logits [1, 8, 1, vocab]
  4. comparaison vs référence eager positions 8..15

Usage (depuis la racine du projet, avec le python du venv coreai) :
    python tools/chain_validate.py \
        --chunks <exports_dir>/chunk0 ... --lm-head <exports_dir>/lmhead/lmhead.aimodel \
        --context 512 [--compute-unit neural-engine]

<exports_dir> = exports_dir() de tools/paths.py (variable VOXTRAL_EXPORTS_DIR,
sinon <work_dir>/voxtral-exports).
"""
import argparse
import asyncio
import gc
import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
import torch

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

# Paquet canonique export/ importé via importlib.
ex = importlib.import_module("export.export_voxtral_decoder")  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402

TOKENS = [1, 785, 6722, 315, 6323, 374, 100, 200, 45, 678, 912, 34, 5678, 90, 123, 456]


class Chunk:
    """Un asset chunk : rungs extend + states propres."""

    def __init__(self, ai, ctx, qlen):
        self.ai = ai
        self.ctx = ctx
        self.qlen = qlen
        self.fn = ai.load_function(f"extend_{ctx}_{qlen}")
        d = self.fn.desc
        self.state = {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}

    async def run(self, h, pos_ids, in_step, mask, table):
        out = await self.fn(
            inputs={
                "transformer_input": h,
                "position_ids": NDArray(pos_ids),
                "in_step": NDArray(in_step),
                "causal_mask": NDArray(mask),
                "embedding_table": table,
            },
            state=self.state,
        )
        return out["out_hidden"] if "out_hidden" in out else out["out_logits"]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, nargs="+", required=True)
    ap.add_argument("--lm-head", type=Path, required=True)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--qlen", type=int, default=8)
    ap.add_argument("--layers", type=int, default=26, help="total de couches (référence eager)")
    ap.add_argument("--model-dir", type=Path, default=ex.MODEL_DIR)
    ap.add_argument("--compute-unit", type=str, default="neural-engine",
                    choices=["neural-engine", "gpu", "cpu"])
    args = ap.parse_args()

    torch.set_default_dtype(torch.float16)
    n = len(TOKENS)
    half = n // 2
    ctx = args.context
    q = args.qlen

    # ---------- référence eager 26 couches complètes ----------
    voxtral_cfg = json.loads((args.model_dir / "config.json").read_text())
    config = ex.build_config(voxtral_cfg, args.layers, ctx)
    model = ex.VoxtralTextForCausalLMForiOS(config, model_device="cpu")
    sd = ex.load_weights(args.model_dir / "model.safetensors", args.layers, torch.float16)
    model._mutate_state_dict(sd)
    model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    model = model.to(torch.float16).eval()
    input_ids = torch.tensor([TOKENS], dtype=torch.int32)
    position_ids = torch.arange(n, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
    in_step = torch.tensor([0], dtype=torch.int32)
    mask = ios_causal_mask(config.max_position_embeddings, n, 0, dtype=torch.float16)
    kv_shape = (config.num_hidden_layers, 1, config.num_key_value_heads * config.head_dim, 1, ctx)
    k_cache = torch.zeros(kv_shape, dtype=torch.float16)
    v_cache = torch.zeros(kv_shape, dtype=torch.float16)
    with torch.no_grad():
        ref_logits = model(input_ids, position_ids, in_step, mask, k_cache, v_cache)
    ref = ref_logits.detach().cpu().numpy().reshape(-1, ref_logits.shape[-1]).astype(np.float32)
    print(f"ref logits: {ref.shape} (positions 0..{n - 1})", flush=True)
    del model, ref_logits, k_cache, v_cache, mask, input_ids, position_ids, in_step
    gc.collect()

    # ---------- runtime : chaîne de chunks ----------
    unit = {
        "neural-engine": ComputeUnitKind.neural_engine(),
        "gpu": ComputeUnitKind.gpu(),
        "cpu": ComputeUnitKind.cpu(),
    }[args.compute_unit]
    opts = SpecializationOptions.from_preferred_compute_unit_kind(unit)
    print(f"compute unit préférée: {args.compute_unit}", flush=True)

    chunks = []
    table = None
    gather_fn = None
    for i, path in enumerate(args.chunks):
        t0 = asyncio.get_event_loop().time()
        ai = await AIModel.load(path, specialization_options=opts)
        print(f"chunk{i} chargé ({path.name}) fonctions={len(ai.function_names)}", flush=True)
        if i == 0:
            load_fn = ai.load_function("load_embeddings")
            table = (await load_fn(inputs={}, state={}))["embedding_table"]
            gather_fn = ai.load_function(f"gather_embeddings_{q}")
        chunks.append(Chunk(ai, ctx, q))

    lm_ai = await AIModel.load(args.lm_head, specialization_options=opts)
    lm_fn = lm_ai.load_function("lm_head")
    print("lm_head chargé", flush=True)

    async def gather(ids):
        out = await gather_fn(
            inputs={"in_new_token_ids": NDArray(np.array([ids], dtype=np.int32)),
                    "embedding_table": table},
            state={},
        )
        return out["gathered_embeddings"]

    async def run_chain(ids, offset):
        """Fait passer un batch de q tokens à travers les 4 chunks ; retourne out_hidden."""
        qq = len(ids)
        pos = np.arange(offset, offset + qq, dtype=np.uint16)[None, :]
        step = np.array([offset], dtype=np.int32)
        m = ios_causal_mask(ctx, qq, offset, dtype=torch.float16).numpy().astype(np.float16)
        h = await gather(ids)
        for ch in chunks:
            h = await ch.run(h, pos, step, m, table)
        return h

    # 1. prefill tokens 0..7 (offset 0)
    t0 = asyncio.get_event_loop().time()
    await run_chain(TOKENS[:half], 0)
    print(f"prefill chain OK ({asyncio.get_event_loop().time() - t0:.1f}s)", flush=True)

    # 2. extend tokens 8..15 (offset 8) -> hidden -> lm_head -> logits
    t0 = asyncio.get_event_loop().time()
    h = await run_chain(TOKENS[half:], half)
    print(f"extend chain OK ({asyncio.get_event_loop().time() - t0:.1f}s) "
          f"hidden strides={h.strides}", flush=True)
    h_np = h.numpy()  # contigu attendu
    lout = await lm_fn(inputs={"hidden": NDArray(h_np)}, state={})
    rt_t = lout["logits"]
    print(f"lm_head logits: shape={rt_t.shape} strides={rt_t.strides}", flush=True)
    rt = rt_t.numpy().reshape(-1, rt_t.shape[-1]).astype(np.float32)
    print(f"runtime logits: {rt.shape} (positions {half}..{n - 1})", flush=True)

    # ---------- comparaison ----------
    ref_tail = ref[half:]
    assert ref_tail.shape == rt.shape, f"shape mismatch {ref_tail.shape} vs {rt.shape}"
    diff = np.abs(ref_tail - rt)
    ref_top = ref_tail.argmax(axis=-1)
    rt_top = rt.argmax(axis=-1)
    agree = (ref_top == rt_top).mean()
    print(f"\nmax|diff|={diff.max():.4f}  mean|diff|={diff.mean():.5f}", flush=True)
    print(f"top-1 agreement: {agree * 100:.1f}% ({int((ref_top == rt_top).sum())}/{len(ref_top)})", flush=True)
    for i in range(min(3, len(ref_top))):
        print(f"  pos {half + i}: ref top5={ref_tail[i].argsort()[-5:][::-1].tolist()} "
              f"rt top5={rt[i].argsort()[-5:][::-1].tolist()}", flush=True)
    rel = diff.max() / (np.abs(ref_tail).max() + 1e-6)
    print(f"max|diff| / max|ref| = {rel:.4f}", flush=True)
    verdict = "OK" if agree >= 0.99 and rel < 0.05 else "ÉCART À INVESTIGUER"
    print(f"=> {verdict}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
