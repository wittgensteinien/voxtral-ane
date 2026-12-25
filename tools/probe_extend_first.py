#!/usr/bin/env python3
"""Sonde : extend sans prefill. Appelle extend_<ctx>_8 deux fois de suite (offset 0 puis 8)
sans jamais appeler prompt_opt, et compare les logits aux positions 0..7 et 8..15 contre
la référence eager. Isole si c'est le compile de prompt_opt ou d'extend qui diverge.

Usage : python tools/probe_extend_first.py --asset <path> [--layers 2] [--context 256]
        (avec le python du venv coreai, depuis la racine du projet)
"""
import argparse
import asyncio
import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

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


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--model-dir", type=Path, default=ex.MODEL_DIR)
    args = ap.parse_args()

    n = len(TOKENS)
    half = n // 2
    ctx = args.context

    # référence eager
    voxtral_cfg = json.loads((args.model_dir / "config.json").read_text())
    config = ex.build_config(voxtral_cfg, args.layers, ctx)
    model = ex.VoxtralTextForCausalLMForiOS(config, model_device="cpu")
    sd = ex.load_weights(args.model_dir / "model.safetensors", args.layers, torch.float16)
    model._mutate_state_dict(sd)
    model.load_state_dict(sd, strict=False)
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
    print(f"ref logits: {ref.shape}", flush=True)

    # runtime
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    ai = await AIModel.load(args.asset, specialization_options=opts)
    load_fn = ai.load_function("load_embeddings")
    table = (await load_fn(inputs={}, state={}))["embedding_table"]

    async def gather(ids):
        g = ai.load_function(f"gather_embeddings_{len(ids)}")
        out = await g(
            inputs={"in_new_token_ids": NDArray(np.array([ids], dtype=np.int32)),
                    "embedding_table": table},
            state={},
        )
        return out["gathered_embeddings"]

    fn = ai.load_function(f"extend_{ctx}_{half}")
    d = fn.desc
    state = {nm: NDArray.from_descriptor(d.state_descriptor(nm)) for nm in d.state_names}

    async def run_extend(ids, offset):
        q = len(ids)
        pos = torch.arange(offset, offset + q, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
        step = torch.tensor([offset], dtype=torch.int32)
        m = ios_causal_mask(config.max_position_embeddings, q, offset, dtype=torch.float16)
        ti = await gather(ids)
        out = await fn(
            inputs={
                "transformer_input": ti,
                "position_ids": NDArray(pos.numpy()),
                "in_step": NDArray(step.numpy()),
                "causal_mask": NDArray(m.numpy().astype(np.float16)),
                "embedding_table": table,
            },
            state=state,
        )
        return out["out_logits"].numpy().reshape(-1, out["out_logits"].shape[-1]).astype(np.float32)

    # appel 1 : extend sur tokens 0..7 à offset 0 (SANS prefill préalable)
    rt1 = await run_extend(TOKENS[:half], 0)
    # appel 2 : extend sur tokens 8..15 à offset 8 (mêmes states)
    rt2 = await run_extend(TOKENS[half:], half)

    for label, rt, ref_part, positions in (
        ("extend appel 1 (offset 0, sans prefill)", rt1, ref[:half], range(0, half)),
        ("extend appel 2 (offset 8, après appel 1)", rt2, ref[half:], range(half, n)),
    ):
        diff = np.abs(ref_part - rt)
        ref_top = ref_part.argmax(axis=-1)
        rt_top = rt.argmax(axis=-1)
        agree = (ref_top == rt_top).mean()
        rel = diff.max() / (np.abs(ref_part).max() + 1e-6)
        print(f"\n{label}: top-1 {agree * 100:.1f}%  max|diff|/max|ref|={rel:.4f}", flush=True)
        print(f"  ref top5 pos {positions.start}: {ref_part[0].argsort()[-5:][::-1].tolist()}", flush=True)
        print(f"  rt  top5 pos {positions.start}: {rt[0].argsort()[-5:][::-1].tolist()}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
