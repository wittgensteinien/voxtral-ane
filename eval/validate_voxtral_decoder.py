#!/usr/bin/env python3
"""Valide l'asset décodeur Voxtral exporté : logits runtime Core AI vs référence torch eager.

Flow runtime (moteur static Apple) :
  1. prompt_opt_<ctx>_8 sur les tokens 0..7   -> remplit le cache KV (pas de logits)
  2. extend_<ctx>_8   sur les tokens 8..15    -> out_logits des positions 8..15
Référence : forward eager du même module sur les 16 tokens d'un coup (causal => équivalent).

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/validate_voxtral_decoder.py \
        --asset "${VOXTRAL_EXPORTS_DIR}/test/decoder.aimodel" \
        --layers 2 --context 256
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Module canonique de export/ chargé via importlib (paquet nommé « export »,
# mot réservé dans plusieurs langages : on évite toute ambiguïté syntaxique).
ex = importlib.import_module("export.export_voxtral_decoder")  # noqa: E402
from tools.paths import DEFAULT_MODEL_DIR  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402

TOKENS = [1, 785, 6722, 315, 6323, 374, 100, 200, 45, 678, 912, 34, 5678, 90, 123, 456]


def read_torch(nd) -> torch.Tensor:
    """Lit un NDArray runtime via DLPack -> torch (numpy crashe sur les vues fp16
    à strides interleavés ANE avec numpy 2.3.x)."""
    return torch.from_dlpack(nd._tensor.to_dlpack())


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--fp16-default", action="store_true",
                    help="même convention dtype que l'export (set_default_dtype fp16)")
    ap.add_argument("--compute-unit", type=str, default="neural-engine",
                    choices=["neural-engine", "gpu", "cpu"],
                    help="unité de calcul préférée au load (gpu/cpu = pas de compile ANE, check rapide)")
    ap.add_argument("--lm-head-asset", type=Path, default=None,
                    help="asset lm_head séparé (mode --split-lm-head) : extend retourne out_hidden, "
                         "chaîné vers ce lm_head pour obtenir les logits")
    args = ap.parse_args()

    # Même convention que l'export : défaut fp16 pour que les constantes
    # créées sans dtype explicite dans le forward eager matchent le graphe.
    if args.fp16_default:
        torch.set_default_dtype(torch.float16)

    n = len(TOKENS)
    half = n // 2
    ctx = args.context

    # ---------- référence torch eager (16 tokens d'un coup) ----------
    voxtral_cfg = json.loads((args.model_dir / "config.json").read_text())
    config = ex.build_config(voxtral_cfg, args.layers, ctx)
    model = ex.VoxtralTextForCausalLMForiOS(config, model_device="cpu")
    sd = ex.load_weights(args.model_dir / "model.safetensors", args.layers, torch.float16)
    model._mutate_state_dict(sd)
    model.load_state_dict(sd, strict=False)
    del sd  # libère la copie des poids avant la phase runtime (RAM)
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
    gc.collect()  # libère ~7 Go avant le load de l'asset (RAM)

    # ---------- runtime Core AI ----------
    unit = {
        "neural-engine": ComputeUnitKind.neural_engine(),
        "gpu": ComputeUnitKind.gpu(),
        "cpu": ComputeUnitKind.cpu(),
    }[args.compute_unit]
    opts = SpecializationOptions.from_preferred_compute_unit_kind(unit)
    print(f"compute unit préférée: {args.compute_unit}", flush=True)
    ai = await AIModel.load(args.asset, specialization_options=opts)
    names = ai.function_names
    print(f"fonctions asset ({len(names)}): {sorted(names)}", flush=True)

    lm_fn = None
    if args.lm_head_asset:
        lm_ai = await AIModel.load(args.lm_head_asset, specialization_options=opts)
        print(f"fonctions lm_head asset: {sorted(lm_ai.function_names)}", flush=True)
        lm_fn = lm_ai.load_function("lm_head")

    load_fn = ai.load_function("load_embeddings")
    table = (await load_fn(inputs={}, state={}))["embedding_table"]

    async def gather(ids):
        q = len(ids)
        g = ai.load_function(f"gather_embeddings_{q}")
        out = await g(
            inputs={
                "in_new_token_ids": NDArray(np.array([ids], dtype=np.int32)),
                "embedding_table": table,
            },
            state={},
        )
        return out["gathered_embeddings"]

    def make_state(fn):
        d = fn.desc
        return {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}, d

    async def run_rung(rung, ids, offset):
        fn = ai.load_function(rung)
        state, d = make_state(fn)
        q = len(ids)
        pos = torch.arange(offset, offset + q, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
        step = torch.tensor([offset], dtype=torch.int32)
        m = ios_causal_mask(config.max_position_embeddings, q, offset, dtype=torch.float16)
        ti = await gather(ids)
        inputs = {
            "transformer_input": ti,
            "position_ids": NDArray(pos.numpy()),
            "in_step": NDArray(step.numpy()),
            "causal_mask": NDArray(m.numpy().astype(np.float16)),
            "embedding_table": table,
        }
        out = await fn(inputs=inputs, state=state)
        logits = out.get("out_logits")
        # Ne pas lire les VALUES des states : vues fp16 interleavées ANE -> crash
        # numpy/torch via DLPack. Les strides (métadonnées) sont sûres.
        cache_info = {n: s.strides for n, s in state.items()}
        return (None if logits is None else logits), cache_info, state

    # 1. prefill tokens 0..7 (remplit le cache, pas de logits)
    prefill_rung = f"prompt_opt_{ctx}_{half}"
    _, cache_info, state = await run_rung(prefill_rung, TOKENS[:half], 0)
    print(f"prefill {prefill_rung} OK, strides states: {cache_info}", flush=True)

    # 2. extend tokens 8..15 (logits positions 8..15) — mêmes states que le prefill !
    extend_rung = f"extend_{ctx}_{half}"
    fn = ai.load_function(extend_rung)
    d = fn.desc
    q = half
    offset = half
    pos = torch.arange(offset, offset + q, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
    step = torch.tensor([offset], dtype=torch.int32)
    m = ios_causal_mask(config.max_position_embeddings, q, offset, dtype=torch.float16)
    ti = await gather(TOKENS[half:])
    out = await fn(
        inputs={
            "transformer_input": ti,
            "position_ids": NDArray(pos.numpy()),
            "in_step": NDArray(step.numpy()),
            "causal_mask": NDArray(m.numpy().astype(np.float16)),
            "embedding_table": table,
        },
        state=state,  # cache rempli par le prefill
    )
    if lm_fn is not None:
        # mode split-lm-head : extend retourne out_hidden -> lm_head séparé -> logits
        hidden_t = out["out_hidden"] if "out_hidden" in out else out["out_logits"]
        print(f"out_hidden strides: {hidden_t.strides} shape={hidden_t.shape}", flush=True)
        hidden_np = hidden_t.numpy()  # contigu attendu (sinon crash fp16 interleavé)
        lout = await lm_fn(inputs={"hidden": NDArray(hidden_np)}, state={})
        rt_t = lout["logits"]
        print(f"lm_head logits strides: {rt_t.strides}", flush=True)
    else:
        rt_t = out["out_logits"]
        print(f"out_logits strides: {rt_t.strides} (contigu si dernier stride == 1)", flush=True)
    rt = rt_t.numpy().reshape(-1, rt_t.shape[-1]).astype(np.float32)
    print(f"runtime extend logits: {rt.shape} (positions {offset}..{n - 1})", flush=True)

    # ---------- comparaison sur les positions half..n-1 ----------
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
