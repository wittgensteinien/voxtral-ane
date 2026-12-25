#!/usr/bin/env python3
"""Preuve d'execution ANE sur le bundle static, avec le flux correct :

1. load_embeddings            -> embedding_table (tiling ANE produit par le runtime)
2. gather_embeddings_<qlen>   -> transformer_input (embeddings des tokens requete)
3. extend_<ctx>_<qlen>        -> out_logits (decode), avec position_ids uint16,
   in_step (offset d'ecriture), causal_mask additif layout ANE (1, key, 1, query),
   embedding_table, et les states key_cache/value_cache.

Mesure ensuite le ratio CPU/wall sur N appels repetes : ratio << 1 => execution
offloadee (ANE ou GPU) ; ratio ~1 => CPU (BNNS).

Usage : env/bin/python scripts/prove_ane.py [extend_256_8] [N]
"""
import asyncio
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np  # noqa: E402
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import work_dir  # noqa: E402

# Artefact historique : sous work_dir() (défaut = répertoire temporaire système,
# emplacement historique conservé), surchargeable via VOXTRAL_WORK_DIR.
BUNDLE = (work_dir() / "coreai-exports" / "qwen3-tiny"
          / "qwen3_0_6b_mixed_4bit_8bit_static"
          / "qwen3_0_6b_mixed_4bit_8bit_static.aimodel")
MASK_SENTINEL = np.float16(-40000.0)  # pas de -inf sur ANE (regles Apple)

DTYPES = {
    "int32": np.int32,
    "uint16": np.uint16,
    "int16": np.int16,
    "int8": np.int8,
    "float16": np.float16,
}


async def main() -> None:
    rung = sys.argv[1] if len(sys.argv) > 1 else "extend_256_8"
    n_calls = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    # parse <ctx>_<qlen>
    ctx, qlen = (int(x) for x in rung.split("_")[-2:])

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    t0 = time.perf_counter()
    model = await AIModel.load(BUNDLE, specialization_options=opts)
    print(f"charge en {time.perf_counter() - t0:.1f}s", flush=True)

    # 1. table d'embedding produite par le runtime (bon tiling ANE)
    load_fn = model.load_function("load_embeddings")
    out = await load_fn(inputs={}, state={})
    table = out["embedding_table"]
    print(f"embedding_table: shape={table.shape} dtype={table.dtype} strides={table.strides}", flush=True)

    # 2. gather des embeddings des tokens requete
    qlen_fn_name = f"gather_embeddings_{qlen}"
    gather_fn = model.load_function(qlen_fn_name)
    token_ids = np.arange(qlen, dtype=np.int32)[None, :] % 1000
    out = await gather_fn(
        inputs={"in_new_token_ids": NDArray(token_ids), "embedding_table": table},
        state={},
    )
    transformer_input = out["gathered_embeddings"]
    print(f"transformer_input: shape={transformer_input.shape}", flush=True)

    # 3. rung de decode
    fn = model.load_function(rung)
    d = fn.desc
    print(f"rung {rung}:", flush=True)
    for n in d.input_names:
        desc = d.input_descriptor(n)
        print(f"   in  {n}: shape={desc.shape} dtype={desc.dtype}", flush=True)
    for n in d.state_names:
        desc = d.state_descriptor(n)
        print(f"   state {n}: shape={desc.shape} dtype={desc.dtype}", flush=True)

    t_step = 0  # offset d'ecriture courant
    position_ids = np.arange(t_step, t_step + qlen, dtype=np.uint16)[None, :]
    in_step = np.array([t_step], dtype=np.int32)
    # masque additif layout ANE (1, key=ctx, 1, query=qlen)
    key_idx = np.arange(ctx, dtype=np.float32)[:, None]          # (ctx, 1)
    query_abs = (t_step + np.arange(qlen, dtype=np.float32))[None, :]  # (1, qlen)
    mask2d = np.where(key_idx <= query_abs, 0.0, -40000.0).astype(np.float16)
    causal_mask = mask2d.reshape(1, ctx, 1, qlen)

    state = {}
    for n in d.state_names:
        desc = d.state_descriptor(n)
        # allocation via le descripteur => tiling/interleave ANE correct
        state[n] = NDArray.from_descriptor(desc)
        print(f"   state {n} alloue: shape={state[n].shape} strides={state[n].strides}", flush=True)

    def make_inputs():
        return {
            "transformer_input": transformer_input,
            "position_ids": NDArray(position_ids),
            "in_step": NDArray(in_step),
            "causal_mask": NDArray(causal_mask),
            "embedding_table": table,
        }

    # warmup (compile eventuelle de la forme)
    t0 = time.perf_counter()
    out = await fn(inputs=make_inputs(), state=state)
    print(f"warmup: {time.perf_counter() - t0:.2f}s out_logits={out['out_logits'].numpy().shape}", flush=True)

    # phase execute pure
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    for _ in range(n_calls):
        await fn(inputs=make_inputs(), state=state)
    wall = time.perf_counter() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    print(f"\n{n_calls} appels: wall={wall:.2f}s cpu={cpu:.2f}s ratio={cpu / wall:.2f}", flush=True)
    print(f"{wall / n_calls * 1000:.1f} ms/appel (qlen={qlen} tokens)", flush=True)
    verdict = "CPU (BNNS)" if cpu / wall > 0.7 else "OFFLOADE (ANE ou GPU)"
    print(f"=> {verdict}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
