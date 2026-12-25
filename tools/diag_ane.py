#!/usr/bin/env python3
"""Diagnostic ANE par étape sur l'asset décodeur Voxtral split (26 couches).

Chaque étape tourne dans son propre processus (un échec ANE = abort dur du process).
Mesure le ratio CPU/wall par appel : ratio << 1 => offloadé (ANE/GPU), ~1 => CPU.

Usage : python tools/diag_ane.py <stage>  (avec le python du venv coreai)
  stages : table | gather | prefill | extend0 | extend8 | chain
"""
import asyncio
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import exports_dir  # noqa: E402

ASSET = os.environ.get("DIAG_ASSET", str(exports_dir() / "full256h" / "decoder.aimodel"))
CTX = int(os.environ.get("DIAG_CTX", "256"))
QLEN = 8
LAYERS = 26
N_KV_HEAD_DIM = 8 * 128  # num_key_value_heads * head_dim
HIDDEN = 3072
VOCAB = 131072


def cpu_time() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


async def timed_call(fn, inputs, state, n=3, label=""):
    # warmup
    t0 = time.perf_counter()
    out = await fn(inputs=inputs, state=state)
    print(f"  {label} warmup: {time.perf_counter() - t0:.2f}s", flush=True)
    c0, t0 = cpu_time(), time.perf_counter()
    for _ in range(n):
        out = await fn(inputs=inputs, state=state)
    wall = time.perf_counter() - t0
    cpu = cpu_time() - c0
    ratio = cpu / wall if wall > 0 else 0
    print(f"  {label}: {n} appels wall={wall:.2f}s cpu={cpu:.2f}s ratio={ratio:.2f} "
          f"({wall / n * 1000:.0f} ms/appel) => {'CPU' if ratio > 0.7 else 'OFFLOADE'}", flush=True)
    return out


def make_mask(offset: int) -> np.ndarray:
    key_idx = np.arange(CTX, dtype=np.float32)[:, None]
    query_abs = (offset + np.arange(QLEN, dtype=np.float32))[None, :]
    mask2d = np.where(key_idx <= query_abs, 0.0, -40000.0).astype(np.float16)
    return mask2d.reshape(1, CTX, 1, QLEN)


async def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "table"
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    t0 = time.perf_counter()
    ai = await AIModel.load(ASSET, specialization_options=opts)
    print(f"load: {time.perf_counter() - t0:.1f}s fonctions={len(ai.function_names)}", flush=True)

    # table
    t0 = time.perf_counter()
    load_fn = ai.load_function("load_embeddings")
    out = await load_fn(inputs={}, state={})
    table = out["embedding_table"]
    print(f"load_embeddings: {time.perf_counter() - t0:.2f}s table strides={table.strides}", flush=True)
    if stage == "table":
        return

    # gather
    g = ai.load_function(f"gather_embeddings_{QLEN}")
    token_ids = np.arange(QLEN, dtype=np.int32)[None, :] % 1000 + 1

    async def gather_call():
        o = await g(inputs={"in_new_token_ids": NDArray(token_ids), "embedding_table": table}, state={})
        return o["gathered_embeddings"]

    ti = await gather_call()
    print(f"gather: ti shape={ti.shape} strides={ti.strides}", flush=True)
    if stage == "gather":
        await timed_call(g, {"in_new_token_ids": NDArray(token_ids), "embedding_table": table}, {}, 5, "gather")
        return

    def rung_inputs(offset: int, ti):
        pos = np.arange(offset, offset + QLEN, dtype=np.uint16)[None, :]
        return {
            "transformer_input": ti,
            "position_ids": NDArray(pos),
            "in_step": NDArray(np.array([offset], dtype=np.int32)),
            "causal_mask": NDArray(make_mask(offset)),
            "embedding_table": table,
        }

    def fresh_state(fn):
        d = fn.desc
        return {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}

    if stage == "prefill":
        fn = ai.load_function(f"prompt_opt_{CTX}_{QLEN}")
        state = fresh_state(fn)
        await timed_call(fn, rung_inputs(0, ti), state, 3, "prompt_opt offset=0")
        return

    if stage == "extend0":
        fn = ai.load_function(f"extend_{CTX}_{QLEN}")
        state = fresh_state(fn)
        out = await timed_call(fn, rung_inputs(0, ti), state, 3, "extend offset=0 (states frais)")
        for k, v in out.items():
            print(f"  out {k}: shape={v.shape} strides={v.strides}", flush=True)
        return

    if stage == "extend8":
        # prefill offset 0 puis extend offset 8 (le flux qui crash)
        pf = ai.load_function(f"prompt_opt_{CTX}_{QLEN}")
        state = fresh_state(pf)
        await timed_call(pf, rung_inputs(0, ti), state, 1, "prompt_opt offset=0")
        fn = ai.load_function(f"extend_{CTX}_{QLEN}")
        print("  extend offset=8 (mêmes states)...", flush=True)
        out = await timed_call(fn, rung_inputs(QLEN, ti), state, 3, "extend offset=8")
        for k, v in out.items():
            print(f"  out {k}: shape={v.shape} strides={v.strides}", flush=True)
        return

    print(f"stage inconnu: {stage}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
