#!/usr/bin/env python3
"""Benchmark des rungs de decode ANE : scaling du coût par position (qlen 8/16/64)
et coût du lm_head par position. Détermine si on est compute-bound (-> rungs qlen=1
utiles) ou mémoire/overhead-bound (-> autre stratégie).

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/bench_decode.py
"""
import asyncio
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from tools.paths import exports_dir, work_dir  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402
import torch  # noqa: E402

CHUNK0 = str(work_dir() / "voxtral-exports-v2" / "chunk0" / "decoder.aimodel")
LMHEAD = str(exports_dir() / "lmhead" / "lmhead.aimodel")
CTX = 512
HIDDEN = 3072


async def bench_fn(fn, inputs_fn, state, n_warmup=2, n_iter=5, label=""):
    for _ in range(n_warmup):
        await fn(inputs=inputs_fn(), state=state)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        await fn(inputs=inputs_fn(), state=state)
    dt = (time.perf_counter() - t0) / n_iter
    print(f"{label}: {dt*1000:.1f} ms/appel", flush=True)
    return dt


async def main() -> None:
    torch.set_default_dtype(torch.float16)
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())

    print("chargement chunk0...", flush=True)
    ai = await AIModel.load(CHUNK0, specialization_options=opts)
    table = (await ai.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]

    rng = np.random.default_rng(0)
    for q in (8, 16, 64):
        fn = ai.load_function(f"extend_{CTX}_{q}")
        d = fn.desc
        state = {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}
        h = rng.standard_normal((1, q, 1, HIDDEN), dtype=np.float32).astype(np.float16)
        pos = np.arange(q, dtype=np.uint16)[None, :]
        step = np.array([0], dtype=np.int32)
        m = ios_causal_mask(CTX, q, 0, dtype=torch.float16).numpy().astype(np.float16)

        def inputs_fn(h=h, pos=pos, step=step, m=m):
            return {"transformer_input": NDArray(h), "position_ids": NDArray(pos),
                    "in_step": NDArray(step), "causal_mask": NDArray(m),
                    "embedding_table": table}

        dt = await bench_fn(fn, inputs_fn, state, label=f"extend_512_{q:2d} (q={q:2d})")
        print(f"    -> {dt/q*1000:.1f} ms/position", flush=True)

    # gather
    for q in (8,):
        fn = ai.load_function(f"gather_embeddings_{q}")
        ids = np.zeros((1, q), dtype=np.int32)

        def inputs_fn(ids=ids):
            return {"in_new_token_ids": NDArray(ids), "embedding_table": table}

        dt = await bench_fn(fn, inputs_fn, {}, label=f"gather_{q}")
        print(f"    -> {dt/q*1000:.2f} ms/position", flush=True)

    print("chargement lmhead...", flush=True)
    lm_ai = await AIModel.load(LMHEAD, specialization_options=opts)
    lm_fn = lm_ai.load_function("lm_head")
    d = lm_fn.desc
    print(f"lm_head inputs: {[(n, tuple(d.input_descriptor(n).shape)) for n in d.input_names]}",
          flush=True)
    for q in (8, 1):
        h = rng.standard_normal((1, q, 1, HIDDEN), dtype=np.float32).astype(np.float16)
        try:
            def inputs_fn(h=h):
                return {"hidden": NDArray(h)}
            dt = await bench_fn(lm_fn, inputs_fn, {}, n_warmup=1, n_iter=3,
                                label=f"lm_head q={q}")
            print(f"    -> {dt/q*1000:.1f} ms/position", flush=True)
        except Exception as e:
            print(f"lm_head q={q}: ERREUR {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
