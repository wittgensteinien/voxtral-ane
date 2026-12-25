#!/usr/bin/env python3
"""Mesure la résidence et les switches de la config pal4 2×13L + lm_head.

Usage depuis la racine du projet (avec le venv coreai) :
    python3 eval/bench_pal4_switch.py
Les wrappers d’inputs sont recréés à chaque appel ; seule la table est réutilisée.
"""
import asyncio
import os
import time

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
import torch
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask

CTX = 512
QLEN = 8
HIDDEN = 3072
CHUNKS = [
    "assets/ane/pal4/chunk0/decoder.aimodel",
    "assets/ane/pal4/chunk1/decoder.aimodel",
]
LMHEAD = "assets/ane/lmhead/lmhead.aimodel"


async def main():
    torch.set_default_dtype(torch.float16)
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    rng = np.random.default_rng(123)
    h0 = rng.standard_normal((1, QLEN, 1, HIDDEN), dtype=np.float32).astype(np.float16)
    pos = np.arange(QLEN, dtype=np.uint16)[None, :]
    step = np.array([0], dtype=np.int32)
    mask = ios_causal_mask(CTX, QLEN, 0, dtype=torch.float16).numpy().astype(np.float16)

    ais = []
    for index, path in enumerate(CHUNKS):
        t0 = time.perf_counter()
        ai = await AIModel.load(path, specialization_options=opts)
        print(f"chunk{index} load: {time.perf_counter() - t0:.2f}s", flush=True)
        ais.append(ai)
    table = (await ais[0].load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]
    t0 = time.perf_counter()
    lm_ai = await AIModel.load(LMHEAD, specialization_options=opts)
    lm_fn = lm_ai.load_function("lm_head")
    print(f"lmhead load: {time.perf_counter() - t0:.2f}s", flush=True)

    fns, states = [], []
    for ai in ais:
        fn = ai.load_function(f"extend_{CTX}_{QLEN}")
        desc = fn.desc
        fns.append(fn)
        states.append({n: NDArray.from_descriptor(desc.state_descriptor(n)) for n in desc.state_names})

    def inputs(h):
        return {
            "transformer_input": NDArray(h),
            "position_ids": NDArray(pos),
            "in_step": NDArray(step),
            "causal_mask": NDArray(mask),
            "embedding_table": table,
        }

    async def call(index, h=h0):
        t0 = time.perf_counter()
        out = await fns[index](inputs=inputs(h), state=states[index])
        return out["out_hidden"], (time.perf_counter() - t0) * 1000

    for index in (0, 1):
        await call(index)
        times = []
        for _ in range(5):
            _, dt = await call(index)
            times.append(dt)
        print(f"chunk{index} resident: {np.median(times):.1f}ms {times}", flush=True)

    for index in (0, 1, 0, 1, 0, 1):
        _, dt = await call(index)
        print(f"alternate chunk{index}: {dt:.1f}ms", flush=True)

    for iteration in range(3):
        t0 = time.perf_counter()
        h, dt0 = await call(0)
        h_np = h.numpy()
        h1, dt1 = await call(1, h_np)
        h1_np = h1.numpy()
        tl = time.perf_counter()
        logits = await lm_fn(inputs={"hidden": NDArray(h1_np)}, state={})
        dtl = (time.perf_counter() - tl) * 1000
        total = (time.perf_counter() - t0) * 1000
        print(f"chain {iteration}: chunk0={dt0:.1f} chunk1={dt1:.1f} lm={dtl:.1f} total={total:.1f}ms logits={logits['logits'].shape}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
