#!/usr/bin/env python3
"""Test décisif : la résidence des programmes ANE est-elle PAR PROCESS ?

P0 charge chunk0, P1 charge chunk1. Le parent enchaîne : hidden -> P0.extend -> P1.extend -> retour.
Si la résidence est par process, chaque extend reste à ~32 ms (programme unique résident).
Si elle est globale, on retrouve les switches ~600 ms.

Usage : python3 tests/test_multiproc.py (depuis le venv Core AI)
"""
import os
import sys
import time

os.environ.setdefault("USE_OS_COREAI", "1")

import multiprocessing as mp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHUNK0 = str(ROOT / "assets/ane/chunk0/decoder.aimodel")
CHUNK1 = str(ROOT / "assets/ane/chunk1/decoder.aimodel")
CTX = 512


def worker(path, conn, tag):
    import asyncio
    import torch
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
    from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask

    async def run():
        torch.set_default_dtype(torch.float16)
        opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
        ai = await AIModel.load(path, specialization_options=opts)
        table = (await ai.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]
        fn = ai.load_function(f"extend_{CTX}_8")
        d = fn.desc
        st = {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}
        conn.send(("ready", tag))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            h_np, offset = msg
            pos = np.arange(offset, offset + 8, dtype=np.uint16)[None, :]
            step = np.array([offset], dtype=np.int32)
            m = ios_causal_mask(CTX, 8, offset, dtype=torch.float16).numpy().astype(np.float16)
            t0 = time.perf_counter()
            out = await fn(inputs={"transformer_input": NDArray(h_np), "position_ids": NDArray(pos),
                                   "in_step": NDArray(step), "causal_mask": NDArray(m),
                                   "embedding_table": table}, state=st)
            dt = (time.perf_counter() - t0) * 1000
            conn.send(("ok", out["out_hidden"].numpy(), dt))

    asyncio.run(run())


def main():
    ctx = mp.get_context("spawn")
    parent0, child0 = ctx.Pipe()
    parent1, child1 = ctx.Pipe()
    p0 = ctx.Process(target=worker, args=(CHUNK0, child0, "P0"))
    p1 = ctx.Process(target=worker, args=(CHUNK1, child1, "P1"))
    p0.start()
    p1.start()
    print("attente ready...", flush=True)
    print(parent0.recv(), parent1.recv(), flush=True)

    rng = np.random.default_rng(0)
    h = rng.standard_normal((1, 8, 1, 3072), dtype=np.float32).astype(np.float16)
    # warmup
    for c in (parent0, parent1):
        c.send((h, 0))
        c.recv()
    print("warmup OK — mesure de 6 tokens en chaîne P0->P1", flush=True)
    for k in range(6):
        t0 = time.perf_counter()
        parent0.send((h, 0))
        _, h, dt0 = parent0.recv()
        parent1.send((h, 8))
        _, h, dt1 = parent1.recv()
        total = (time.perf_counter() - t0) * 1000
        print(f"  token {k}: P0={dt0:.0f} ms P1={dt1:.0f} ms total={total:.0f} ms", flush=True)
    parent0.send(None)
    parent1.send(None)
    p0.join()
    p1.join()


if __name__ == "__main__":
    main()
