#!/usr/bin/env python3
"""Tests rapides :
  1. extend_512_8 sans embedding_table dans les inputs -> accepté ?
  2. même NDArray table réutilisé vs NDArray frais à chaque appel (coût upload ?)
  3. chunk 13 couches : chargement + 1 appel extend sur ANE (limite >8 couches ?)

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/bench_table_13L.py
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
import torch
from tools.paths import work_dir  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402

CTX = 512
HIDDEN = 3072
CHUNK0 = str(work_dir() / "voxtral-exports-v2" / "chunk0" / "decoder.aimodel")
CHUNK13 = str(work_dir() / "voxtral-test-13L" / "chunk13" / "decoder.aimodel")


async def main() -> None:
    torch.set_default_dtype(torch.float16)
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    rng = np.random.default_rng(0)

    ai = await AIModel.load(CHUNK0, specialization_options=opts)
    table = (await ai.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]
    ext = ai.load_function(f"extend_{CTX}_8")
    d = ext.desc
    print(f"extend inputs: {d.input_names}", flush=True)
    st = {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}

    h8 = rng.standard_normal((1, 8, 1, HIDDEN), dtype=np.float32).astype(np.float16)
    pos = np.arange(8, dtype=np.uint16)[None, :]
    step = np.array([0], dtype=np.int32)
    m = ios_causal_mask(CTX, 8, 0, dtype=torch.float16).numpy().astype(np.float16)
    table_np = table.numpy()

    def inputs(with_table=True, fresh_table=False):
        d_ = {"transformer_input": NDArray(h8), "position_ids": NDArray(pos),
              "in_step": NDArray(step), "causal_mask": NDArray(m)}
        if with_table:
            d_["embedding_table"] = NDArray(table_np) if fresh_table else table
        return d_

    async def timed(label, coro, n=4):
        await coro()
        t0 = time.perf_counter()
        for _ in range(n):
            await coro()
        print(f"  {label}: {(time.perf_counter()-t0)/n*1000:.1f} ms", flush=True)

    print("--- 1. extend SANS embedding_table ---", flush=True)
    try:
        await timed("sans table", lambda: ext(inputs=inputs(with_table=False), state=st))
    except Exception as e:
        print(f"  ERREUR: {type(e).__name__}: {str(e)[:200]}", flush=True)

    print("--- 2. table même objet vs objet frais ---", flush=True)
    await timed("même objet table", lambda: ext(inputs=inputs(fresh_table=False), state=st))
    await timed("objet frais à chaque appel", lambda: ext(inputs=inputs(fresh_table=True), state=st))

    print("--- 3. chunk 13 couches sur ANE ---", flush=True)
    try:
        t0 = time.perf_counter()
        ai13 = await AIModel.load(CHUNK13, specialization_options=opts)
        print(f"  chargé en {time.perf_counter()-t0:.1f}s", flush=True)
        fn13 = ai13.load_function(f"extend_{CTX}_8")
        d13 = fn13.desc
        st13 = {n: NDArray.from_descriptor(d13.state_descriptor(n)) for n in d13.state_names}
        print(f"  states: {[(n, tuple(d13.state_descriptor(n).shape)) for n in d13.state_names]}", flush=True)

        async def call13():
            out = await fn13(inputs=inputs(), state=st13)
            return out
        await timed("extend 13L (résident)", call13, n=3)
    except Exception as e:
        print(f"  ERREUR 13L: {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
